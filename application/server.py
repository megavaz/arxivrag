from __future__ import annotations

from fastapi import FastAPI, HTTPException
import logging
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
import threading
import time
import uuid

from application.settings import get_settings
from application.query_pipeline import (
    hybrid_search_abstracts,
    cache_sections_for_top_abstracts,
    hybrid_search_sections,
    expand_queries_via_prompts,
    hybrid_search_abstracts_multi,
    hybrid_search_sections_multi,
)
from application.answering import generate_answer, compute_citation_links
from application import job_store


app = FastAPI(title="arxivrag", version="0.1.0")


class QueryRequest(BaseModel):
    query: str = Field(..., description="User query text")
    n: int = Field(30, ge=1, le=100, description="How many abstracts to retrieve")
    m: int = Field(8, ge=1, le=50, description="How many top abstracts to section-cache")
    alpha: float = Field(0.5, ge=0.0, le=1.0, description="Hybrid weight: vector vs BM25")
    fusion: str = Field("ranked", description="Fusion type: relative|ranked")
    # Multi-query expansion controls
    expand_queries: bool = Field(True, description="Run query expansion prompts and fuse results")
    max_expanded_queries: int = Field(20, ge=1, le=100, description="Cap on number of expanded queries to keep")
    cross_fusion: str = Field("ranked", description="Cross-query fusion type: relative|ranked")
    include_sections: bool = Field(False, description="Include parsed section chunks in the response")
    sections_per_paper: int = Field(0, ge=0, le=200, description="Max chunks to include per paper when include_sections is true; 0 means no limit")
    # Section-level retrieval params
    section_alpha: float = Field(0.5, ge=0.0, le=1.0, description="Section-level hybrid weight")
    section_fusion: str = Field("relative", description="Section fusion: relative|ranked")
    section_limit: int = Field(20, ge=1, le=100, description="How many section chunks to retrieve before final top-k")
    k: int = Field(8, ge=1, le=50, description="How many top chunks to return")
    parse_mode: str = Field("html", description="Parsing mode for papers: html|latex")
    return_answer: bool = Field(True, description="Generate and return a grounded answer using top-k chunks")


class AbstractOut(BaseModel):
    arxiv_id: str
    title: str
    html_url: str
    version: str
    score: float | None


class QueryResponse(BaseModel):
    abstracts: list[AbstractOut]
    sections_cached: int
    processed_abstracts: int
    errors: list[str]
    sections: list[dict] | None = None
    top_chunks: list[dict] | None = None
    expanded_queries: list[str] | None = None
    answer: str | None = None
    citations: list[str] | None = None


# ----------------------
# Progress tracking (in-memory)
# ----------------------

class ProgressEvent(BaseModel):
    ts: float
    stage: str
    message: str | None = None
    percent: float | None = None


class JobStatus(BaseModel):
    job_id: str
    status: str  # queued|running|done|error
    stage: str | None = None
    percent: float | None = None
    started_at: float | None = None
    updated_at: float | None = None
    events: list[ProgressEvent] | None = None
    error: str | None = None


class _Progress:
    def __init__(self, job_id: str):
        self.job_id = job_id
        self.stage = "queued"
        self.percent: float | None = 0.0
        self.events: List[ProgressEvent] = []
        self.status = "queued"
        self.started_at = time.time()
        self.updated_at = self.started_at
        self.error: Optional[str] = None

    def push(self, stage: str, message: Optional[str] = None, percent: Optional[float] = None):
        self.stage = stage
        if percent is not None:
            self.percent = percent
        self.updated_at = time.time()
        self.events.append(ProgressEvent(ts=self.updated_at, stage=stage, message=message, percent=self.percent))
        # Persist status snapshot
        job_store.write_status(
            self.job_id,
            {
                "job_id": self.job_id,
                "status": self.status,
                "stage": self.stage,
                "percent": self.percent,
                "started_at": self.started_at,
                "updated_at": self.updated_at,
                "events": [e.model_dump() for e in self.events][-100:],
                "error": self.error,
            },
        )


class _JobRegistry:
    def __init__(self):
        self._lock = threading.Lock()
        self._jobs: Dict[str, _Progress] = {}

    def create(self) -> _Progress:
        job_id = str(uuid.uuid4())
        prog = _Progress(job_id)
        with self._lock:
            self._jobs[job_id] = prog
        # initial persist
        job_store.write_status(
            job_id,
            {
                "job_id": job_id,
                "status": prog.status,
                "stage": prog.stage,
                "percent": prog.percent,
                "started_at": prog.started_at,
                "updated_at": prog.updated_at,
                "events": [e.model_dump() for e in prog.events],
                "error": prog.error,
            },
        )
        return prog

    def get(self, job_id: str) -> Optional[_Progress]:
        with self._lock:
            return self._jobs.get(job_id)

    def status(self, job_id: str) -> JobStatus:
        prog = self.get(job_id)
        if not prog:
            raise HTTPException(status_code=404, detail="job not found")
        return JobStatus(
            job_id=job_id,
            status=prog.status,
            stage=prog.stage,
            percent=prog.percent,
            started_at=prog.started_at,
            updated_at=prog.updated_at,
            events=list(prog.events),
            error=prog.error,
        )


_jobs = _JobRegistry()


def _execute_query_flow(settings, req: QueryRequest, *, progress: Optional[_Progress] = None) -> QueryResponse:
    logger = logging.getLogger(__name__)
    if progress:
        progress.status = "running"
        progress.push("start", percent=0.0)

    # Build queries: original + expansions (optional)
    queries = [req.query]
    expanded: list[str] = []
    if req.expand_queries:
        try:
            if progress:
                progress.push("expand_queries", "Expanding query variants", percent=0.1)
            expanded = expand_queries_via_prompts(settings, req.query, max_total=req.max_expanded_queries)
            for q in expanded:
                if q not in queries:
                    queries.append(q)
        except Exception:
            expanded = []

    # Abstract-level retrieval across all queries with cross-query fusion
    try:
        if progress:
            progress.push("abstract_search", "Retrieving candidate abstracts", percent=0.3)
        if len(queries) == 1:
            hits = hybrid_search_abstracts(
                settings,
                queries[0],
                limit=req.n,
                alpha=req.alpha,
                fusion="ranked" if req.fusion == "ranked" else "relative",
            )
        else:
            hits = hybrid_search_abstracts_multi(
                settings,
                queries,
                limit_per_query=req.n,
                alpha=req.alpha,
                fusion=("ranked" if req.fusion == "ranked" else "relative"),
                cross_fusion=("ranked" if req.cross_fusion == "ranked" else "relative"),
            )
    except Exception as e:
        logging.exception("hybrid search failed")
        raise HTTPException(status_code=500, detail=f"hybrid search failed: {e}")

    # Section caching for top-m abstracts
    try:
        if progress:
            progress.push("cache_sections", f"Caching sections for top {req.m}", percent=0.5)
        cache_res = cache_sections_for_top_abstracts(
            settings,
            hits,
            top_m=req.m,
            collect_sections=req.include_sections,
            max_collect_per_paper=(None if req.sections_per_paper == 0 else req.sections_per_paper),
            parse_mode=("latex" if req.parse_mode == "latex" else "html"),
        )
    except Exception as e:
        logging.exception("section caching failed")
        raise HTTPException(status_code=500, detail=f"section caching failed: {e}")

    # Section-level retrieval over cached sections filtered to top-m abstracts
    try:
        if progress:
            progress.push("section_search", "Retrieving top sections", percent=0.7)
        top_ids = [h.arxiv_id for h in hits[: req.m]]
        if len(queries) == 1:
            sect_hits = hybrid_search_sections(
                settings,
                queries[0],
                arxiv_ids=top_ids,
                limit=req.section_limit,
                alpha=req.section_alpha,
                fusion=("ranked" if req.section_fusion == "ranked" else "relative"),
            )
        else:
            sect_hits = hybrid_search_sections_multi(
                settings,
                queries,
                arxiv_ids=top_ids,
                limit_per_query=req.section_limit,
                alpha=req.section_alpha,
                fusion=("ranked" if req.section_fusion == "ranked" else "relative"),
                cross_fusion=("ranked" if req.cross_fusion == "ranked" else "relative"),
            )
        # keep top-k
        top_k = max(1, min(req.k, len(sect_hits)))
        top_chunks = [
            {
                "arxiv_id": sh.arxiv_id,
                "section_path": sh.section_path,
                "html_anchor": sh.html_anchor,
                "text": sh.text,
                "version": sh.version,
                "score": sh.score,
                "html_url": sh.html_url,
            }
            for sh in sect_hits[:top_k]
        ]
    except Exception as e:
        logging.exception("section retrieval failed")
        raise HTTPException(status_code=500, detail=f"section retrieval failed: {e}")

    if progress and req.return_answer:
        progress.push("answer_generation", "Generating grounded answer", percent=0.9)

    resp = QueryResponse(
        abstracts=[
            AbstractOut(
                arxiv_id=h.arxiv_id, title=h.title, html_url=h.html_url, version=h.version, score=h.score
            )
            for h in hits
        ],
        sections_cached=cache_res.get("inserted_sections", 0),
        processed_abstracts=cache_res.get("processed", 0),
        errors=cache_res.get("errors", []),
    )
    if req.include_sections:
        resp.sections = cache_res.get("sections_flat", [])
    resp.top_chunks = top_chunks
    if req.expand_queries:
        resp.expanded_queries = expanded
    if req.return_answer:
        try:
            resp.answer = generate_answer(settings, req.query, top_chunks)
            resp.citations = compute_citation_links(top_chunks)
        except Exception as e:
            logger.exception("answer generation failed")
    if progress:
        progress.push("done", percent=1.0)
        progress.status = "done"
    return resp


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def post_query(req: QueryRequest):
    settings = get_settings()
    return _execute_query_flow(settings, req, progress=None)


class AsyncJobResponse(BaseModel):
    job_id: str


@app.post("/query_async", response_model=AsyncJobResponse)
def post_query_async(req: QueryRequest):
    settings = get_settings()
    prog = _jobs.create()

    def _runner():
        try:
            _ = _execute_query_flow(settings, req, progress=prog)
            # store final response for retrieval
            prog._result = _  # type: ignore[attr-defined]
            job_store.write_result(prog.job_id, {"status": "done", "result": _.model_dump()})
        except Exception as e:
            prog.status = "error"
            prog.error = str(e)
            prog.push("error", message=str(e), percent=1.0)
            job_store.write_result(prog.job_id, {"status": "error", "error": prog.error})

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    return AsyncJobResponse(job_id=prog.job_id)


class QueryJobResult(BaseModel):
    job_id: str
    status: str
    result: QueryResponse | None = None
    error: str | None = None


@app.get("/query_status/{job_id}", response_model=JobStatus)
def get_query_status(job_id: str):
    # Try in-memory first
    try:
        return _jobs.status(job_id)
    except HTTPException:
        # Fallback to persisted file
        data = job_store.read_status(job_id)
        if not data:
            raise HTTPException(status_code=404, detail="job not found")
        return JobStatus(**data)


@app.get("/query_result/{job_id}", response_model=QueryJobResult)
def get_query_result(job_id: str):
    prog = _jobs.get(job_id)
    if not prog:
        # Fallback to persisted result
        data = job_store.read_result(job_id)
        if data:
            try:
                result = QueryResponse(**data.get("result", {})) if data.get("result") else None
            except Exception:
                result = None
            return QueryJobResult(job_id=job_id, status=data.get("status", "unknown"), result=result, error=data.get("error"))
        raise HTTPException(status_code=404, detail="job not found")
    status = prog.status
    if status != "done":
        return QueryJobResult(job_id=job_id, status=status, result=None, error=prog.error)
    result = getattr(prog, "_result", None)
    if result is None:
        return QueryJobResult(job_id=job_id, status="error", result=None, error="missing result")
    return QueryJobResult(job_id=job_id, status="done", result=result, error=None)

if __name__ == "__main__":
    import uvicorn
    settings = get_settings()
    uvicorn.run(app, host=settings.server_host, port=settings.server_port)
    # Note: This is for development purposes; in production, use a proper ASGI server.
