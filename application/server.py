from __future__ import annotations

from fastapi import FastAPI, HTTPException
import logging
from pydantic import BaseModel, Field

from application.settings import get_settings
from application.query_pipeline import (
    hybrid_search_abstracts,
    cache_sections_for_top_abstracts,
    hybrid_search_sections,
    expand_queries_via_prompts,
    hybrid_search_abstracts_multi,
    hybrid_search_sections_multi,
)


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


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def post_query(req: QueryRequest):
    logger = logging.getLogger(__name__)
    settings = get_settings()

    # Build queries: original + expansions (optional)
    queries = [req.query]
    expanded: list[str] = []
    if req.expand_queries:
        try:
            expanded = expand_queries_via_prompts(settings, req.query, max_total=req.max_expanded_queries)
            for q in expanded:
                if q not in queries:
                    queries.append(q)
        except Exception:
            expanded = []
    # Abstract-level retrieval across all queries with cross-query fusion
    try:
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

    try:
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
    return resp

if __name__ == "__main__":
    import uvicorn
    settings = get_settings()
    uvicorn.run(app, host=settings.server_host, port=settings.server_port)
    # Note: This is for development purposes; in production, use a proper ASGI server.
