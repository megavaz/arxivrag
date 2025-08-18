from __future__ import annotations

import time
from dataclasses import dataclass
import re
from typing import Dict, List, Literal, Tuple, Optional, DefaultDict
from collections import defaultdict
from uuid import NAMESPACE_URL, uuid5

import requests
import logging
from bs4 import BeautifulSoup
from weaviate.collections.classes.grpc import MetadataQuery, HybridFusion
from weaviate.classes.query import Filter
import unicodedata

from application.settings import Settings
from application.weaviate_client import get_client
from application.weaviate_schema import ensure_collections, ABSTRACT_COLLECTION, SECTION_COLLECTION
from application.embeddings import get_embedding_model
from langchain_weaviate.vectorstores import WeaviateVectorStore
from application.latex_parser import fetch_and_parse_latex_sections
from application.pdf_parser import fetch_and_parse_pdf_sections
from application.rewrite_promptset import prompts as EXPANSION_PROMPTS

from langchain_openai import ChatOpenAI
import re as _re


def _abs_uuid(arxiv_id: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"arxiv:{arxiv_id}"))


def _sec_uuid(arxiv_id: str, version: str, anchor: str, idx: int) -> str:
    key = f"arxiv:{arxiv_id}#{version}:{anchor}:{idx}"
    return str(uuid5(NAMESPACE_URL, key))


@dataclass
class AbstractHit:
    arxiv_id: str
    title: str
    html_url: str
    version: str
    score: float | None


@dataclass
class SectionHit:
    arxiv_id: str
    section_path: str
    html_anchor: str
    text: str
    version: str
    score: float | None
    html_url: str


# ----------------------
# Query expansion
# ----------------------

_QUESTION_TAG_RE = _re.compile(r"<question_(\d+)[^>]*>(.*?)</question_\1>", _re.IGNORECASE | _re.DOTALL)


def _parse_questions_from_xml(text: str) -> List[str]:
    if not text:
        return []
    out = []
    for _, body in _QUESTION_TAG_RE.findall(text):
        q = (body or "").strip()
        if q:
            out.append(q)
    return out


def expand_queries_via_prompts(settings: Settings, query: str, *, max_total: int | None = None) -> List[str]:
    """Run all prompts to produce query expansions.

    Returns a deduplicated list of expanded queries (excluding the original).
    If OpenAI is not configured or any error occurs, returns an empty list.
    """
    if not settings.openai_api_key:
        return []
    try:
        llm = ChatOpenAI(
            model=settings.openai_chat_model,
            temperature=settings.openai_chat_temperature,
            max_tokens=settings.openai_chat_max_tokens,
            api_key=settings.openai_api_key,
        )
    except Exception:
        return []

    # Prepare all prompts and run as a batch for concurrency
    prompt_texts: List[str] = []
    for p in EXPANSION_PROMPTS:
        try:
            prompt_texts.append(p.format(query=query))
        except Exception:
            prompt_texts.append(str(p))

    try:
        results = llm.batch(prompt_texts, config={"max_concurrency": settings.openai_max_concurrency})
    except Exception:
        # Fall back to sequential invocation if batch fails
        results = []
        for t in prompt_texts:
            try:
                results.append(llm.invoke(t))
            except Exception:
                results.append(type("_R", (), {"content": ""})())  # dummy with empty content

    seen = set()
    expanded: List[str] = []
    for r in results:
        content = getattr(r, "content", "")
        for q in _parse_questions_from_xml(content):
            if q not in seen:
                seen.add(q)
                expanded.append(q)
                if max_total is not None and len(expanded) >= max_total:
                    return expanded
    return expanded


def hybrid_search_abstracts(
    settings: Settings,
    query: str,
    *,
    limit: int = 30,
    alpha: float = 0.5,
    fusion: Literal["relative", "ranked"] = "relative",
) -> List[AbstractHit]:
    logger = logging.getLogger(__name__)
    client = get_client(settings)
    try:
        ensure_collections(client)
        abstracts = client.collections.get(ABSTRACT_COLLECTION)
        # Weaviate collection is configured with external vectors (no server vectorizer),
        # so provide a client-side vector for the query.
        embedding = get_embedding_model(settings.openai_api_key)
        query_vec = embedding.embed_query(query)
        fusion_type = (
            HybridFusion.RELATIVE_SCORE if fusion == "relative" else HybridFusion.RANKED
        )
        res = abstracts.query.hybrid(
            query=query,
            alpha=alpha,
            vector=query_vec,
            limit=limit,
            query_properties=["title", "abstract"],
            fusion_type=fusion_type,
            return_metadata=MetadataQuery(score=True),
            return_properties=[
                "arxiv_id",
                "title",
                "html_url",
                "version",
            ],
        )
        hits: List[AbstractHit] = []
        for obj in res.objects:
            props = obj.properties or {}
            hits.append(
                AbstractHit(
                    arxiv_id=str(props.get("arxiv_id", "")),
                    title=str(props.get("title", "")),
                    html_url=str(props.get("html_url", "")),
                    version=str(props.get("version", "")),
                    score=getattr(obj.metadata, "score", None),
                )
            )
        return hits
    finally:
        try:
            client.close()
        except Exception:
            logger.exception("Failed to close Weaviate client in hybrid_search_abstracts")


def _rrf_fusion_ranks(ranks: List[int], k: int = 60) -> float:
    return sum(1.0 / (k + r) for r in ranks)


def fuse_abstract_hits_across_queries(
    per_query: List[List[AbstractHit]], method: Literal["ranked", "relative"] = "ranked"
) -> List[AbstractHit]:
    """Fuse abstract hits across query variations.

    - ranked: Reciprocal Rank Fusion across queries
    - relative: sum of available scores across queries
    """
    # Map arxiv_id -> collected (hit prototype, list of (rank, score))
    store: Dict[str, Tuple[AbstractHit, List[Tuple[int, float]]]] = {}
    for hits in per_query:
        for idx, h in enumerate(hits):
            if h.arxiv_id not in store:
                store[h.arxiv_id] = (h, [])
            store[h.arxiv_id][1].append((idx + 1, float(h.score or 0.0)))

    items: List[Tuple[float, AbstractHit]] = []
    if method == "ranked":
        for proto, lst in store.values():
            ranks = [r for (r, _) in lst]
            score = _rrf_fusion_ranks(ranks)
            items.append((score, proto))
    else:
        for proto, lst in store.values():
            score = sum(s for (_, s) in lst)
            items.append((score, proto))

    items.sort(key=lambda x: x[0], reverse=True)
    return [h for (_, h) in items]


def hybrid_search_sections(
    settings: Settings,
    query: str,
    *,
    arxiv_ids: List[str],
    limit: int = 20,
    alpha: float = 0.5,
    fusion: Literal["relative", "ranked"] = "relative",
) -> List[SectionHit]:
    logger = logging.getLogger(__name__)
    client = get_client(settings)
    try:
        ensure_collections(client)
        sections = client.collections.get(SECTION_COLLECTION)
        embedding = get_embedding_model(settings.openai_api_key)
        query_vec = embedding.embed_query(query)
        fusion_type = (
            HybridFusion.RELATIVE_SCORE if fusion == "relative" else HybridFusion.RANKED
        )
        filt = Filter.by_property("arxiv_id").contains_any(arxiv_ids)
        res = sections.query.hybrid(
            query=query,
            alpha=alpha,
            vector=query_vec,
            query_properties=["text", "section_path"],
            fusion_type=fusion_type,
            filters=filt,
            limit=limit,
            return_metadata=MetadataQuery(score=True),
            return_properties=[
                "arxiv_id",
                "section_path",
                "html_anchor",
                "text",
                "version",
            ],
        )
        hits: List[SectionHit] = []
        for obj in res.objects:
            p = obj.properties or {}
            aid = str(p.get("arxiv_id", ""))
            version = str(p.get("version", ""))
            hits.append(
                SectionHit(
                    arxiv_id=aid,
                    section_path=str(p.get("section_path", "")),
                    html_anchor=str(p.get("html_anchor", "")),
                    text=str(p.get("text", "")),
                    version=version,
                    score=getattr(obj.metadata, "score", None),
                    html_url=f"https://arxiv.org/html/{aid}",
                )
            )
        return hits
    finally:
        try:
            client.close()
        except Exception:
            logger.exception("Failed to close Weaviate client in hybrid_search_sections")


def fuse_section_hits_across_queries(
    per_query: List[List[SectionHit]], method: Literal["ranked", "relative"] = "ranked"
) -> List[SectionHit]:
    """Fuse section hits across query variations using RRF or score sum.

    Deduplicate by (arxiv_id, html_anchor, version).
    """
    key_map: Dict[Tuple[str, str, str], Tuple[SectionHit, List[Tuple[int, float]]]] = {}
    for hits in per_query:
        for idx, h in enumerate(hits):
            key = (h.arxiv_id, h.html_anchor, h.version)
            if key not in key_map:
                key_map[key] = (h, [])
            key_map[key][1].append((idx + 1, float(h.score or 0.0)))

    items: List[Tuple[float, SectionHit]] = []
    if method == "ranked":
        for proto, lst in key_map.values():
            ranks = [r for (r, _) in lst]
            score = _rrf_fusion_ranks(ranks)
            items.append((score, proto))
    else:
        for proto, lst in key_map.values():
            score = sum(s for (_, s) in lst)
            items.append((score, proto))

    items.sort(key=lambda x: x[0], reverse=True)
    return [h for (_, h) in items]


def hybrid_search_abstracts_multi(
    settings: Settings,
    queries: List[str],
    *,
    limit_per_query: int = 30,
    alpha: float = 0.5,
    fusion: Literal["relative", "ranked"] = "relative",
    cross_fusion: Literal["relative", "ranked"] = "ranked",
) -> List[AbstractHit]:
    logger = logging.getLogger(__name__)
    client = get_client(settings)
    try:
        ensure_collections(client)
        abstracts = client.collections.get(ABSTRACT_COLLECTION)
        embedding = get_embedding_model(settings.openai_api_key)
        # Batch-embed query variants
        query_vecs = embedding.embed_documents(queries) if queries else []
        fusion_type = HybridFusion.RELATIVE_SCORE if fusion == "relative" else HybridFusion.RANKED
        per_query_hits: List[List[AbstractHit]] = []
        for q, qv in zip(queries, query_vecs):
            try:
                res = abstracts.query.hybrid(
                    query=q,
                    alpha=alpha,
                    vector=qv,
                    limit=limit_per_query,
                    query_properties=["title", "abstract"],
                    fusion_type=fusion_type,
                    return_metadata=MetadataQuery(score=True),
                    return_properties=["arxiv_id", "title", "html_url", "version"],
                )
                hits: List[AbstractHit] = []
                for obj in res.objects:
                    props = obj.properties or {}
                    hits.append(
                        AbstractHit(
                            arxiv_id=str(props.get("arxiv_id", "")),
                            title=str(props.get("title", "")),
                            html_url=str(props.get("html_url", "")),
                            version=str(props.get("version", "")),
                            score=getattr(obj.metadata, "score", None),
                        )
                    )
                per_query_hits.append(hits)
            except Exception:
                per_query_hits.append([])
        fused = fuse_abstract_hits_across_queries(per_query_hits, method=cross_fusion)
        return fused
    finally:
        try:
            client.close()
        except Exception:
            logger.exception("Failed to close Weaviate client in hybrid_search_abstracts_multi")


def hybrid_search_sections_multi(
    settings: Settings,
    queries: List[str],
    *,
    arxiv_ids: List[str],
    limit_per_query: int = 20,
    alpha: float = 0.5,
    fusion: Literal["relative", "ranked"] = "relative",
    cross_fusion: Literal["relative", "ranked"] = "ranked",
) -> List[SectionHit]:
    logger = logging.getLogger(__name__)
    client = get_client(settings)
    try:
        ensure_collections(client)
        sections = client.collections.get(SECTION_COLLECTION)
        embedding = get_embedding_model(settings.openai_api_key)
        query_vecs = embedding.embed_documents(queries) if queries else []
        fusion_type = HybridFusion.RELATIVE_SCORE if fusion == "relative" else HybridFusion.RANKED
        filt = Filter.by_property("arxiv_id").contains_any(arxiv_ids)
        per_query_hits: List[List[SectionHit]] = []
        for q, qv in zip(queries, query_vecs):
            try:
                res = sections.query.hybrid(
                    query=q,
                    alpha=alpha,
                    vector=qv,
                    query_properties=["text", "section_path"],
                    fusion_type=fusion_type,
                    filters=filt,
                    limit=limit_per_query,
                    return_metadata=MetadataQuery(score=True),
                    return_properties=["arxiv_id", "section_path", "html_anchor", "text", "version"],
                )
                hits: List[SectionHit] = []
                for obj in res.objects:
                    p = obj.properties or {}
                    aid = str(p.get("arxiv_id", ""))
                    version = str(p.get("version", ""))
                    hits.append(
                        SectionHit(
                            arxiv_id=aid,
                            section_path=str(p.get("section_path", "")),
                            html_anchor=str(p.get("html_anchor", "")),
                            text=str(p.get("text", "")),
                            version=version,
                            score=getattr(obj.metadata, "score", None),
                            html_url=f"https://arxiv.org/html/{aid}",
                        )
                    )
                per_query_hits.append(hits)
            except Exception:
                per_query_hits.append([])
        fused = fuse_section_hits_across_queries(per_query_hits, method=cross_fusion)
        return fused
    finally:
        try:
            client.close()
        except Exception:
            logger.exception("Failed to close Weaviate client in hybrid_search_sections_multi")


def _extract_sections(html: str) -> List[Tuple[str, str, str]]:
    """Return list of (anchor, section_title, text) from arXiv HTML.

    - Looks for <section id^='S-'>; uses first header tag inside as title.
    - Falls back to h2/h3 groups if needed.
    """
    soup = BeautifulSoup(html, "html.parser")
    # Remove scripts/styles and common math containers to avoid TeX/MathML duplication
    for el in soup.select("script, style, noscript, mjx-container, math, semantics, annotation"):
        try:
            el.decompose()
        except Exception:
            pass
    for el in soup.select(".MathJax, .katex, .ltx_Math, span.math, div.math"):
        try:
            el.decompose()
        except Exception:
            pass
    sections = []
    # Primary: <section id="S-...">
    for sec in soup.select("section[id^='S-']"):
        anchor = f"#{sec.get('id')}" if sec.get("id") else ""
        header = sec.find(["h1", "h2", "h3", "h4", "h5", "h6"]) or sec.find("header")
        title = header.get_text(strip=True) if header else ""
        text = sec.get_text(" ", strip=True)
        title = _clean_unicode_text(title)
        text = _clean_unicode_text(text)
        sections.append((anchor, title, text))

    # Fallback: use h2/h3 as boundaries if no <section> tags
    if not sections:
        headers = soup.find_all(["h2", "h3"])  # typical for arXiv converted HTML
        for h in headers:
            # collect text until next header sibling
            title = h.get_text(strip=True)
            anchor = f"#{h.get('id')}" if h.get("id") else ""
            texts = []
            for sib in h.next_siblings:
                if getattr(sib, "name", None) in ["h2", "h3"]:
                    break
                if getattr(sib, "get_text", None):
                    texts.append(sib.get_text(" ", strip=True))
            text = " ".join(t for t in texts if t)
            title = _clean_unicode_text(title)
            text = _clean_unicode_text(text)
            if title or text:
                sections.append((anchor, title, text))
    return sections


def _split_into_chunks(text: str, max_words: int = 1000, overlap: int = 120) -> List[str]:
    words = text.split()
    chunks = []
    i = 0
    n = len(words)
    if n <= max_words:
        return [text]
    while i < n:
        chunk = words[i : i + max_words]
        chunks.append(" ".join(chunk))
        if i + max_words >= n:
            break
        i += max(1, max_words - overlap)
    return chunks


def _is_references_heading(title: str) -> bool:
    t = (title or "").strip().lower()
    return t.startswith("references") or t.startswith("bibliography")


def _cut_after_references(
    sections: List[Tuple[str, str, str]]
) -> List[Tuple[str, str, str]]:
    """Remove the References section and anything that follows it.

    Sections are tuples: (anchor, title, text).
    """
    cut_idx = None
    for i, (_, title, _) in enumerate(sections):
        if _is_references_heading(title):
            cut_idx = i
            break
    if cut_idx is None:
        return sections
    # Exclude the references section itself and anything after it
    return sections[:cut_idx]


def _is_appendix_heading(title: str) -> bool:
    t = (title or "").strip().lower()
    return (
        t.startswith("appendix")
        or t.startswith("appendices")
        or t.startswith("supplementary")
        or t.startswith("supplemental")
        or t.startswith("supplement")
    )


def _normalize_heading(title: str) -> str:
    t = (title or "").strip().lower()
    # collapse multiple spaces and strip punctuation-like separators
    t = re.sub(r"[\s\-_/]+", " ", t)
    t = re.sub(r"[^a-z0-9 ]+", "", t)
    return t.strip()


_FLUFF_PREFIXES = [
    # already cut by references handler, kept for safety if mis-ordered
    "references",
    "bibliography",
    # appendices are filtered separately, but keep variants here too
    "appendix",
    "appendices",
    # common non-technical tails
    "acknowledgments",
    "acknowledgements",
    "acknowledgment",
    "acknowledgement",
    "funding",
    "author contributions",
    "competing interests",
    "conflict of interest",
    "conflicts of interest",
    "ethics statement",
    "ethical considerations",
    "broader impact",
    "broader impacts",
    "impact statement",
    "reproducibility statement",
    "data availability",
    "availability of data",
    "code availability",
    "supplementary material",
    "supplementary materials",
    "supplementary information",
    "supplemental material",
    "supplemental materials",
    "supporting information",
    "abbreviations",
]


def _is_fluff_heading(title: str) -> bool:
    t = _normalize_heading(title)
    return any(t.startswith(pfx) for pfx in _FLUFF_PREFIXES)


_ZW_RE = re.compile("[\u200b\u200c\u200d\ufeff\u2060]")


def _clean_unicode_text(s: str) -> str:
    """Normalize unicode, drop zero-width chars, replace NBSP, and collapse spaces."""
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\xa0", " ")
    s = _ZW_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def cache_sections_for_top_abstracts(
    settings: Settings,
    abstracts: List[AbstractHit],
    *,
    top_m: int = 8,
    min_words: int = 60,
    max_chunk_words: int = 2000,
    chunk_overlap_words: int = 200,
    collect_sections: bool = False,
    max_collect_per_paper: Optional[int] = None,
    parse_mode: str = "html",  # 'html' or 'latex'
    skip_if_cached: bool = True,
) -> Dict:
    logger = logging.getLogger(__name__)
    client = get_client(settings)
    try:
        ensure_collections(client)
        embedding = get_embedding_model(settings.openai_api_key)
        section_coll = client.collections.get(SECTION_COLLECTION)
        abs_coll = client.collections.get(ABSTRACT_COLLECTION)

        now_ts = time.time()
        inserted = 0
        processed = 0
        errors: List[str] = []
        collected: DefaultDict[str, List[Dict]] = defaultdict(list)

        for hit in abstracts[:top_m]:
            processed += 1
            # Skip work if already cached
            if skip_if_cached:
                try:
                    exists = abs_coll.query.fetch_objects(
                        limit=1,
                        filters=Filter.by_property("arxiv_id").equal(hit.arxiv_id),
                        return_properties=["fulltext_ready"],
                    )
                    objs = getattr(exists, "objects", []) or []
                    if objs:
                        props = objs[0].properties or {}
                        if props.get("fulltext_ready") is True:
                            # Self-heal: verify sections actually exist; if not, reset flag and proceed
                            try:
                                cnt = (
                                    section_coll.aggregate.over_all(
                                        filters=Filter.by_property("arxiv_id").equal(hit.arxiv_id),
                                        total_count=True,
                                    ).total_count
                                    or 0
                                )
                            except Exception:
                                cnt = 0
                            if cnt > 0:
                                continue
                            # reset flag to false using stored uuid
                            try:
                                uid = getattr(objs[0], "uuid", None)
                                if uid:
                                    abs_coll.data.update(uuid=uid, properties={"fulltext_ready": False})
                            except Exception:
                                pass
                except Exception:
                    # If check fails, proceed with caching
                    pass
            # Try parsing in order depending on parse_mode preference
            sections: List[Tuple[str, str, str]] = []
            attempts: List[str] = []
            if parse_mode == "latex":
                attempts = ["latex", "html", "pdf"]
            else:
                attempts = ["html", "latex", "pdf"]

            last_err: Optional[Exception] = None
            for mode in attempts:
                try:
                    if mode == "html":
                        resp = requests.get(
                            hit.html_url,
                            timeout=30,
                            headers={"User-Agent": settings.arxiv_user_agent},
                        )
                        resp.raise_for_status()
                        sections = _extract_sections(resp.text)
                    elif mode == "latex":
                        sections = fetch_and_parse_latex_sections(
                            hit.arxiv_id, user_agent=settings.arxiv_user_agent
                        )
                    elif mode == "pdf":
                        sections = fetch_and_parse_pdf_sections(
                            hit.arxiv_id, user_agent=settings.arxiv_user_agent
                        )
                    if sections:
                        break
                except Exception as e:
                    last_err = e
                    logger.debug("Section parse attempt failed for %s via %s: %s", hit.arxiv_id, mode, e)
                    continue
            if not sections:
                errors.append(
                    f"{hit.arxiv_id}: fetch/parse error: {last_err or 'no sections parsed'}"
                )
                continue

            # Normalize unicode and whitespace for titles and texts
            try:
                sections = [
                    (a or "", _clean_unicode_text(ti), _clean_unicode_text(tx))
                    for (a, ti, tx) in sections
                ]
            except Exception:
                pass

            # Drop references section and anything after it
            sections = _cut_after_references(sections)
            # Drop appendices and other non-technical fluff anywhere they appear
            sections = [
                s for s in sections if not (_is_appendix_heading(s[1]) or _is_fluff_heading(s[1]))
            ]

            texts: List[str] = []
            metas: List[Dict] = []
            ids: List[str] = []

            for anchor, title, text in sections:
                if not text:
                    continue
                # filter tiny fragments
                if len(text.split()) < min_words:
                    continue

                # split long sections
                for i, chunk in enumerate(
                    _split_into_chunks(
                        text, max_words=max_chunk_words, overlap=chunk_overlap_words
                    )
                ):
                    sid = _sec_uuid(hit.arxiv_id, hit.version, anchor or "", i)
                    texts.append(chunk)
                    metas.append(
                        {
                            "arxiv_id": hit.arxiv_id,
                            "section_path": title,
                            "html_anchor": anchor,
                            "version": hit.version,
                            "last_access_ts": now_ts,
                        }
                    )
                    ids.append(sid)
                    if collect_sections:
                        if max_collect_per_paper is None or len(collected[hit.arxiv_id]) < max_collect_per_paper:
                            collected[hit.arxiv_id].append(
                                {
                                    "arxiv_id": hit.arxiv_id,
                                    "section_path": title,
                                    "html_anchor": anchor,
                                    "text": chunk,
                                    "version": hit.version,
                                }
                            )

            if texts:
                # Single batched embed call; LangChain handles internal chunking.
                try:
                    vectors_all = embedding.embed_documents(texts)
                except Exception as e:
                    logger.exception("Embedding error for %s", hit.arxiv_id)
                    errors.append(f"{hit.arxiv_id}: embedding error: {e}")
                    vectors_all = []

                if vectors_all and len(vectors_all) == len(texts):
                    from weaviate.collections.classes.data import DataObject

                    # Build all objects, then insert in moderate chunks to Weaviate
                    all_objects = []
                    for t, m, uid, vec in zip(texts, metas, ids, vectors_all):
                        props = dict(m)
                        props["text"] = t
                        all_objects.append(DataObject(properties=props, uuid=uid, vector=vec))

                    insert_batch = 200
                    for j in range(0, len(all_objects), insert_batch):
                        objects = all_objects[j : j + insert_batch]
                        try:
                            section_coll.data.insert_many(objects)
                            inserted += len(objects)
                        except Exception as e:
                            logger.exception("insert_many error for %s", hit.arxiv_id)
                            errors.append(f"{hit.arxiv_id}: insert_many error: {e}")

            # Mark abstract as ready (use actual stored UUID)
            try:
                fetched = abs_coll.query.fetch_objects(
                    limit=1,
                    filters=Filter.by_property("arxiv_id").equal(hit.arxiv_id),
                    return_properties=["arxiv_id"],
                )
                objs = getattr(fetched, "objects", []) or []
                if objs and getattr(objs[0], "uuid", None):
                    abs_coll.data.update(uuid=objs[0].uuid, properties={"fulltext_ready": True})
            except Exception:
                logger.exception("Failed to mark fulltext_ready for %s", hit.arxiv_id)

        result: Dict = {"processed": processed, "inserted_sections": inserted, "errors": errors}
        if collect_sections:
            # flatten for convenience, also include grouped
            flat: List[Dict] = []
            for _, items in collected.items():
                flat.extend(items)
            result["sections_flat"] = flat
            result["sections_by_paper"] = dict(collected)
        return result
    finally:
        client.close()
