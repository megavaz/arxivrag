from __future__ import annotations

from typing import List, Dict
from urllib.parse import urlsplit
from pathlib import Path

from langchain_openai import ChatOpenAI

from application.settings import Settings


PROMPT_PATH = Path(__file__).parent / "prompts" / "grounded_answer.txt"


def _load_prompt_template() -> str:
    try:
        return PROMPT_PATH.read_text(encoding="utf-8")
    except Exception:
        # Fallback default prompt
        return (
            "You are a careful, precise research assistant.\n\n"
            "Answer the user's question using only the information from the provided context excerpts. "
            "Cite sources using the exact keys [arxiv_id:section] shown with each excerpt. If unsure, say so.\n\n"
            "Question:\n{question}\n\nContext (numbered; citation keys provided):\n{numbered_context}\n\n"
            "Now provide the best possible answer grounded in the context."
        )


def _make_section_cite_key(ch: Dict) -> str:
    arxiv_id = (ch.get("arxiv_id") or "").strip()
    anchor = (ch.get("html_anchor") or "").strip().lstrip('#')
    section = anchor if anchor else (ch.get("section_path") or "").strip()
    section = section if section else "section"
    return f"{arxiv_id}:{section}"


def _format_numbered_context(top_chunks: List[Dict], max_chars: int = 2000) -> str:
    """Format retrieved chunks into a numbered list with brief metadata.

    top_chunks items: {arxiv_id, section_path, html_anchor, text, version, html_url, score}
    """
    lines: List[str] = []
    for idx, ch in enumerate(top_chunks, start=1):
        title = (ch.get("section_path") or "").strip()
        arxiv_id = ch.get("arxiv_id") or ""
        url = ch.get("html_url") or f"https://arxiv.org/html/{arxiv_id}"
        anchor = ch.get("html_anchor") or ""
        url_full = f"{url}{anchor}" if anchor else url
        cite_key = _make_section_cite_key(ch)
        text = (ch.get("text") or "").strip()
        # Soft limit to keep prompt size in check per item
        if len(text) > max_chars:
            text = text[: max_chars - 3] + "..."
        header = f"[{idx}] [{cite_key}] {title} — {url_full}"
        lines.append(header)
        lines.append(text)
        lines.append("")
    return "\n".join(lines).strip()


def generate_answer(settings: Settings, question: str, top_chunks: List[Dict]) -> str:
    """Call chat model with grounded prompt and return free-form answer text.

    Does not require the model to output JSON. We will compute citations separately.
    """
    if not settings.openai_api_key:
        # No API key; return a fallback message
        return "No LLM configured. Unable to generate an answer."

    llm = ChatOpenAI(
        model=settings.openai_chat_model,
        temperature=settings.openai_chat_temperature,
        max_tokens=settings.openai_chat_max_tokens,
        api_key=settings.openai_api_key,
    )

    tmpl = _load_prompt_template()
    numbered = _format_numbered_context(top_chunks)
    prompt = tmpl.format(question=question, numbered_context=numbered)

    resp = llm.invoke(prompt)
    content = getattr(resp, "content", "").strip()
    return content or ""


def _strip_version(arxiv_id: str) -> str:
    # Remove trailing version suffix like v1, v2, ...
    s = (arxiv_id or "").strip()
    i = s.rfind("v")
    if i != -1 and s[i + 1 :].isdigit():
        return s[:i]
    return s


def compute_citation_links(top_chunks: List[Dict]) -> List[str]:
    """Derive a list of unique arXiv HTML links from the used chunks.

    We deduplicate at the paper level (ignore anchors) to produce a clean citation list.
    """
    seen = set()
    links: List[str] = []
    for ch in top_chunks:
        arxiv_id = ch.get("arxiv_id")
        base_id = _strip_version(arxiv_id) if arxiv_id else ""
        if not base_id:
            # Try to extract from html_url if present
            raw = ch.get("html_url") or ""
            if raw:
                parts = urlsplit(raw)
                tail = parts.path.rstrip("/").split("/")[-1]
                base_id = _strip_version(tail)
        if base_id:
            url = f"https://arxiv.org/abs/{base_id}"
        else:
            # final fallback to raw html_url
            url = ch.get("html_url") or None
        if url and url not in seen:
            seen.add(url)
            links.append(url)
    return links
