from __future__ import annotations

import io
import re
from typing import List, Tuple, Optional

import requests
from pdfminer.high_level import extract_text_to_fp
from pdfminer.layout import LAParams


def _slugify(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9\-\_ ]+", "", s)
    s = s.strip().lower().replace(" ", "-")
    return s or "section"


_HEADING_RE = re.compile(r"^(?:\d+(?:\.\d+)*\s+)?[A-Z][^a-z\n]{0,3}[A-Za-z].{0,120}$")
_COMMON_HEADINGS = {
    # Front matter
    "introduction",

    # Literature / foundations
    "related work",
    "background",
    "preliminaries",
    "prior work",
    "literature review",

    # Methodology
    "method",
    "methods",
    "approach",
    "our approach",
    "proposed method",
    "proposed approach",
    "model",
    "models",
    "framework",
    "architecture",
    "algorithm",
    "algorithms",
    "design",
    "implementation",
    "system",
    "systems",

    # Theory / analysis
    "theory",
    "analysis",
    "problem formulation",
    "formulation",
    "setup",
    "notation",

    # Experiments / evaluation
    "experiments",
    "experimental setup",
    "experimental results",
    "evaluation",
    "empirical evaluation",
    "case study",
    "case studies",
    "simulation",
    "simulations",
    "benchmark",
    "benchmarks",
    "performance",
    "results",

    # Discussion / interpretation
    "discussion",
    "analysis and discussion",
    "error analysis",
    "ablation study",
    "limitations",

    # Wrap-up
    "conclusion",
    "conclusions",
    "summary",
    "future work",
    "outlook",
}


def _is_likely_heading(line: str) -> bool:
    t = (line or "").strip()
    if not t:
        return False
    # simple signals
    low = t.lower()
    if low in _COMMON_HEADINGS:
        return True
    # for com_head in _COMMON_HEADINGS:
    #     if com_head in low:
    #         return True
    # if _HEADING_RE.match(t):
    #     return True
    # ALL CAPS short lines
    # if len(t) <= 80 and t.upper() == t and any(c.isalpha() for c in t):
    #     return True
    return False


def _split_pdf_text_into_sections(text: str) -> List[Tuple[str, str, str]]:
    """Split raw PDF text into pseudo sections using heuristic headings.

    Returns list of (anchor, title, text).
    """
    if not text:
        return []
    # normalize newlines
    lines = [l.strip() for l in text.splitlines()]
    sections: List[Tuple[str, str, str]] = []
    cur_title: Optional[str] = None
    cur_buf: List[str] = []

    def flush():
        nonlocal cur_title, cur_buf
        body = " ".join([x for x in cur_buf if x])
        if body:
            title = (cur_title or "Document").strip()
            anchor = f"#S-{_slugify(title)[:64]}"
            sections.append((anchor, title, body))
        cur_title = None
        cur_buf = []

    for ln in lines:
        if _is_likely_heading(ln):
            # start a new section
            if cur_buf:
                flush()
            cur_title = ln.strip()
        else:
            cur_buf.append(ln)

    # trailing
    flush()

    # Fallback: if we ended up with single giant section, try coarse pagination split
    if len(sections) <= 1:
        words = (sections[0][2] if sections else text).split()
        chunks: List[str] = []
        i = 0
        max_words = 3000
        overlap = 200
        n = len(words)
        if n > max_words:
            while i < n:
                chunk = words[i : i + max_words]
                chunks.append(" ".join(chunk))
                if i + max_words >= n:
                    break
                i += max(1, max_words - overlap)
        if chunks:
            return [(f"#S-pdf-{idx}", f"PDF Chunk {idx+1}", c) for idx, c in enumerate(chunks)]

    return sections


def fetch_and_parse_pdf_sections(
    arxiv_id_with_version: str, *, user_agent: Optional[str] = None
) -> List[Tuple[str, str, str]]:
    """Fetch PDF and extract pseudo sections.

    This is a best-effort heuristic when HTML and LaTeX parsing are unavailable.
    """
    url = f"https://arxiv.org/pdf/{arxiv_id_with_version}.pdf"
    headers = {"User-Agent": user_agent or "arxivrag/0.1"}
    resp = requests.get(url, headers=headers, timeout=60)
    resp.raise_for_status()

    # Extract text with pdfminer to a buffer
    output = io.StringIO()
    laparams = LAParams()
    extract_text_to_fp(io.BytesIO(resp.content), output, laparams=laparams, output_type="text", codec=None)
    text = output.getvalue()
    output.close()

    return _split_pdf_text_into_sections(text)

