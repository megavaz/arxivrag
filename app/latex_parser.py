from __future__ import annotations

import io
import re
import tarfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import requests


LATEX_SECTION_CMD_RE = re.compile(r"\\(section|subsection|subsubsection)\*?\{([^}]*)\}")
INPUT_CMD_RE = re.compile(r"\\(input|include)\{([^}]*)\}")
COMMENT_RE = re.compile(r"(^|[^\\])%.*?$", re.MULTILINE)


@dataclass
class LatexSection:
    anchor: str
    path: str
    text: str


def _slugify(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9\-\_ ]+", "", s)
    s = s.strip().lower().replace(" ", "-")
    return s or "section"


def _choose_main_tex(files: Dict[str, str]) -> Optional[str]:
    # Prefer a .tex with \documentclass
    candidates = [p for p in files if p.lower().endswith(".tex")]
    for p in candidates:
        if "\\documentclass" in files[p]:
            return p
    return candidates[0] if candidates else None


def _expand_inputs(tex: str, files: Dict[str, str], depth: int = 0, max_depth: int = 5) -> str:
    if depth >= max_depth:
        return tex

    def repl(m: re.Match) -> str:
        name = m.group(2).strip()
        if not name:
            return ""
        # Try variations with/without .tex
        candidates = [name, f"{name}.tex"]
        for cand in candidates:
            if cand in files:
                return _expand_inputs(files[cand], files, depth + 1, max_depth)
        return ""

    return INPUT_CMD_RE.sub(repl, tex)


def _strip_comments(tex: str) -> str:
    return COMMENT_RE.sub(lambda m: m.group(1), tex)


def _extract_sections_from_tex(tex: str) -> List[LatexSection]:
    sections: List[LatexSection] = []
    matches = list(LATEX_SECTION_CMD_RE.finditer(tex))
    if not matches:
        # Fallback: return the whole doc as one section
        body = tex
        body = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^}]*\})?", " ", body)  # drop simple macros
        body = re.sub(r"\$\$.*?\$\$", " ", body, flags=re.DOTALL)  # drop display math
        body = re.sub(r"\$.*?\$", " ", body, flags=re.DOTALL)  # drop inline math
        body = re.sub(r"\s+", " ", body)
        sections.append(LatexSection(anchor="#S-1", path="Document", text=body.strip()))
        return sections

    # Detect start of appendices, if declared
    pos_appendix = tex.find("\\appendix")

    # Append sentinel end
    spans: List[Tuple[int, int, str, str]] = []  # (start, end_of_title, level, title)
    for m in matches:
        level = m.group(1)
        title = m.group(2)
        spans.append((m.start(), m.end(), level, title))
    spans.append((len(tex), len(tex), "end", ""))

    # Track hierarchical path
    path_stack: Dict[str, str] = {}
    for i in range(len(spans) - 1):
        start, _, level, title = spans[i]
        # If \appendix is present and this section starts after it, skip
        if pos_appendix != -1 and start >= pos_appendix:
            continue
        next_start, _, _, _ = spans[i + 1]
        content = tex[spans[i][1] : next_start]

        if level == "section":
            path_stack = {"section": title}
        elif level == "subsection":
            path_stack["subsection"] = title
        elif level == "subsubsection":
            path_stack["subsubsection"] = title

        # Build path like "Section / Subsection / Subsubsection"
        components = [
            path_stack.get("section", ""),
            path_stack.get("subsection", ""),
            path_stack.get("subsubsection", ""),
        ]
        path = " / ".join([c for c in components if c])
        anchor = f"#S-{_slugify(path)[:64]}"

        body = content
        # Drop common environments roughly
        body = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", " ", body, flags=re.DOTALL)
        body = re.sub(r"\\begin\{table\}.*?\\end\{table\}", " ", body, flags=re.DOTALL)
        # Drop math and commands
        body = re.sub(r"\$\$.*?\$\$", " ", body, flags=re.DOTALL)
        body = re.sub(r"\$.*?\$", " ", body, flags=re.DOTALL)
        body = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^}]*\})?", " ", body)
        body = re.sub(r"\s+", " ", body)

        text = body.strip()
        if text:
            sections.append(LatexSection(anchor=anchor, path=path or title, text=text))

    return sections


def fetch_and_parse_latex_sections(
    arxiv_id_with_version: str, *, user_agent: Optional[str] = None
) -> List[Tuple[str, str, str]]:
    """Fetch arXiv LaTeX source tarball and extract sections.

    Returns a list of (anchor, section_path, text).
    """
    url = f"https://arxiv.org/src/{arxiv_id_with_version}"
    headers = {"User-Agent": user_agent or "arxivrag/0.1"}
    resp = requests.get(url, headers=headers, timeout=60)
    resp.raise_for_status()

    # Open tarball
    data = io.BytesIO(resp.content)
    try:
        tf = tarfile.open(fileobj=data, mode="r:gz")
    except tarfile.ReadError:
        data.seek(0)
        tf = tarfile.open(fileobj=data, mode="r:*")

    files: Dict[str, str] = {}
    for m in tf.getmembers():
        if not m.isfile():
            continue
        if not m.name.lower().endswith((".tex", ".sty", ".cls", ".bib")):
            continue
        f = tf.extractfile(m)
        if f is None:
            continue
        try:
            files[m.name] = f.read().decode("utf-8", errors="ignore")
        finally:
            f.close()

    if not files:
        return []

    main = _choose_main_tex(files)
    if not main:
        return []

    tex = files[main]
    tex = _strip_comments(tex)
    tex = _expand_inputs(tex, files)
    sections = _extract_sections_from_tex(tex)
    return [(s.anchor, s.path, s.text) for s in sections]
