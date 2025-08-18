from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from typing import Dict, Generator, List, Optional, Set
import sys
from urllib.parse import urlencode

import feedparser
import requests
import logging


ARXIV_API = "https://export.arxiv.org/api/query"

# Known Computer Science subcategories for wildcard expansion cs.*
CS_SUBCATEGORIES = [
    "cs.AI",
    "cs.CL",
    "cs.CC",
    "cs.CE",
    "cs.CG",
    "cs.CR",
    "cs.CV",
    "cs.CY",
    "cs.DB",
    "cs.DC",
    "cs.DL",
    "cs.DM",
    "cs.DS",
    "cs.ET",
    "cs.FL",
    "cs.GL",
    "cs.GR",
    "cs.GT",
    "cs.HC",
    "cs.IR",
    "cs.IT",
    "cs.LG",
    "cs.LO",
    "cs.MA",
    "cs.MM",
    "cs.MS",
    "cs.NA",
    "cs.NE",
    "cs.NI",
    "cs.OS",
    "cs.PF",
    "cs.PL",
    "cs.RO",
    "cs.SC",
    "cs.SD",
    "cs.SE",
    "cs.SI",
    "cs.SY",
]


def _get_with_retries(
    url: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 30.0,
    retries: int = 3,
    backoff: float = 2.0,
):
    """HTTP GET with simple retry/backoff on timeouts/connection errors.

    Returns a `requests.Response` on success, or None after exhausting retries.
    """
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            return requests.get(url, timeout=timeout, headers=headers)
        except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as e:
            last_err = e
            if attempt < retries - 1:
                sleep_s = backoff ** attempt
                time.sleep(sleep_s)
            else:
                logging.warning("arxiv_api: GET failed after %d attempts: %s", retries, e)
                return None


def _expand_categories(spec: str) -> List[str]:
    """Expand a categories spec into a list.

    - Supports comma/plus separated list: "cs.AI,cs.LG" or "cs.AI+cs.LG"
    - Supports wildcard "cs.*" which expands to CS_SUBCATEGORIES
    - Otherwise returns [spec]
    """
    spec = (spec or "").strip()
    if not spec:
        return ["cs.*"]
    # normalize separators
    tokens = []
    if "," in spec or "+" in spec:
        for part in spec.replace("+", ",").split(","):
            part = part.strip()
            if not part:
                continue
            tokens.append(part)
    else:
        tokens = [spec]

    expanded: List[str] = []
    for t in tokens:
        if t.endswith(".*") and t.startswith("cs"):
            expanded.extend(CS_SUBCATEGORIES)
        else:
            expanded.append(t)
    # de-dup preserve order
    seen: Set[str] = set()
    out = []
    for c in expanded:
        if c not in seen:
            out.append(c)
            seen.add(c)
    return out


def _entry_to_record(entry) -> Dict:
    # arXiv id with version comes from the id URL path
    arxiv_id_with_version = entry.get("id", "").rstrip("/").split("/")[-1]

    title = (entry.get("title") or "").strip()
    abstract = (entry.get("summary") or "").strip()

    # authors list to a comma-separated string
    authors = ", ".join([a.get("name", "").strip() for a in entry.get("authors", [])])

    # primary category
    primary_cat = ""
    if entry.get("tags"):
        for t in entry["tags"]:
            if t.get("term"):
                primary_cat = t["term"]
                break

    version = ""
    if "v" in arxiv_id_with_version:
        version = arxiv_id_with_version.split("v")[-1]

    pdf_url = f"https://arxiv.org/pdf/{arxiv_id_with_version}.pdf"
    html_url = f"https://arxiv.org/html/{arxiv_id_with_version}"

    updated = None
    if entry.get("updated_parsed"):
        updated = datetime(*entry.updated_parsed[:6], tzinfo=timezone.utc)
    published = None
    if entry.get("published_parsed"):
        published = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)

    return {
        "arxiv_id": arxiv_id_with_version,
        "title": title,
        "abstract": abstract,
        "authors": authors,
        "primary_cat": primary_cat,
        "version": version,
        "pdf_url": pdf_url,
        "html_url": html_url,
        "updated": updated,
        "published": published,
    }


def iter_cs_recent(
    days: int = 3,
    page_size: int = 100,
    delay_seconds: float = 3.1,
    daily_cap: int = 2500,
    categories: str = "cs.*",
    sort_by: str = "updated",
    user_agent: Optional[str] = None,
    max_start: int = 400,
) -> Generator[Dict, None, None]:
    """Yield recent cs.* entries from arXiv API respecting rate limits.

    - Uses lastUpdatedDate desc, stops when entries are older than cutoff
    - Sleeps ~3.1s between requests to satisfy arXiv guidance
    - Stops once daily_cap entries have been returned
    """
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    fetched = 0
    headers = {"User-Agent": (user_agent or "arxivrag/0.1")}
    cats = _expand_categories(categories)
    seen: Set[str] = set()

    for cat in cats:
        if fetched >= daily_cap:
            break

        start = 0
        while True:
            if fetched >= daily_cap or start >= max_start:
                break
            params = {
                "search_query": f"cat:{cat}",
                "sortBy": ("submittedDate" if sort_by == "submitted" else "lastUpdatedDate"),
                "sortOrder": "descending",
                "start": start,
                "max_results": page_size,
            }
            url = f"{ARXIV_API}?{urlencode(params)}"
            resp = _get_with_retries(url, headers=headers, timeout=30.0, retries=3, backoff=2.0)
            if resp is None:
                # give up on this subcategory page and move on
                break
            resp.raise_for_status()
            feed = feedparser.parse(resp.text)

            if not feed.entries:
                break

            stop_due_to_cutoff = False
            for e in feed.entries:
                rec = _entry_to_record(e)
                ts = rec["published"] if sort_by == "submitted" else rec["updated"]
                if ts is not None and ts < cutoff:
                    stop_due_to_cutoff = True
                    continue
                if rec["arxiv_id"] in seen:
                    continue
                seen.add(rec["arxiv_id"])
                yield rec
                fetched += 1
                if fetched >= daily_cap:
                    break

            if stop_due_to_cutoff or fetched >= daily_cap:
                break

            start += page_size
            time.sleep(delay_seconds)
