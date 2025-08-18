from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict

import requests


def main() -> None:
    parser = argparse.ArgumentParser(description="Send a query to the arxivrag FastAPI server and print the result")
    parser.add_argument("question", help="User query text")
    parser.add_argument("--url", default="http://127.0.0.1:8000/query", help="Server /query endpoint URL")
    parser.add_argument("--timeout", type=int, default=300, help="HTTP timeout seconds for the request")
    parser.add_argument("--n", type=int, default=30, help="How many abstracts to retrieve")
    parser.add_argument("--m", type=int, default=8, help="How many top abstracts to cache sections for")
    parser.add_argument("--alpha", type=float, default=0.5, help="Hybrid weight: vector vs BM25 [0..1]")
    parser.add_argument(
        "--fusion",
        choices=["relative", "ranked"],
        default="relative",
        help="Hybrid fusion type: relative (RelativeScore) or ranked (RRF)",
    )
    parser.add_argument(
        "--include-sections",
        action="store_true",
        help="Include parsed section chunks in response",
    )
    parser.add_argument(
        "--sections-per-paper",
        type=int,
        default=0,
        help="Max chunks to include per paper when --include-sections is set; 0 means no limit",
    )
    parser.add_argument("--section-alpha", type=float, default=0.5, help="Hybrid weight for section-level search")
    parser.add_argument(
        "--section-fusion",
        choices=["relative", "ranked"],
        default="relative",
        help="Fusion type for section-level search",
    )
    parser.add_argument("--section-limit", type=int, default=20, help="How many section chunks to retrieve before top-k")
    parser.add_argument("--k", type=int, default=8, help="How many top chunks to return")
    parser.add_argument("--parse", choices=["html", "latex"], default="html", help="Parsing mode for papers")
    parser.add_argument("--no-expand", action="store_true", help="Disable query expansion prompts")
    parser.add_argument("--max-expanded-queries", type=int, default=20, help="Cap on expanded queries")
    parser.add_argument(
        "--cross-fusion",
        choices=["relative", "ranked"],
        default="ranked",
        help="Fusion across query variants: relative (score sum) or ranked (RRF)",
    )
    parser.add_argument("--no-answer", action="store_true", help="Disable answer generation; return hits only")
    parser.add_argument("--async", dest="async_mode", action="store_true", help="Use async API and poll progress")
    parser.add_argument("--progress-interval", type=float, default=1.5, help="Polling interval seconds for progress")

    args = parser.parse_args()

    payload: Dict[str, Any] = {
        "query": args.question,
        "n": args.n,
        "m": args.m,
        "alpha": args.alpha,
        "fusion": args.fusion,
    }
    payload["expand_queries"] = (not args.no_expand)
    payload["max_expanded_queries"] = args.max_expanded_queries
    payload["cross_fusion"] = args.cross_fusion
    if args.include_sections:
        payload["include_sections"] = True
        payload["sections_per_paper"] = args.sections_per_paper
    payload["section_alpha"] = args.section_alpha
    payload["section_fusion"] = args.section_fusion
    payload["section_limit"] = args.section_limit
    payload["k"] = args.k
    payload["parse_mode"] = args.parse
    payload["return_answer"] = (not args.no_answer)

    if not args.async_mode:
        try:
            resp = requests.post(args.url, json=payload, timeout=args.timeout)
        except Exception as e:
            print(f"Request failed: {e}", file=sys.stderr)
            sys.exit(2)

        if not resp.ok:
            print(f"Error {resp.status_code}: {resp.text}", file=sys.stderr)
            sys.exit(1)

        try:
            data = resp.json()
        except Exception:
            print(resp.text)
            return

        print(json.dumps(data, indent=2, ensure_ascii=False))
        print("\n\n=== Final Response ===")
        if "answer" in data and data["answer"]:
            print(data["answer"])
        else:
            print("No answer generated; check top chunks for details.")
        return

    # Async mode: derive base and use /query_async with status polling
    from urllib.parse import urljoin
    base_url = args.url.rsplit("/", 1)[0] + "/"
    url_query_async = urljoin(base_url, "query_async")
    url_status = urljoin(base_url, "query_status/")
    url_result = urljoin(base_url, "query_result/")

    try:
        r = requests.post(url_query_async, json=payload, timeout=args.timeout)
    except Exception as e:
        print(f"Failed to start async job: {e}", file=sys.stderr)
        sys.exit(2)
    if not r.ok:
        print(f"Error starting job {r.status_code}: {r.text}", file=sys.stderr)
        sys.exit(1)
    job = r.json()
    job_id = job.get("job_id")
    if not job_id:
        print("No job_id returned", file=sys.stderr)
        sys.exit(1)

    print(f"Started job {job_id}. Polling progress...", flush=True)
    import time as _time
    last_stage = None
    last_percent = None
    try:
        while True:
            s = requests.get(url_status + job_id, timeout=max(5, int(args.progress_interval) + 2))
            if s.ok:
                status = s.json()
                stage = status.get("stage")
                percent = status.get("percent")
                stat = status.get("status")
                if stage and (stage != last_stage or percent != last_percent):
                    pct = int(percent * 100) if isinstance(percent, (int, float)) else 0
                    print(f"- {stage} ({pct}%)")
                    last_stage = stage
                    last_percent = percent
                if stat in ("done", "error"):
                    break
            _time.sleep(args.progress_interval)
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        sys.exit(130)

    res = requests.get(url_result + job_id, timeout=args.timeout)
    if not res.ok:
        print(f"Error fetching result {res.status_code}: {res.text}", file=sys.stderr)
        sys.exit(1)
    data = res.json()
    if data.get("status") != "done":
        print(json.dumps(data, indent=2, ensure_ascii=False))
        sys.exit(1 if data.get("status") == "error" else 0)
    print(json.dumps(data, indent=2, ensure_ascii=False))
    if data.get("result", {}).get("answer"):
        print("\n\n=== Final Response ===")
        print(data["result"]["answer"])


if __name__ == "__main__":
    main()
