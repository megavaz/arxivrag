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


if __name__ == "__main__":
    main()
