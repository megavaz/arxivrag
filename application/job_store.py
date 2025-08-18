from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional


DEFAULT_DIR = Path("jobs")


def _jobs_dir() -> Path:
    d = DEFAULT_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def status_path(job_id: str) -> Path:
    return _jobs_dir() / f"{job_id}.status.json"


def result_path(job_id: str) -> Path:
    return _jobs_dir() / f"{job_id}.result.json"


def write_status(job_id: str, obj: Dict[str, Any]) -> None:
    p = status_path(job_id)
    try:
        p.write_text(json.dumps(obj, ensure_ascii=False, indent=0), encoding="utf-8")
    except Exception:
        pass


def write_result(job_id: str, obj: Dict[str, Any]) -> None:
    p = result_path(job_id)
    try:
        p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def read_status(job_id: str) -> Optional[Dict[str, Any]]:
    p = status_path(job_id)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def read_result(job_id: str) -> Optional[Dict[str, Any]]:
    p = result_path(job_id)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None

