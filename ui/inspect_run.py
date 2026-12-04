"""Read-only views over a run workspace: files, agent steps, LLM calls, inter-agent messages."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

TEXT_EXT = {".md", ".txt", ".py", ".json", ".jsonl", ".yaml", ".yml", ".tex", ".bib", ".log", ".csv", ".cfg", ".toml", ".sh", ".html", ".out", ".err"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}
MAX_TEXT = 400_000


def safe_join(base: Path, rel: str) -> Path:
    base = base.resolve()
    target = (base / rel.lstrip("/\\")).resolve()
    if target != base and base not in target.parents:
        raise PermissionError("path escapes the workspace")
    return target


def file_tree(base: Path, max_entries: int = 3000) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    if not base.is_dir():
        return entries
    for root, dirs, files in os.walk(base):
        dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", ".git"))
        rel_root = os.path.relpath(root, base)
        for name in sorted(files):
            if name.startswith(".ui_"):
                continue
            full = Path(root) / name
            try:
                st = full.stat()
            except OSError:
                continue
            rel = name if rel_root == "." else f"{rel_root}/{name}".replace("\\", "/")
            ext = full.suffix.lower()
            entries.append({
                "path": rel,
                "size": st.st_size,
                "mtime": st.st_mtime,
                "kind": "image" if ext in IMAGE_EXT else "pdf" if ext == ".pdf" else "text" if ext in TEXT_EXT else "binary",
            })
            if len(entries) >= max_entries:
                return entries
    return entries


def read_text_file(path: Path) -> Dict[str, Any]:
    size = path.stat().st_size
    with open(path, "rb") as f:
        data = f.read(MAX_TEXT)
    return {"text": data.decode("utf-8", errors="replace"), "truncated": size > MAX_TEXT, "size": size}


def _trunc(value: Any, n: int) -> Optional[str]:
    if value is None:
        return None
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= n else text[:n] + f"\n… [{len(text) - n} more chars]"


def _agent_from_path(base: Path, path: Path) -> str:
    rel = path.relative_to(base).parts
    if rel and rel[0] != "memory_backup" and not rel[0].endswith("_memory.jsonl"):
        return rel[0]
    return "manager_agent"


def steps(base: Path, limit: int = 500) -> List[Dict[str, Any]]:
    """Action steps from the compaction backups (written live) and saved memory files (written at the end)."""
    out: List[Dict[str, Any]] = []
    seen = set()
    if not base.is_dir():
        return out
    for path in sorted(base.rglob("memory_backup/*.jsonl")):
        agent = _agent_from_path(base, path)
        for line in _iter_jsonl(path):
            data = line.get("data") or {}
            key = (agent, line.get("step_number"), line.get("timestamp"))
            if key in seen:
                continue
            seen.add(key)
            timing = data.get("timing") or {}
            start, end = timing.get("start_time"), timing.get("end_time")
            out.append({
                "agent": agent,
                "step": line.get("step_number"),
                "type": line.get("step_type"),
                "start": start,
                "end": end,
                "duration": (end - start) if start and end else None,
                "tool_calls": _trunc(data.get("tool_calls"), 4000),
                "model_output": _trunc(data.get("model_output"), 6000),
                "observations": _trunc(data.get("observations"), 6000),
                "error": data.get("error"),
            })
    out.sort(key=lambda s: (s["start"] or 0, s["step"] or 0))
    return out[-limit:]


def _iter_jsonl(path: Path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    yield json.loads(raw)
                except json.JSONDecodeError:
                    continue
    except OSError:
        return


def llm_calls(base: Path, last: int = 60) -> Dict[str, Any]:
    path = base / "agent_llm_calls.jsonl"
    per_agent: Dict[str, Dict[str, Any]] = {}
    recent: List[Dict[str, Any]] = []
    total = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "duration_ms": 0, "errors": 0}
    for rec in _iter_jsonl(path):
        total["calls"] += 1
        agent = rec.get("agent_name") or rec.get("agent_type") or "unknown"
        pa = per_agent.setdefault(agent, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "duration_ms": 0, "errors": 0})
        out = rec.get("output") or {}
        usage = out.get("token_usage") or {}
        p, c = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
        if not p and not c and usage.get("total_tokens"):
            p = int(usage["total_tokens"])  # older logs only carried the total
        d = int(out.get("duration_ms") or 0)
        ok = rec.get("status") == "success"
        for bucket in (total, pa):
            bucket["prompt_tokens"] += p
            bucket["completion_tokens"] += c
            bucket["duration_ms"] += d
            bucket["errors"] += 0 if ok else 1
        pa["calls"] += 1
        messages = (rec.get("input") or {}).get("messages") or []
        last_user = ""
        for m in reversed(messages):
            if m.get("role") in ("user", "tool-response"):
                content = m.get("content")
                if isinstance(content, list):
                    content = " ".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
                last_user = str(content or "")
                break
        recent.append({
            "call_id": rec.get("call_id"),
            "timestamp": rec.get("timestamp"),
            "agent": agent,
            "status": rec.get("status"),
            "prompt_tokens": p,
            "completion_tokens": c,
            "duration_ms": d,
            "last_input": _trunc(last_user, 1200),
            "output": _trunc(out.get("content") or rec.get("error") or "", 3000),
        })
    return {"total": total, "per_agent": per_agent, "recent": recent[-last:]}


def messages(base: Path) -> List[Dict[str, Any]]:
    folder = base / "inter_agent_messages"
    out: List[Dict[str, Any]] = []
    if not folder.is_dir():
        return out
    for path in sorted(folder.iterdir(), key=lambda p: p.stat().st_mtime):
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        out.append({"name": path.name, "mtime": path.stat().st_mtime, "text": _trunc(text, 8000)})
    return out


def summary(base: Path) -> Dict[str, Any]:
    agents = sorted(p.name for p in base.iterdir() if p.is_dir() and p.name.endswith("_agent")) if base.is_dir() else []
    pdfs = [str(p.relative_to(base)).replace("\\", "/") for p in base.rglob("*.pdf")] if base.is_dir() else []
    return {"agents": agents, "pdfs": pdfs, "files": sum(1 for _ in base.rglob("*")) if base.is_dir() else 0}
