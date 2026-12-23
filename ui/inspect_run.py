"""Read-only views over a run workspace: files, agent steps, LLM calls, inter-agent messages."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

TEXT_EXT = {".md", ".txt", ".py", ".json", ".jsonl", ".yaml", ".yml", ".tex", ".bib", ".log", ".csv", ".cfg", ".toml", ".sh", ".html", ".out", ".err"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}
# The experiment runner (AI-Scientist-v2) writes research_summary.json; it never wrote experiment_results.json, so
# the panel showed "Experiment results: not yet" for every run.
EXPERIMENT_RESULT_FILES = {"research_summary.json", "experiment_results.json"}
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


MANAGER = "manager_agent"
_CLASS_NAME = re.compile(r"[A-Z][A-Za-z0-9]*Agent")


def agent_label(value: Any) -> Any:
    """`ResourcePreparationAgent` -> `resource_preparation_agent`; any other value is returned as it is.

    Until the fifteenth run (2026-12-23) step backups carried the agent's class name, because smolagents overwrote
    `agent_name` in its constructor. Runs that are already on disk are read with the names the panel uses.
    """
    if isinstance(value, str) and _CLASS_NAME.fullmatch(value):
        return re.sub(r"(?<!^)(?=[A-Z])", "_", value).lower()
    return value
_AGENT_CALL = re.compile(r"\b([a-z][a-z0-9_]*_agent)\s*\(")
_STRING = re.compile(r'("""|\'\'\'|"|\')(.*?)\1', re.S)
_CALL = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_NOT_TOOLS = {
    "print", "len", "str", "int", "float", "list", "dict", "set", "tuple", "range", "enumerate", "zip", "sorted", "open",
    "json", "loads", "dumps", "isinstance", "min", "max", "sum", "any", "all", "abs", "round", "type", "repr", "format",
    "join", "split", "strip", "replace", "append", "extend", "get", "items", "keys", "values", "lower", "upper",
    "startswith", "endswith", "read", "write", "exists", "Exception", "ValueError", "KeyError", "if", "for", "while",
    "return", "def", "class", "with", "not", "and", "or", "in", "is", "elif", "else", "try", "except", "lambda",
}


def _code_of(data: Dict[str, Any]) -> str:
    code = data.get("code_action")
    if code:
        return str(code)
    calls = data.get("tool_calls")
    if isinstance(calls, list):
        return "\n".join(str(c) for c in calls)
    return str(calls or "")


def _first_string_arg(text: str) -> str:
    m = _STRING.search(text)
    return (m.group(2) if m else "").strip()


def delegations_in(code: str) -> List[Dict[str, str]]:
    """Which worker agents a code block calls, with the task text it hands them."""
    out: List[Dict[str, str]] = []
    for m in _AGENT_CALL.finditer(code or ""):
        name = m.group(1)
        if name == MANAGER:
            continue
        depth, i, j = 1, m.end(), m.end()
        while j < len(code) and depth:
            depth += {"(": 1, ")": -1}.get(code[j], 0)
            j += 1
        args = code[i:j - 1] if depth == 0 else code[i:i + 3000]
        task = re.sub(r"\s+", " ", _first_string_arg(args))
        if not any(d["agent"] == name and d["task"] == task for d in out):
            out.append({"agent": name, "task": task[:600]})
    return out


def tools_in(code: str, skip: set) -> List[str]:
    out: List[str] = []
    code = _STRING.sub('""', code or "")  # text inside string literals (task descriptions) is not a call
    for m in _CALL.finditer(code):
        name = m.group(1)
        if name in _NOT_TOOLS or name in skip or name in out or name.endswith("_agent"):
            continue
        out.append(name)
        if len(out) >= 8:
            break
    return out


def thought_of(model_output: Optional[str]) -> str:
    text = (model_output or "").split("```", 1)[0].strip()
    text = re.sub(r"^(thought|thoughts)\s*:\s*", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", text)
    return text[:240]


def _llm_call_times(base: Path) -> List[Dict[str, Any]]:
    """(timestamp, agent, output text) of every logged model call, oldest first."""
    out = []
    for rec in _iter_jsonl(base / "agent_llm_calls.jsonl"):
        ts = _iso_to_ts(rec.get("timestamp"))
        if ts is None:
            continue
        content = (rec.get("output") or {}).get("content")
        if isinstance(content, list):
            content = " ".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
        out.append({"ts": ts, "agent": rec.get("agent_name") or rec.get("agent_type") or "unknown",
                    "output": str(content or ""), "status": rec.get("status"), "duration_ms": (rec.get("output") or {}).get("duration_ms")})
    out.sort(key=lambda r: r["ts"])
    return out


def _iso_to_ts(value: Any) -> Optional[float]:
    if not value:
        return None
    try:
        from datetime import datetime
        return datetime.fromisoformat(str(value)).timestamp()
    except ValueError:
        return None


def _agent_for_span(calls: List[Dict[str, Any]], start: Optional[float], end: Optional[float]) -> Optional[str]:
    """Older backups do not name the agent: the first model call inside the step's time span was its own."""
    if not start or not end:
        return None
    for c in calls:
        if c["ts"] > end + 1:
            break
        if start - 1 <= c["ts"] <= end + 1:
            return c["agent"]
    return None


def steps(base: Path, limit: int = 500) -> List[Dict[str, Any]]:
    """
    Action steps of every agent, oldest first, with the fields the timeline needs:
    agent, session (1 = first launcher, 2 = first resume, ...), parent (key of the manager step that was running
    when a worker took this step), delegations, tools, thought, is_final_answer.
    """
    out: List[Dict[str, Any]] = []
    seen = set()
    if not base.is_dir():
        return out
    calls = None
    for path in sorted(base.rglob("memory_backup/*.jsonl")):
        path_agent = _agent_from_path(base, path)
        for line in _iter_jsonl(path):
            data = line.get("data") or {}
            timing = data.get("timing") or {}
            start, end = timing.get("start_time"), timing.get("end_time")
            agent = agent_label(line.get("agent"))
            if not agent:
                if calls is None:
                    calls = _llm_call_times(base)
                agent = _agent_for_span(calls, start, end) or path_agent
            key = (agent, line.get("step_number"), line.get("timestamp"))
            if key in seen:
                continue
            seen.add(key)
            code = _code_of(data)
            delegations = delegations_in(code) if agent == MANAGER else []
            out.append({
                "key": f"{agent}:{line.get('step_number')}:{start or line.get('timestamp')}",
                "agent": agent,
                "pid": line.get("pid"),
                "step": line.get("step_number"),
                "type": line.get("step_type"),
                "start": start,
                "end": end,
                "duration": (end - start) if start and end else None,
                "is_final_answer": bool(data.get("is_final_answer")),
                "delegations": delegations,
                "tools": tools_in(code, {d["agent"] for d in delegations}),
                "thought": thought_of(data.get("model_output")),
                "tool_calls": _trunc(data.get("tool_calls"), 4000),
                "model_output": _trunc(data.get("model_output"), 6000),
                "observations": _trunc(data.get("observations"), 6000),
                "error": data.get("error"),
            })
    out.sort(key=lambda s: (s["start"] or 0, s["step"] or 0))
    _assign_sessions_and_parents(out)
    return out[-limit:]


def _assign_sessions_and_parents(steps_: List[Dict[str, Any]]) -> None:
    session, last_pid, last_manager_step = 0, None, None
    for s in steps_:
        if s.get("pid"):
            if s["pid"] != last_pid:
                session += 1
                last_pid, last_manager_step = s["pid"], None
        elif session == 0 or (s["agent"] == MANAGER and last_manager_step is not None and (s["step"] or 0) <= last_manager_step):
            session += 1           # a manager restarting from step 1 means a new launcher (resume)
            last_manager_step = None
        if s["agent"] == MANAGER:
            last_manager_step = s["step"] or 0
        s["session"] = session
        s["parent"] = None
    managers = [s for s in steps_ if s["agent"] == MANAGER]
    for s in steps_:
        if s["agent"] == MANAGER or not s["start"]:
            continue
        best = None
        for m in managers:
            if m["session"] != s["session"] or not m["start"] or not m["end"]:
                continue
            if m["start"] <= s["start"] and m["end"] >= (s["end"] or s["start"]):
                if best is None or (m["end"] - m["start"]) < (best["end"] - best["start"]):
                    best = m
        if best:
            s["parent"] = best["key"]


def activity(base: Path, running: bool) -> Dict[str, Any]:
    """
    What the run is doing right now, for the timeline header. Steps are only written when they finish, so the
    step in progress is reconstructed from the model-call log: the manager's latest call (after its last finished
    step) holds the code it is executing, including the delegation; the newest call overall says which agent is
    thinking at the moment.
    """
    all_steps = steps(base, limit=5000)
    calls = _llm_call_times(base)
    now = time.time()
    agents: Dict[str, Dict[str, Any]] = {}
    for s in all_steps:
        a = agents.setdefault(s["agent"], {"agent": s["agent"], "steps": 0, "errors": 0, "busy_seconds": 0.0, "last_step_end": None, "sessions": set()})
        a["steps"] += 1
        a["errors"] += 1 if s.get("error") else 0
        a["busy_seconds"] += s.get("duration") or 0
        a["last_step_end"] = max(a["last_step_end"] or 0, s.get("end") or 0) or None
        a["sessions"].add(s["session"])
    for c in calls:
        a = agents.setdefault(c["agent"], {"agent": c["agent"], "steps": 0, "errors": 0, "busy_seconds": 0.0, "last_step_end": None, "sessions": set()})
        a["last_call"] = max(a.get("last_call") or 0, c["ts"])
    for a in agents.values():
        a["sessions"] = sorted(a["sessions"])

    last_call = calls[-1] if calls else None
    manager_steps = [s for s in all_steps if s["agent"] == MANAGER]
    last_manager = manager_steps[-1] if manager_steps else None
    current: Optional[Dict[str, Any]] = None
    manager_calls = [c for c in calls if c["agent"] == MANAGER]
    if manager_calls:
        mc = manager_calls[-1]
        if last_manager is None or (last_manager.get("end") or 0) < mc["ts"]:
            since = mc["ts"]
            worker_steps = [s for s in all_steps if s["agent"] != MANAGER and (s["start"] or 0) >= since - 1]
            # Worker steps logged after this call carry the session of the launcher that is running now (a resumed
            # run restarts the manager at step 1); without any, assume the manager continues its last session.
            session = worker_steps[-1]["session"] if worker_steps else (last_manager["session"] if last_manager else (1 if all_steps or calls else 0))
            same_session = [s for s in manager_steps if s["session"] == session]
            next_step = ((same_session[-1]["step"] or 0) + 1) if same_session else 1
            code = mc["output"]
            delegs = delegations_in(code)
            current = {
                "agent": MANAGER, "step": next_step, "session": session, "since": since,
                "delegations": delegs, "tools": tools_in(code, {d["agent"] for d in delegs}),
                "thought": thought_of(code),
                "worker_steps_done": len(worker_steps),
                "worker_errors": sum(1 for s in worker_steps if s.get("error")),
            }
    active_agent = last_call["agent"] if last_call else None
    return {
        "running": running,
        "now": now,
        "current": current,
        "active_agent": active_agent,
        "last_call": {"agent": last_call["agent"], "at": last_call["ts"], "age": now - last_call["ts"], "status": last_call.get("status")} if last_call else None,
        "agents": sorted(agents.values(), key=lambda a: (a["agent"] != MANAGER, a["agent"])),
        "sessions": sorted({s["session"] for s in all_steps}),
        "steps": all_steps,
    }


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


# Directories that hold *input* documents (downloaded literature), never the run's own outputs.
_INPUT_DIRS = {"downloaded_papers", "papers", "literature", "references", "memory_backup", "__pycache__", ".git"}


def _rel(base: Path, p: Path) -> str:
    return str(p.relative_to(base)).replace("\\", "/")


def _is_output(base: Path, p: Path) -> bool:
    return not any(part in _INPUT_DIRS or part.startswith(".") for part in p.relative_to(base).parts[:-1])


def deliverables(base: Path) -> Dict[str, Any]:
    """The files a finished run is supposed to leave behind, so the UI can point at them directly.

    paper: the compiled paper (paper_workspace/final_paper.pdf by convention; otherwise the newest PDF the
    run produced, ignoring downloaded literature). idea: working_idea.json. reviews: reviewer/proofreading
    reports. experiments: the experiment runner's research_summary.json (results of the best attempt), and
    experiment_results.json where a run wrote one. figures: number of images outside input dirs.
    """
    out: Dict[str, Any] = {"paper": None, "latex": None, "idea": None, "reviews": [], "experiments": [], "figures": 0, "pdfs": []}
    if not base.is_dir():
        return out
    pdfs = [p for p in base.rglob("*.pdf") if p.is_file() and _is_output(base, p)]
    out["pdfs"] = [_rel(base, p) for p in pdfs]
    finals = [p for p in pdfs if p.name == "final_paper.pdf"]
    pick = finals or pdfs
    if pick:
        best = max(pick, key=lambda p: (p.parent.name == "paper_workspace", p.stat().st_mtime))
        out["paper"] = {"path": _rel(base, best), "size": best.stat().st_size, "mtime": best.stat().st_mtime}
        tex = best.with_suffix(".tex")
        if tex.is_file():
            out["latex"] = _rel(base, tex)
    idea = base / "working_idea.json"
    if not idea.is_file():
        found = [p for p in base.rglob("working_idea.json") if _is_output(base, p)]
        idea = found[0] if found else idea
    if idea.is_file():
        out["idea"] = _rel(base, idea)
    seen_results: set = set()
    for p in sorted(base.rglob("*"), key=lambda p: p.stat().st_mtime if p.is_file() else 0, reverse=True):
        if not p.is_file() or not _is_output(base, p):
            continue
        name = p.name.lower()
        if p.suffix.lower() in (".md", ".json", ".txt") and ("review" in name or "proofread" in name) and "memory" not in name:
            out["reviews"].append(_rel(base, p))
        elif name in EXPERIMENT_RESULT_FILES:
            real = os.path.realpath(p)             # other folders link to the same experiment folder
            if "paper_workspace" in p.relative_to(base).parts:
                continue                           # the paper's link to (or copy of) the experiment
            if real not in seen_results:
                seen_results.add(real)
                out["experiments"].append(_rel(base, p))
        elif p.suffix.lower() in IMAGE_EXT:
            out["figures"] += 1
    out["reviews"] = out["reviews"][:10]
    out["experiments"] = out["experiments"][:10]
    return out


def summary(base: Path) -> Dict[str, Any]:
    agents = sorted(p.name for p in base.iterdir() if p.is_dir() and p.name.endswith("_agent")) if base.is_dir() else []
    d = deliverables(base)
    return {"agents": agents, "pdfs": d["pdfs"], "deliverables": d, "files": sum(1 for _ in base.rglob("*")) if base.is_dir() else 0}
