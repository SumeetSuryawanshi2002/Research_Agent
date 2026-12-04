"""
Subprocess job registry for the control panel.

A *job* is a child process we started (a research run, a smoke test) with its console captured
to a log file. The registry is a JSON file under results/ so the panel survives restarts.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
UI_LOGS = RESULTS / "ui_logs"
REGISTRY = RESULTS / ".ui_jobs.json"

_LOCK = threading.RLock()
_PROCS: Dict[str, subprocess.Popen] = {}


def _now() -> float:
    return time.time()


def _load() -> List[Dict[str, Any]]:
    if not REGISTRY.is_file():
        return []
    try:
        return json.loads(REGISTRY.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return []


def _save(jobs: List[Dict[str, Any]]) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    tmp = REGISTRY.with_suffix(".tmp")
    tmp.write_text(json.dumps(jobs, indent=1), encoding="utf-8")
    os.replace(tmp, REGISTRY)


def _pid_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    try:
        p = psutil.Process(pid)
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def free_port(start: int = 5101, end: int = 5199) -> int:
    used = {j.get("callback_port") for j in list_jobs() if j.get("status") == "running"}
    for port in range(start, end):
        if port in used:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("no free interrupt port in range")


def list_jobs(kind: Optional[str] = None) -> List[Dict[str, Any]]:
    with _LOCK:
        jobs = _load()
        changed = False
        for job in jobs:
            if job.get("status") == "running" and job["id"] not in _PROCS and not _pid_alive(job.get("pid")):
                # Started by a previous panel process and gone now: exit code unknown.
                job["status"] = "ended"
                job["ended"] = job.get("ended") or _now()
                changed = True
        if changed:
            _save(jobs)
    jobs.sort(key=lambda j: j.get("started", 0), reverse=True)
    return [j for j in jobs if kind is None or j.get("kind") == kind]


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    for job in list_jobs():
        if job["id"] == job_id:
            return job
    return None


def _update(job_id: str, **fields: Any) -> None:
    with _LOCK:
        jobs = _load()
        for job in jobs:
            if job["id"] == job_id:
                job.update(fields)
                break
        _save(jobs)


def _watch(job_id: str, proc: subprocess.Popen) -> None:
    code = proc.wait()
    job = get_job(job_id) or {}
    status = "stopped" if job.get("stop_requested") else ("finished" if code == 0 else "failed")
    _update(job_id, status=status, exit_code=code, ended=_now())
    _PROCS.pop(job_id, None)


def start_job(kind: str, cmd: List[str], console: Path, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    console.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    kwargs: Dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    log = open(console, "ab")  # noqa: SIM115 (closed by the child's lifetime)
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, **kwargs)
    job = {
        "id": time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:4],
        "kind": kind,
        "status": "running",
        "pid": proc.pid,
        "cmd": cmd,
        "console": str(console),
        "started": _now(),
        "ended": None,
        "exit_code": None,
        **(meta or {}),
    }
    with _LOCK:
        jobs = _load()
        jobs.append(job)
        _save(jobs)
        _PROCS[job["id"]] = proc
    threading.Thread(target=_watch, args=(job["id"], proc), daemon=True).start()
    return job


def stop_job(job_id: str, grace: float = 8.0) -> Dict[str, Any]:
    job = get_job(job_id)
    if not job:
        raise KeyError(job_id)
    if job.get("status") != "running":
        return job
    _update(job_id, stop_requested=True)
    try:
        parent = psutil.Process(job["pid"])
        children = parent.children(recursive=True)
        for p in children:
            try:
                p.terminate()
            except psutil.Error:
                pass
        parent.terminate()
        gone, alive = psutil.wait_procs([parent, *children], timeout=grace)
        for p in alive:
            try:
                p.kill()
            except psutil.Error:
                pass
    except psutil.NoSuchProcess:
        pass
    if job_id not in _PROCS:
        _update(job_id, status="stopped", ended=_now())
    time.sleep(0.2)
    return get_job(job_id) or job


def read_console(job: Dict[str, Any], offset: int = 0, max_bytes: int = 512_000) -> Dict[str, Any]:
    path = Path(job["console"])
    if not path.is_file():
        return {"offset": 0, "text": "", "size": 0}
    size = path.stat().st_size
    if offset < 0 or offset > size:
        offset = max(0, size - max_bytes)
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read(max_bytes)
    return {"offset": offset + len(data), "text": data.decode("utf-8", errors="replace"), "size": size}


def send_interrupt(port: int, instruction: str, mode: str = "m", host: str = "127.0.0.1") -> None:
    """
    Speak the launcher's TCP protocol: 'interrupt', the instruction, two empty lines, then 'm'
    (modify current task) or 'n' (new task). The agent reads it at its next step boundary.
    """
    if mode not in ("m", "n"):
        raise ValueError("mode must be 'm' or 'n'")
    instruction = instruction.strip()
    if not instruction:
        raise ValueError("instruction must not be empty")
    payload = f"interrupt\n{instruction}\n\n\n{mode}\n"
    with socket.create_connection((host, port), timeout=5) as s:
        s.sendall(payload.encode("utf-8"))
        time.sleep(0.2)  # let the listener drain before we close


def python_exe() -> str:
    return sys.executable
