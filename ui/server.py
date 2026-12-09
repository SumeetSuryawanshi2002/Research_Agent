"""
FastAPI backend of the control panel.

    python -m ui                 # http://127.0.0.1:8765

Everything here is local: it starts/stops launcher subprocesses, tails their consoles, reads the run
workspaces, edits the LLM profiles in configs/llm and pings the model endpoints. No authentication:
keep it on localhost or behind an SSH tunnel.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import inspect_run, jobs, profiles

ROOT = jobs.ROOT

# Same .env the launcher reads (OLLAMA_HOST_URL, VLLM_*_URL, ...), so profile placeholders resolve to
# the same servers in the panel and in the runs it starts.
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
except ImportError:  # pragma: no cover
    pass
RESULTS = jobs.RESULTS
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Research Agent Control Panel", version="0.1", docs_url="/api/docs", redoc_url=None)


# ----------------------------------------------------------------------------- helpers


def _job_or_404(job_id: str) -> Dict[str, Any]:
    job = jobs.get_job(job_id)
    if not job:
        raise HTTPException(404, f"unknown job {job_id}")
    return job


def _workspace_or_404(job_or_name: str) -> Path:
    job = jobs.get_job(job_or_name)
    if job and job.get("workspace"):
        base = Path(job["workspace"])
    else:
        try:
            base = inspect_run.safe_join(RESULTS, job_or_name)
        except PermissionError as exc:
            raise HTTPException(400, str(exc)) from exc
    if not base.is_dir():
        raise HTTPException(404, "workspace not found")
    return base


def _public(job: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(job)
    out.pop("cmd", None)
    out["elapsed"] = (job.get("ended") or time.time()) - job.get("started", time.time())
    if job.get("workspace"):
        out["workspace_name"] = Path(job["workspace"]).name
    return out


# ----------------------------------------------------------------------------- runs


class NewRun(BaseModel):
    task: str = Field(..., min_length=5, max_length=20000)
    profile: Optional[str] = None
    resume_workspace: Optional[str] = None
    enable_planning: bool = False
    planning_interval: int = 5
    debug: bool = False
    phoenix: bool = False
    model_override: Optional[str] = None
    label: Optional[str] = None


@app.get("/api/runs")
def list_runs() -> List[Dict[str, Any]]:
    known = {j.get("workspace") for j in jobs.list_jobs("run")}
    out = [_public(j) for j in jobs.list_jobs("run")]
    # Workspaces produced outside the panel (CLI runs) are listed read-only.
    if RESULTS.is_dir():
        for p in sorted(RESULTS.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if p.is_dir() and p.name != "ui_logs" and str(p) not in known:
                out.append({
                    "id": p.name, "kind": "run", "status": "external", "workspace": str(p), "workspace_name": p.name,
                    "started": p.stat().st_ctime, "ended": p.stat().st_mtime, "elapsed": p.stat().st_mtime - p.stat().st_ctime,
                    "task": None, "profile": None, "console": None, "pid": None, "exit_code": None,
                })
    return out


@app.post("/api/runs", status_code=201)
def start_run(req: NewRun) -> Dict[str, Any]:
    profile = req.profile or profiles.active_profile()
    if not profile:
        raise HTTPException(400, "no profile selected and none active")
    try:
        profiles.profile_path(profile)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(400, f"unknown profile {profile}") from exc
    port = jobs.free_port()
    if req.resume_workspace:
        workspace = _workspace_or_404(req.resume_workspace)
    else:
        workspace = RESULTS / f"freephdlabor_{time.strftime('%Y%m%d_%H%M%S')}"
        workspace.mkdir(parents=True, exist_ok=False)
    cmd = [jobs.python_exe(), "launch_multiagent.py", "--no-log-redirect", "--profile", profile,
           "--callback-port", str(port), "--task", req.task]
    cmd += ["--resume", str(workspace)] if req.resume_workspace else ["--workspace", str(workspace)]
    if req.enable_planning:
        cmd += ["--enable-planning", "--planning-interval", str(req.planning_interval)]
    if req.debug:
        cmd.append("--debug")
    if req.phoenix:
        cmd.append("--phoenix")
    if req.model_override:
        cmd += ["--model", req.model_override]
    (workspace / ".ui_task.json").write_text(json.dumps({"task": req.task, "profile": profile, "label": req.label}, indent=1), encoding="utf-8")
    job = jobs.start_job("run", cmd, workspace / "console.log", meta={
        "task": req.task, "profile": profile, "workspace": str(workspace), "callback_port": port,
        "label": req.label, "resumed": bool(req.resume_workspace),
    })
    return _public(job)


@app.get("/api/runs/{run_id}")
def run_detail(run_id: str) -> Dict[str, Any]:
    job = jobs.get_job(run_id)
    base = _workspace_or_404(run_id)
    if job:
        info = _public(job)
    else:
        st = base.stat()
        info = {"id": run_id, "status": "external", "workspace": str(base), "workspace_name": base.name,
                "started": st.st_ctime, "ended": st.st_mtime, "elapsed": st.st_mtime - st.st_ctime}
    if not info.get("task"):
        meta = base / ".ui_task.json"
        if meta.is_file():
            try:
                info.update({k: v for k, v in json.loads(meta.read_text(encoding="utf-8")).items() if v and not info.get(k)})
            except json.JSONDecodeError:
                pass
    info["summary"] = inspect_run.summary(base)
    return info


@app.post("/api/runs/{run_id}/stop")
def stop_run(run_id: str) -> Dict[str, Any]:
    _job_or_404(run_id)
    return _public(jobs.stop_job(run_id))


class Interrupt(BaseModel):
    instruction: str = Field(..., min_length=1, max_length=20000)
    mode: str = Field("m", pattern="^[mn]$")


@app.post("/api/runs/{run_id}/interrupt")
def interrupt_run(run_id: str, req: Interrupt) -> Dict[str, Any]:
    job = _job_or_404(run_id)
    if job.get("status") != "running":
        raise HTTPException(409, "run is not running")
    try:
        jobs.send_interrupt(job["callback_port"], req.instruction, req.mode)
    except (OSError, ValueError) as exc:
        raise HTTPException(502, f"could not reach the agent's interrupt port: {exc}") from exc
    note = {"time": time.time(), "mode": req.mode, "instruction": req.instruction}
    log = Path(job["workspace"]) / ".ui_interrupts.jsonl"
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps(note) + "\n")
    return {"ok": True, "note": "queued; the agent reads it at its next step boundary"}


@app.get("/api/runs/{run_id}/interrupts")
def list_interrupts(run_id: str) -> List[Dict[str, Any]]:
    base = _workspace_or_404(run_id)
    return list(inspect_run._iter_jsonl(base / ".ui_interrupts.jsonl"))


@app.get("/api/runs/{run_id}/console")
def console(run_id: str, offset: int = Query(0)) -> Dict[str, Any]:
    job = jobs.get_job(run_id)
    if not job:
        base = _workspace_or_404(run_id)
        job = {"console": str(base / "console.log")}
    return jobs.read_console(job, offset)


@app.get("/api/runs/{run_id}/console/stream")
async def console_stream(run_id: str, offset: int = Query(0)) -> StreamingResponse:
    job = jobs.get_job(run_id)
    if not job:
        base = _workspace_or_404(run_id)
        job = {"id": run_id, "console": str(base / "console.log"), "status": "external"}

    async def gen():
        pos = offset
        idle = 0
        while True:
            chunk = jobs.read_console(job, pos, max_bytes=64_000)
            if chunk["text"]:
                pos = chunk["offset"]
                idle = 0
                yield f"data: {json.dumps({'offset': pos, 'text': chunk['text']})}\n\n"
            else:
                idle += 1
                current = jobs.get_job(run_id)
                status = current.get("status") if current else job.get("status")
                if idle % 10 == 0:
                    yield f"event: status\ndata: {json.dumps({'status': status})}\n\n"
                if status != "running" and idle > 6:
                    yield f"event: end\ndata: {json.dumps({'status': status})}\n\n"
                    return
            await asyncio.sleep(0.5)

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/runs/{run_id}/steps")
def run_steps(run_id: str, limit: int = Query(500, le=5000)) -> List[Dict[str, Any]]:
    return inspect_run.steps(_workspace_or_404(run_id), limit)


@app.get("/api/runs/{run_id}/activity")
def run_activity(run_id: str) -> Dict[str, Any]:
    """Timeline data for the Steps tab: every step with agent/session/parent, plus what is happening right now."""
    job = jobs.get_job(run_id)
    running = bool(job and job.get("status") == "running")
    return inspect_run.activity(_workspace_or_404(run_id), running)


@app.get("/api/runs/{run_id}/llm")
def run_llm(run_id: str, last: int = Query(60, le=1000)) -> Dict[str, Any]:
    return inspect_run.llm_calls(_workspace_or_404(run_id), last)


@app.get("/api/runs/{run_id}/messages")
def run_messages(run_id: str) -> List[Dict[str, Any]]:
    return inspect_run.messages(_workspace_or_404(run_id))


@app.get("/api/runs/{run_id}/files")
def run_files(run_id: str) -> List[Dict[str, Any]]:
    return inspect_run.file_tree(_workspace_or_404(run_id))


@app.get("/api/runs/{run_id}/file")
def run_file(run_id: str, path: str = Query(...), raw: bool = Query(False)):
    base = _workspace_or_404(run_id)
    try:
        target = inspect_run.safe_join(base, path)
    except PermissionError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not target.is_file():
        raise HTTPException(404, "file not found")
    if raw or target.suffix.lower() in inspect_run.IMAGE_EXT or target.suffix.lower() == ".pdf":
        return FileResponse(target)
    return inspect_run.read_text_file(target)


@app.delete("/api/runs/{run_id}")
def delete_run(run_id: str) -> Dict[str, Any]:
    job = jobs.get_job(run_id)
    if job and job.get("status") == "running":
        raise HTTPException(409, "stop the run first")
    base = _workspace_or_404(run_id)
    shutil.rmtree(base)
    if job:
        with jobs._LOCK:
            remaining = [j for j in jobs._load() if j["id"] != run_id]
            jobs._save(remaining)
    return {"deleted": str(base)}


# ----------------------------------------------------------------------------- profiles / roles


@app.get("/api/profiles")
def get_profiles() -> Dict[str, Any]:
    return profiles.list_profiles()


@app.get("/api/profiles/{name}")
def get_profile(name: str) -> Dict[str, Any]:
    try:
        return profiles.load_profile(name)
    except FileNotFoundError as exc:
        raise HTTPException(404, "unknown profile") from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.put("/api/profiles/{name}")
def put_profile(name: str, config: Dict[str, Any] = Body(..., embed=True)) -> Dict[str, Any]:
    try:
        return profiles.save_profile(name, config)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/profiles/{name}/validate")
def validate_profile(name: str, config: Dict[str, Any] = Body(..., embed=True)) -> Dict[str, Any]:
    return {"problems": profiles.validate(config), "resolved": profiles.resolve(config)}


@app.post("/api/profiles/{name}/activate")
def activate_profile(name: str) -> Dict[str, Any]:
    try:
        profiles.set_active_profile(name)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return profiles.list_profiles()


@app.delete("/api/profiles/{name}")
def remove_profile(name: str) -> Dict[str, Any]:
    try:
        profiles.delete_profile(name)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return profiles.list_profiles()


@app.get("/api/profiles/{name}/endpoints/{endpoint}/models")
def list_endpoint_models(name: str, endpoint: str) -> Dict[str, Any]:
    try:
        cfg = profiles.load_profile(name)["config"]
        return profiles.endpoint_models(cfg, endpoint)
    except FileNotFoundError as exc:
        raise HTTPException(404, "unknown profile") from exc
    except KeyError as exc:
        raise HTTPException(404, f"unknown endpoint {endpoint}") from exc


@app.post("/api/profiles/{name}/smoke", status_code=201)
def smoke_profile(name: str, skip_vlm: bool = Query(False), skip_experiment: bool = Query(False)) -> Dict[str, Any]:
    try:
        profiles.profile_path(name)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(404, "unknown profile") from exc
    cmd = [jobs.python_exe(), "scripts/smoke_models.py", "--profile", name]
    if skip_vlm:
        cmd.append("--skip-vlm")
    if skip_experiment:
        cmd.append("--skip-experiment")
    console_path = jobs.UI_LOGS / f"smoke_{name}_{time.strftime('%Y%m%d_%H%M%S')}.log"
    return _public(jobs.start_job("smoke", cmd, console_path, meta={"profile": name}))


@app.get("/api/jobs")
def list_jobs(kind: Optional[str] = None) -> List[Dict[str, Any]]:
    return [_public(j) for j in jobs.list_jobs(kind)]


@app.get("/api/jobs/{job_id}/console")
def job_console(job_id: str, offset: int = Query(0)) -> Dict[str, Any]:
    return jobs.read_console(_job_or_404(job_id), offset)


@app.post("/api/jobs/{job_id}/stop")
def job_stop(job_id: str) -> Dict[str, Any]:
    _job_or_404(job_id)
    return _public(jobs.stop_job(job_id))


# ----------------------------------------------------------------------------- health / system


def _gpus() -> Dict[str, Any]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"available": False, "gpus": [], "error": "nvidia-smi not found"}
    try:
        out = subprocess.run(
            [exe, "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=6, check=True,
        ).stdout
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "gpus": [], "error": str(exc)[:200]}
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue

        def num(v: str) -> Optional[float]:
            try:
                return float(v)
            except ValueError:
                return None

        gpus.append({"index": int(parts[0]), "name": parts[1], "memory_used_mb": num(parts[2]), "memory_total_mb": num(parts[3]),
                     "utilization": num(parts[4]), "temperature": num(parts[5]), "power_w": num(parts[6]) if len(parts) > 6 else None})
    return {"available": True, "gpus": gpus, "error": None}


def _docker() -> Dict[str, Any]:
    exe = shutil.which("docker")
    if not exe:
        return {"available": False, "detail": "docker CLI not found"}
    try:
        r = subprocess.run([exe, "version", "--format", "{{.Server.Version}}"], capture_output=True, text=True, timeout=5)
        if r.returncode == 0 and r.stdout.strip():
            return {"available": True, "detail": f"engine {r.stdout.strip()}"}
        return {"available": False, "detail": (r.stderr or r.stdout).strip()[:160] or "daemon not reachable"}
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "detail": str(exc)[:160]}


def python_warning() -> str | None:
    """Pre-release interpreters (e.g. 3.11.0rc1) lack later security APIs; torch._dynamo and transformers break on them."""
    info = sys.version_info
    if info.releaselevel != "final":
        return f"pre-release Python {sys.version.split()[0]}: rebuild the venv on a final 3.10-3.12 release (docs/DEPLOY_V100.md)"
    if not hasattr(sys, "get_int_max_str_digits"):
        return "Python lacks sys.get_int_max_str_digits (torch._dynamo cannot import): upgrade to a patched release"
    return None


@app.get("/api/health")
def health(profile: Optional[str] = None) -> Dict[str, Any]:
    name = profile or profiles.active_profile()
    eps: List[Dict[str, Any]] = []
    if name:
        try:
            cfg = profiles.load_profile(name)["config"]
            eps = [profiles.ping_endpoint(ep) for ep in profiles.endpoints_of(cfg)]
        except (FileNotFoundError, ValueError):
            pass
    vm = psutil.virtual_memory()
    disk = psutil.disk_usage(str(RESULTS if RESULTS.exists() else ROOT))
    running = [j for j in jobs.list_jobs() if j.get("status") == "running"]
    return {
        "time": time.time(),
        "profile": name,
        "endpoints": eps,
        "gpus": _gpus(),
        "docker": _docker(),
        "host": {
            "hostname": platform.node(),
            "platform": sys.platform,
            "python": sys.version.split()[0],
            "python_warning": python_warning(),
            "cpu_percent": psutil.cpu_percent(interval=0.1),
            "cpu_count": psutil.cpu_count(),
            "mem_used_gb": round((vm.total - vm.available) / 1e9, 1),
            "mem_total_gb": round(vm.total / 1e9, 1),
            "disk_free_gb": round(disk.free / 1e9, 1),
            "disk_total_gb": round(disk.total / 1e9, 1),
        },
        "running_jobs": [_public(j) for j in running],
        "latex": bool(shutil.which(os.environ.get("PDFLATEX_BIN", "pdflatex"))),
        "root": str(ROOT),
    }


# ----------------------------------------------------------------------------- static frontend

app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.exception_handler(Exception)
async def _unhandled(_, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})
