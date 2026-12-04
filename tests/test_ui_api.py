import json
import os
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from ui import inspect_run, jobs, profiles  # noqa: E402
from ui.server import app  # noqa: E402

client = TestClient(app)


def test_index_and_docs_served():
    assert client.get("/").status_code == 200
    assert "Control Panel" in client.get("/").text
    assert client.get("/api/docs").status_code == 200


def test_profiles_list_and_resolve():
    data = client.get("/api/profiles").json()
    assert "dev" in data["profiles"]
    prof = client.get("/api/profiles/dev").json()
    roles = {r["role"]: r for r in prof["resolved"]["roles"]}
    assert roles["manager"]["inherits"] is True
    assert roles["manager"]["litellm_model_id"].startswith("ollama_chat/")
    assert not prof["resolved"]["problems"]
    assert client.get("/api/profiles/nope").status_code == 404
    assert client.get("/api/profiles/../etc").status_code in (400, 404)


def test_validate_rejects_proprietary_model():
    cfg = client.get("/api/profiles/dev").json()["config"]
    cfg["roles"]["reviewer"] = {"model": "gpt-5.6"}
    r = client.post("/api/profiles/dev/validate", json={"config": cfg}).json()
    assert any("proprietary" in p.lower() or "open" in p.lower() for p in r["problems"])


def test_save_profile_roundtrip_and_delete(tmp_path, monkeypatch):
    monkeypatch.setattr(profiles, "PROFILES_DIR", tmp_path)
    monkeypatch.setattr(profiles, "ENTRY", tmp_path / ".llm_config.yaml")
    cfg = client.get("/api/profiles/dev").json()["config"] if False else {
        "open_only": True,
        "endpoints": {"ollama": {"provider": "ollama", "api_base": "http://127.0.0.1:11434"}},
        "roles": {"default": {"endpoint": "ollama", "model": "qwen3:4b-instruct"}, "reviewer": {"model": "gpt-oss:20b", "family": "gpt-oss"}},
        "vlm": {"endpoint": "ollama", "model": "qwen2.5vl:3b"},
    }
    r = client.put("/api/profiles/unit-test", json={"config": cfg})
    assert r.status_code == 200, r.text
    assert (tmp_path / "unit-test.yaml").is_file()
    assert client.get("/api/profiles").json()["profiles"] == ["unit-test"]
    assert client.post("/api/profiles/unit-test/activate").status_code == 200
    assert profiles.active_profile() == "unit-test"
    assert client.delete("/api/profiles/unit-test").status_code == 400  # active
    bad = dict(cfg, roles={"default": {"endpoint": "ollama", "model": "claude-opus-5"}})
    assert client.put("/api/profiles/unit-test", json={"config": bad}).status_code == 400


def test_run_file_access_is_sandboxed(tmp_path, monkeypatch):
    ws = tmp_path / "freephdlabor_x"
    ws.mkdir()
    (ws / "note.md").write_text("hello", encoding="utf-8")
    monkeypatch.setattr(jobs, "RESULTS", tmp_path)
    monkeypatch.setattr(jobs, "REGISTRY", tmp_path / ".ui_jobs.json")
    import ui.server as server

    monkeypatch.setattr(server, "RESULTS", tmp_path)
    files = client.get("/api/runs/freephdlabor_x/files").json()
    assert [f["path"] for f in files] == ["note.md"]
    assert client.get("/api/runs/freephdlabor_x/file", params={"path": "note.md"}).json()["text"] == "hello"
    assert client.get("/api/runs/freephdlabor_x/file", params={"path": "../../pyproject.toml"}).status_code == 400
    assert client.get("/api/runs/freephdlabor_x/file", params={"path": "missing.md"}).status_code == 404
    runs = client.get("/api/runs").json()
    assert any(r["id"] == "freephdlabor_x" and r["status"] == "external" for r in runs)


def test_inspect_steps_and_llm_calls(tmp_path):
    (tmp_path / "memory_backup").mkdir()
    step = {"timestamp": 1.0, "step_number": 1, "step_type": "ActionStep",
            "data": {"timing": {"start_time": 1.0, "end_time": 3.5}, "tool_calls": ["x"], "observations": "ok", "model_output": "code", "error": None}}
    (tmp_path / "memory_backup" / "full_conversation_backup.jsonl").write_text(json.dumps(step) + "\n", encoding="utf-8")
    (tmp_path / "writeup_agent" / "memory_backup").mkdir(parents=True)
    (tmp_path / "writeup_agent" / "memory_backup" / "full_conversation_backup.jsonl").write_text(json.dumps(dict(step, step_number=2)) + "\n", encoding="utf-8")
    call = {"call_id": "a", "timestamp": "2026-12-04T12:00:00", "agent_name": "manager_agent", "status": "success",
            "input": {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]},
            "output": {"content": "yo", "token_usage": {"prompt_tokens": 10, "completion_tokens": 5}, "duration_ms": 1200}}
    (tmp_path / "agent_llm_calls.jsonl").write_text(json.dumps(call) + "\n", encoding="utf-8")
    steps = inspect_run.steps(tmp_path)
    assert {s["agent"] for s in steps} == {"manager_agent", "writeup_agent"}
    assert steps[0]["duration"] == 2.5
    llm = inspect_run.llm_calls(tmp_path)
    assert llm["total"] == {"calls": 1, "prompt_tokens": 10, "completion_tokens": 5, "duration_ms": 1200, "errors": 0}
    assert llm["recent"][0]["last_input"] == "hi"


def test_job_lifecycle_with_real_subprocess(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "RESULTS", tmp_path)
    monkeypatch.setattr(jobs, "REGISTRY", tmp_path / ".ui_jobs.json")
    job = jobs.start_job("smoke", [sys.executable, "-c", "print('hello'); import time; time.sleep(0.3); print('done')"], tmp_path / "j.log", meta={"profile": "x"})
    for _ in range(60):
        if jobs.get_job(job["id"])["status"] != "running":
            break
        time.sleep(0.1)
    final = jobs.get_job(job["id"])
    assert final["status"] == "finished" and final["exit_code"] == 0
    assert "done" in jobs.read_console(final)["text"]
    long = jobs.start_job("smoke", [sys.executable, "-c", "import time; time.sleep(30)"], tmp_path / "k.log")
    stopped = jobs.stop_job(long["id"])
    assert stopped["status"] in ("stopped", "running")
    time.sleep(0.5)
    assert jobs.get_job(long["id"])["status"] == "stopped"


def test_interrupt_payload_protocol():
    import socket
    import threading

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    received = []

    def accept():
        conn, _ = srv.accept()
        buf = b""
        while True:
            data = conn.recv(1024)
            if not data:
                break
            buf += data
        received.append(buf.decode())
        conn.close()

    t = threading.Thread(target=accept)
    t.start()
    jobs.send_interrupt(port, "focus on idea 2", "n")
    t.join(timeout=5)
    srv.close()
    assert received[0].split("\n") == ["interrupt", "focus on idea 2", "", "", "n", ""]
    with pytest.raises(ValueError):
        jobs.send_interrupt(port, "", "m")


def test_health_endpoint_shape():
    h = client.get("/api/health").json()
    assert {"endpoints", "gpus", "docker", "host", "running_jobs"} <= set(h)
    assert "cpu_percent" in h["host"]
