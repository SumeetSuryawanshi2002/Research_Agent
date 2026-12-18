"""
A local stand-in for the model server (OpenAI-compatible /v1/chat/completions) that answers every request of the
experiment runner with a fixed, valid reply. It lets a test start the real runner process and follow one experiment
from the first draft to the result RunExperimentTool returns, in under a minute and without a GPU or a model.

Not a model: replies are chosen by the tool the request forces, or by keywords in the prompt.
"""

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

EXPERIMENT = '''import os
import numpy as np

working_dir = os.path.join(os.getcwd(), "working")
os.makedirs(working_dir, exist_ok=True)
rng = np.random.default_rng(0)
x = rng.normal(size=(400, 5))
y = (x @ rng.normal(size=5) > 0).astype(float)
experiment_data = {"synthetic": {"metrics": {"val": []}}}
weights = np.zeros(5)
for epoch in range(20):
    p = 1 / (1 + np.exp(-(x[:300] @ weights)))
    weights -= 0.5 * x[:300].T @ (p - y[:300]) / 300
    acc = float((((x[300:] @ weights) > 0) == y[300:]).mean())
    experiment_data["synthetic"]["metrics"]["val"].append(acc)
np.save(os.path.join(working_dir, "experiment_data.npy"), experiment_data)
print("RESULTS TABLE")
print(f"validation accuracy: {acc:.4f}")
'''

PARSE_METRICS = '''import os
import numpy as np

data = np.load(os.path.join(os.getcwd(), "working", "experiment_data.npy"), allow_pickle=True).item()
print("synthetic")
print(f"validation accuracy: {data['synthetic']['metrics']['val'][-1]:.4f}")
'''

PLOT = '''import matplotlib.pyplot as plt
import numpy as np
import os

working_dir = os.path.join(os.getcwd(), "working")
try:
    data = np.load(os.path.join(working_dir, "experiment_data.npy"), allow_pickle=True).item()
    plt.figure()
    plt.plot(data["synthetic"]["metrics"]["val"])
    plt.title("synthetic: validation accuracy")
    plt.savefig(os.path.join(working_dir, "synthetic_validation_accuracy.png"))
    plt.close()
except Exception as e:
    print(f"Error creating plot: {e}")
    plt.close()
'''

AGGREGATE = '''import matplotlib.pyplot as plt
import os

working_dir = os.path.join(os.getcwd(), "working")
os.makedirs(working_dir, exist_ok=True)
plt.figure()
plt.plot([0.9, 0.9])
plt.title("synthetic: mean validation accuracy over seeds")
plt.savefig(os.path.join(working_dir, "synthetic_seed_mean.png"))
plt.close()
'''

FIGURES = '''import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os

data = np.load(NPY_PATH, allow_pickle=True).item()
os.makedirs("figures", exist_ok=True)
plt.figure()
plt.plot(data["synthetic"]["metrics"]["val"])
plt.title("Validation accuracy")
plt.savefig(os.path.join("figures", "final_accuracy.png"))
plt.close()
'''

REPORT = {
    "Experiment_description": "Logistic regression on synthetic data.",
    "Significance": "Shows the pipeline end to end.",
    "Description": "One working attempt.",
    "List_of_included_plots": [],
    "Key_numerical_results": [],
}

BOOLEANS = {"is_bug": False, "valid_plots_received": True, "valid_metrics_received": True, "lower_is_better": False}


def fill(schema, name=""):
    """A value that satisfies a JSON schema, with the booleans a working experiment needs."""
    kind = schema.get("type")
    if "enum" in schema:
        return schema["enum"][0]
    if kind == "object":
        return {k: fill(v, k) for k, v in (schema.get("properties") or {}).items()}
    if kind == "array":
        return [fill(schema.get("items") or {"type": "string"}, name)]
    if kind == "boolean":
        return BOOLEANS.get(name, True)
    if kind in ("number", "integer"):
        return 0.9
    return {"dataset_name": "synthetic", "metric_name": "validation accuracy"}.get(name, f"scripted {name}")


def text_of(messages):
    parts = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            parts += [p.get("text", "") for p in content if isinstance(p, dict)]
        elif content:
            parts.append(str(content))
    return "\n".join(parts)


def route(prompt):
    """(kind, reply) for a request that forces no tool."""
    def fenced(code):
        return f"A short plan.\n\n```python\n{code}```"

    if "load and analyze the metrics" in prompt:
        return "parse_metrics_code", fenced(PARSE_METRICS)
    if "aggregate the results" in prompt:
        return "aggregate_code", fenced(AGGREGATE)
    if "Plotting code guideline" in prompt or "expert in data visualization" in prompt:
        return "plot_code", fenced(PLOT)
    if "I am done" in prompt:
        return "figures_reflection", "I am done"
    if "publishable figures" in prompt:
        found = re.search(r'"((?:[^"\\]|\\.)*\.npy)"', prompt)  # a result file named in the summaries
        path = json.loads('"' + found.group(1) + '"') if found else "missing.npy"
        return "figures_code", fenced(FIGURES.replace("NPY_PATH", repr(path)))
    if "overall_plan" in prompt:
        return "plan_history", "THOUGHT:\nmerge\n\nJSON:\n```json\n" + json.dumps({"overall_plan": "merged plan"}) + "\n```"
    if "```json" in prompt:
        return "report", "THOUGHT:\nsummary\n\nJSON:\n```json\n" + json.dumps(REPORT) + "\n```"
    if "propose meaningful evaluation metrics" in prompt:
        return "metric_definition", "- name: validation accuracy\n- maximize: true\n- description: share of correct labels"
    if "code block" in prompt:
        return "experiment_code", fenced(EXPERIMENT)
    return "text", (
        "Scripted summary: one working attempt on the synthetic dataset.\n"
        "REASONING: the plots show the synthetic dataset.\nSUCCESSFULLY_TESTED_DATASETS: synthetic"
    )


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        tools = body.get("tools") or []
        message = {"role": "assistant", "content": None}
        if body.get("model") in self.server.failing_models:
            with self.server.lock:
                self.server.requests.append({"kind": "refused", "model": body.get("model"), "body": body})
            payload = json.dumps({"error": {"message": "scripted failure", "type": "invalid_request_error"}}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if tools:
            function = tools[0]["function"]
            kind = "tool:" + function["name"]
            arguments = fill(function.get("parameters") or {"type": "object"})
            message["tool_calls"] = [{"id": "call_1", "type": "function",
                                      "function": {"name": function["name"], "arguments": json.dumps(arguments)}}]
        else:
            kind, message["content"] = route(text_of(body.get("messages") or []))
        with self.server.lock:
            self.server.requests.append({"kind": kind, "model": body.get("model"), "body": body})
        payload = json.dumps({
            "id": "scripted", "object": "chat.completion", "created": 0, "model": body.get("model", "scripted"),
            "choices": [{"index": 0, "finish_reason": "tool_calls" if tools else "stop", "message": message}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class ScriptedModelServer:
    """`with ScriptedModelServer() as server:` then point RUN_EXPERIMENT_API_BASE at `server.url`."""

    def __init__(self, failing_models=()):
        """`failing_models`: model names whose every request is refused with HTTP 400."""
        self.failing_models = set(failing_models)

    def __enter__(self):
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.requests, self._server.lock = [], threading.Lock()
        self._server.failing_models = self.failing_models
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()

    @property
    def requests(self):
        with self._server.lock:
            return list(self._server.requests)

    def kinds(self):
        return [r["kind"] for r in self.requests]
