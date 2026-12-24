# Node runbook: starting the services on the V100 node

Everything runs in `screen` sessions under the `cdac_mumbai` account, so a reboot of the node removes all of
them. Start them in the order below. Each step says how to check that it worked.

| Service | screen name | Port | Purpose |
|---|---|---|---|
| Private Ollama | `ollama-research` | 11435 | serves qwen3:32b, qwen3-coder:30b, mistral-small:24b, qwen3-vl:4b, qwen3-embedding:0.6b on GPUs 4–7 |
| SearXNG | `searxng` | 8888 | web search backend for the `web_search` tool |
| Control panel | `panel` | 8765 | FastAPI UI (`python -m ui`), reached through an SSH tunnel |

Each service is started the same way: open a named screen with `screen -S <name>`, type the commands inside it,
and detach with **Ctrl+A then D** once the service is listening. The service keeps running; `screen -r <name>`
brings it back. (A detached one-liner, `screen -dmS <name> bash -lc "..."`, also works but is easy to mangle when
pasted; if the prompt turns into `>`, bash is waiting for a quote: press Ctrl+C.)

The other team's Ollama on port **11434** (GPUs 0–2) is not ours. Never stop, restart or reconfigure it.

## 0. Connect and check the GPUs

From the laptop (the `-L` opens the tunnel for the panel at the same time):

```bash
ssh -L 8765:127.0.0.1:8765 cdac_mumbai@10.252.6.73
```

On the node:

```bash
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
screen -ls
```

Cards 4–7 should be (nearly) empty. After a reboot other users' jobs may have landed on different cards; if 4–7
are busy, change `CUDA_VISIBLE_DEVICES` in step 1 to the free ones.

## 1. Private Ollama (port 11435)

```bash
screen -S ollama-research
```

Inside the screen:

```bash
OLLAMA_HOST=127.0.0.1:11435 OLLAMA_MODELS=/data/cdac_mumbai/Sumeet/ollama-models CUDA_VISIBLE_DEVICES=4,5,6,7 OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=4 OLLAMA_KEEP_ALIVE=24h ollama serve
```

Wait for "Listening on 127.0.0.1:11435", then Ctrl+A, D.

If `ollama` is not on PATH, use the full path of the release tarball binary (for example `~/ollama/bin/ollama`).

Check (wait 10–20 s first):

```bash
curl -s http://127.0.0.1:11435/api/tags | python3 -m json.tool | grep '"name"'
```

All five models should be listed. Optional: preload the manager model so the first run does not wait for it.

```bash
OLLAMA_HOST=127.0.0.1:11435 ollama run qwen3:32b "" 
```

## 2. SearXNG (port 8888)

SearXNG reads its settings from the file named by `SEARXNG_SETTINGS_PATH`. It refuses to start (`EnvironmentError:
... not exists!`) if that file is missing, so create it once under `/data` before the first start.

Create the settings file (one-time; skip if `/data/cdac_mumbai/Sumeet/searxng-settings.yml` already exists):

```bash
cat > /data/cdac_mumbai/Sumeet/searxng-settings.yml <<EOF
use_default_settings: true
server:
  secret_key: "$(openssl rand -hex 32)"
  bind_address: "127.0.0.1"
  port: 8888
  limiter: false
search:
  formats:
    - html
    - json
EOF
```

Then start the service:

```bash
screen -S searxng
```

Inside the screen:

```bash
cd /data/cdac_mumbai/Sumeet/searxng
source venv/bin/activate
SEARXNG_SETTINGS_PATH=/data/cdac_mumbai/Sumeet/searxng-settings.yml SEARXNG_DEBUG=1 python -m searx.webapp
```

Wait for the "Running on http://127.0.0.1:8888" line, then Ctrl+A, D.

`SEARXNG_DEBUG=1` is required: without it the built-in server exits immediately. `use_default_settings: true`
pulls everything else from the checkout's own `searx/settings.yml`, so the file above is the whole configuration.
The settings file must list `json` under `search:` -> `formats:` (next to `html`); otherwise every agent query gets
**HTTP 403** and the run has no web search.

Check:

```bash
curl -s "http://127.0.0.1:8888/search?q=test&format=json" | head -c 300
```

## 3. Control panel (port 8765)

```bash
cd /data/cdac_mumbai/Sumeet/Research_Agent && git pull
```

After a pull that changed `pyproject.toml`, reinstall the extras inside the venv (adds any new dependency, such as
`black`, `pypdf`, `pymupdf4llm`, `tiktoken` and `torchvision` for the experiment runner; the sixth run died on
`import pypdf`, the seventh on `import torchvision`. Install torchvision from the cu126 index next to torch, as in
`docs/DEPLOY_V100.md`, never from plain PyPI):

```bash
source venv/bin/activate && uv pip install -e ".[tracing,experiments,search,ui]"
```

The venv was made by `uv`, so it has no `pip` of its own: a plain `pip` is the system one and fails with "build backend
is missing the 'build_editable' hook". If `uv` is not found, run `source ~/.local/bin/env` first.

```bash
screen -S panel
```

Inside the screen:

```bash
cd /data/cdac_mumbai/Sumeet/Research_Agent
source venv/bin/activate
python -m ui
```

Wait for "Uvicorn running on http://127.0.0.1:8765", then Ctrl+A, D.

Check on the node:

```bash
curl -s http://127.0.0.1:8765/api/health | head -c 400
```

Then open <http://127.0.0.1:8765> in the laptop browser (the tunnel from step 0 must be open). The Health page
shows the Ollama endpoint, SearXNG and GPU memory.

## 4. Verify the whole stack (optional, 1–2 min)

```bash
cd /data/cdac_mumbai/Sumeet/Research_Agent && source venv/bin/activate
python scripts/smoke_cuda.py
python scripts/smoke_models.py
python scripts/smoke_search.py --no-pro
```

## 5. Resume the interrupted run

A run does not survive a reboot, but its workspace under `results/` does. In the panel, open **Runs**, click the
run that was in progress (it shows as `ended`), press **Resume**, and give a short instruction such as "finish the
project". A new launcher starts on the same workspace. Its agents start with an empty memory, so the task they get
begins with a WORKSPACE STATE block that code reads from the files (idea, experiment, bibliography, paper, review,
proofreading) and that names the next stage. What exists is not run again: a run that stopped after the paper was
compiled continues at the reviewer, one that stopped after the experiment continues at the bibliography and the
paper.

## 6. Everyday screen commands

```bash
screen -ls                      # list sessions
screen -r panel                 # attach (Ctrl+A then D to detach without stopping)
screen -S panel -X quit         # stop a session
```

To restart the panel after pulling code changes to `ui/` or `freephdlabor/interpreters/`:

```bash
screen -r panel        # then Ctrl+C to stop uvicorn, and start it again:
python -m ui           # Ctrl+A, D to detach
```

Prompt-only changes (files under `freephdlabor/prompts/`) need no restart: every run is a fresh launcher process.

## 7. Stop everything (ours only)

```bash
screen -S panel -X quit; screen -S searxng -X quit; screen -S ollama-research -X quit
```
