# Deploying on the Tesla V100 server

This fork runs entirely on open-weight models served locally. Development happens on a CPU laptop
with the `dev` profile (Ollama + `qwen3:4b`); production runs on the V100 server with one of the
`v100-*` profiles. Nothing else changes between the two: the profile file is the only switch.

## 0. What the V100 can and cannot do

| Property | Tesla V100 (sm 7.0) | Consequence |
|---|---|---|
| bf16 | no | always `--dtype half` (fp16) in vLLM |
| FlashAttention-2 | no (needs sm80) | vLLM falls back to xformers; fine |
| AWQ / Marlin kernels | no (need sm75 / sm80) | use **GPTQ-Int4** or plain fp16 checkpoints |
| FP8 | no | — |
| CUDA 13 / PyTorch ≥ 2.15 | **no**: CUDA 13 dropped Volta, and PyTorch 2.15 ships CUDA 13 wheels only | install **torch 2.14 from the cu126 index** (section 3); a plain `pip install torch` gives a `+cu132` build with no sm_70 kernels and every `.cuda()` fails |
| Memory | **32 GB per card** on the target server | see model table below |

**Target server (confirmed 2026-12-04 from `nvidia-smi`):** 8× Tesla V100-SXM2-32GB. Cards 2 and 3 are
occupied by other users' jobs (9 GB and 18 GB in use); cards 4–7 are free. Everything below assumes we use
**GPUs 4–7 only**. Re-check with `nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv` before starting.

Recommended placement (128 GB free across 4 cards):

| Cards | Service | Models |
|---|---|---|
| 4, 5 | vLLM main (tensor-parallel 2) | Qwen3-32B-GPTQ-Int4 (or fp16 Qwen3-32B with TP=4 on 4–7, dropping the vision card) |
| 6 | vLLM vision | Qwen2.5-VL-7B-Instruct fp16 |
| 7 | Ollama | `gpt-oss:20b` reviewer (second model family) + small helpers |
| 4–7 | Ollama-only path (no vLLM) | all models of `v100-ollama.yaml` resident at once (≈67 GB) |

### Model fit (per card, leaving ~20% for KV cache at 32k context)

| Card | Role models (GPTQ-Int4 / Ollama Q4_K_M) | Vision model |
|---|---|---|
| V100 **32 GB** | Qwen3-32B (≈18–20 GB) · Qwen3-30B-A3B (≈17 GB) · Qwen3-Coder-30B-A3B | Qwen2.5-VL-7B fp16 (≈16 GB) on its own card |
| 2 cards (TP=2) | Qwen3-32B-GPTQ-Int4 with 2× the KV cache / throughput | |
| 4 cards (TP=4) | Qwen3-32B **fp16** (≈66 GB weights), no quantisation loss | |

Model names change often; verify the exact Hugging Face repo id (`Qwen/Qwen3-32B-GPTQ-Int4` etc.)
before pulling, and prefer an official Qwen quantisation.

## 1. Server prerequisites (Ubuntu 22.04/24.04)

```bash
# NVIDIA driver >= 535, Docker, NVIDIA Container Toolkit
sudo apt-get install -y docker.io docker-compose-plugin
distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi   # sanity check

# TeX Live for the writeup agent, git
sudo apt-get install -y texlive-latex-extra texlive-bibtex-extra texlive-fonts-recommended git
```

### Python without root (the server's apt has no `python3.12-venv`)

The project needs a **final release** of Python 3.10–3.12. A pre-release build (the compute node had
`3.11.0rc1`) lacks `sys.get_int_max_str_digits`, so `import torch._dynamo` fails and every transformers
import dies with a misleading "Duplicate dispatch rule" error. Three options, pick the first that works:

```bash
# (a) an existing venv is active ("(venv)" in the prompt): check that it is a final release
python -c "import sys; print(sys.version); assert sys.version_info.releaselevel == 'final' and hasattr(sys, 'get_int_max_str_digits')"

# (b) uv (open-source, MIT/Apache) downloads a private Python 3.12, no sudo needed
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env
cd ~/Research_Agent && uv venv --python 3.12 venv && source venv/bin/activate
uv pip install "torch==2.14.*" torchvision --index-url https://download.pytorch.org/whl/cu126   # V100: before anything else
uv pip install -e ".[tracing,experiments,search,ui]" && crawl4ai-setup

# (c) system Python (Ubuntu 22.04 ships 3.10): the venv package must match the system version
sudo apt-get install -y python3-venv          # not python3.12-venv
python3 -m venv .venv && source .venv/bin/activate
```

## 2. Serve the models

### Option A — Ollama (simplest, recommended first)

Native (non-Docker) Ollama on the server needs the same environment as the compose service, or models get
placed on the busy cards and the `/v1` path loads duplicate runners:
`CUDA_VISIBLE_DEVICES=4,5,6,7 OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=4 OLLAMA_KEEP_ALIVE=24h`.
If a shared Ollama already runs on the box for another project, do not reconfigure it: start a private instance in a
`screen` session with `OLLAMA_HOST=127.0.0.1:11435 OLLAMA_MODELS=<your own store>` plus the variables above, and set
`OLLAMA_HOST_URL=http://127.0.0.1:11435` in `.env`. Budget: each resident model costs weights + KV cache
(≈8 GB for a 32B model at 32k fp16 per parallel slot), so keep `OLLAMA_NUM_PARALLEL=1` and the model set small.
An old Ollama refuses newer models (HTTP 412 on pull); the release tarball runs from `~/ollama` without root.

```bash
docker compose -f docker/compose.v100.yaml --profile ollama up -d
docker exec -it $(docker ps -qf name=ollama) ollama pull qwen3:32b
docker exec -it $(docker ps -qf name=ollama) ollama pull qwen3:30b-a3b
docker exec -it $(docker ps -qf name=ollama) ollama pull qwen3-coder:30b
docker exec -it $(docker ps -qf name=ollama) ollama pull gpt-oss:20b       # second family for reviewers
docker exec -it $(docker ps -qf name=ollama) ollama pull qwen2.5vl:7b
curl -s http://localhost:11434/v1/models | head
```

Use profile `v100-ollama` (`configs/llm/v100-ollama.yaml`). Ollama serves on the OpenAI-compatible
`/v1` path that the experiment subprocess uses, and on its native API that the agents use via LiteLLM.

### Option B — vLLM (faster, guided JSON decoding, better for the PI/reviewer verdict schemas)

```bash
export VLLM_MAIN_MODEL=Qwen/Qwen3-32B-GPTQ-Int4      # GPU placement: VLLM_MAIN_GPUS / VISION_GPU / OLLAMA_GPUS in .env
export VLLM_VISION_MODEL=Qwen/Qwen2.5-VL-7B-Instruct # needs a second card or VISION_GPU=0 with a 3B model
docker compose -f docker/compose.v100.yaml --profile vllm up -d
curl -s http://localhost:8000/v1/models
```

Tool-call parser per model family: `hermes` (Qwen3 instruct), `qwen3_xml` (Qwen3-Coder),
`openai` (gpt-oss), `deepseek_v3` (DeepSeek). Edit `--tool-call-parser` in the compose file when you
change the main model. If vLLM refuses to start on the V100, the usual causes are a bf16 default
(add `--dtype half`), an AWQ checkpoint (switch to GPTQ), or a context length larger than memory
allows (lower `VLLM_MAIN_CTX`).

Use profile `v100-vllm`. You can mix: vLLM for the main roles and Ollama for a second-family reviewer
(that is what the shipped profile does).

### Observability (optional)

```bash
docker compose -f docker/compose.v100.yaml --profile obs up -d   # Phoenix on :6006, SearXNG on :8080
export PHOENIX_COLLECTOR_ENDPOINT=http://localhost:6006/v1/traces
```

### Web search (optional, open-source stack)

The `web_search` tool needs three things; without them it simply reports itself unavailable and the
agents fall back to the arXiv / Semantic Scholar tools.

1. **A search backend: self-hosted SearXNG** (no API key). With Docker:
   `docker compose -f docker/compose.v100.yaml --profile obs up -d searxng` (port 8080). Without Docker,
   SearXNG installs from source into its own venv: clone `https://github.com/searxng/searxng`,
   `pip install -e .`, create `/data/cdac_mumbai/Sumeet/searxng-settings.yml` with `use_default_settings: true`, a `server.secret_key`,
   add `json` under `search.formats`, then run `SEARXNG_SETTINGS_PATH=/data/cdac_mumbai/Sumeet/searxng-settings.yml SEARXNG_DEBUG=1 python -m searx.webapp`
   (full file contents and commands in `docs/NODE_RUNBOOK.md`, section 2)
   (listens on 127.0.0.1:8888) inside a `screen`. Check: `curl "http://127.0.0.1:8888/search?q=test&format=json"`.
2. **The scraper**: `pip install -e ".[search]"` then `crawl4ai-setup` (downloads Playwright Chromium into
   `~/.cache/ms-playwright`; system libraries via `sudo playwright install-deps chromium` if `crawl4ai-doctor` complains).
3. **A reranker**: by default (`ODS_RERANKER=ollama`) the embeddings come from the Ollama endpoint, so just pull an
   embedding model: `OLLAMA_HOST=127.0.0.1:11435 ollama pull qwen3-embedding:0.6b` (or `bge-m3`, set `ODS_EMBED_MODEL`).

Then in `.env`: `SEARXNG_INSTANCE_URL=http://127.0.0.1:8888` (or :8080 for the Docker service), and verify with
`python scripts/smoke_search.py --no-pro` (search only) and `python scripts/smoke_search.py` (full pipeline).

## 3. Install and run the agents

```bash
git clone <your fork> Research_Agent && cd Research_Agent
source .venv/bin/activate        # created in section 1 (uv or python3 -m venv)
# V100 = Volta (sm_70): the last PyTorch with Volta kernels is 2.14 on the CUDA 12.6 index. Do this BEFORE
# the project install, otherwise pip resolves torch 2.15+cu132 from PyPI, which cannot run on these cards.
pip install "torch==2.14.*" torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[tracing,experiments]"
python scripts/smoke_cuda.py          # matmul on every visible GPU + transformers import in the agent interpreter
cp .env.example .env            # set OLLAMA_HOST_URL / VLLM_MAIN_URL if the servers are on another host

# choose the profile once
sed -i 's/^profile: .*/profile: v100-ollama/' .llm_config.yaml      # or v100-vllm

# smoke test every role against the servers (no agents yet)
python scripts/smoke_models.py

# first real run; keep console output visible
python launch_multiagent.py --no-log-redirect --task "<your research task>"
```

Or drive everything from the web control panel (see `docs/CONTROL_PANEL.md`):

```bash
pip install -e ".[ui]" && python -m ui          # then: ssh -L 8765:127.0.0.1:8765 user@server from your laptop
```

Resume a run: `python launch_multiagent.py --resume results/freephdlabor_<timestamp> --task "..."`.
Interrupt a run: `nc 127.0.0.1 5001` then type `interrupt`, your instruction, two blank lines, and `m`.

## 4. Verifying the open-source-only guarantee

* Leave `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` **unset**. The launcher refuses any proprietary model
  name while `open_only: true` (default) and prints the full role → model → endpoint map at start.
* Audit egress: `sudo tcpdump -ni any 'port 443' -c 50` during a run should show only
  arXiv / Semantic Scholar / OpenAlex / Hugging Face hosts.

## 5. Running agent code in Docker

The profiles ship with `executor: local`: every agent runs its Python through
`WorkspacePythonExecutor` on the host, inside the run's workspace folder.

`executor: docker` exists but is **experimental and currently falls back to local**. smolagents'
remote executor ships the source of every tool into the kernel container and runs the tools there,
which requires tools without required constructor arguments and without host dependencies.
freephdlabor's tools take `working_dir`, call LaTeX, read the workspace and spawn the experiment
subprocess, so the launcher logs `docker executor requested but N tool(s) are not remote-safe` and
uses the local executor. The sandboxing that matters, isolating the ML code the experiment runner
generates, is planned at the `RunExperimentTool` subprocess (see IMPLEMENTATION_PLAN.md). The kernel
image (`docker/Dockerfile.agent-kernel`) and its limits (`FREEPHDLABOR_KERNEL_MEM`,
`FREEPHDLABOR_KERNEL_CPUS`, `FREEPHDLABOR_KERNEL_NO_NETWORK=1`, `FREEPHDLABOR_KERNEL_PORT_BASE`) stay
in place for that work.

## 6. Known gaps (tracked in IMPLEMENTATION_PLAN.md)

* The AI-Scientist-v2 experiment subprocess still runs on the host Python (`RunExperimentTool`);
  wrapping it in a GPU container is Phase 1 item 5 / Phase 2 safety gate work.
* Web search uses a self-hosted SearXNG when `SEARXNG_INSTANCE_URL` is set (the `obs` compose profile starts one on :8080); without it, or a Serper key, the `web_search` tool reports itself unavailable and agents fall back to arXiv/Semantic Scholar tools. Pro-mode reranking expects an Infinity embedding server (`INFINITY_EMBEDDING_URL`, default http://localhost:7997).
* Quantised Qwen3 repo ids above were not downloaded here; confirm them on the server.
