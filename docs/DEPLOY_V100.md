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
| Memory | 16 GB or 32 GB per card | see model table below |

Check your card: `nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv`.

### Model fit (per card, leaving ~20% for KV cache at 32k context)

| Card | Role models (GPTQ-Int4 / Ollama Q4_K_M) | Vision model |
|---|---|---|
| V100 **32 GB** | Qwen3-32B (≈18–20 GB) · Qwen3-30B-A3B (≈17 GB) · Qwen3-Coder-30B-A3B | Qwen2.5-VL-7B fp16 (≈16 GB) on a second card, or Qwen2.5-VL-3B (≈8 GB) |
| V100 **16 GB** | Qwen3-14B (≈9 GB) · Qwen3-8B fp16 (≈16 GB, tight) | Qwen2.5-VL-3B |
| 2+ cards | main model on GPU 0, vision + reviewer (other family, e.g. `gpt-oss:20b`) on GPU 1 | |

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

# TeX Live for the writeup agent, Python 3.11/3.12, git
sudo apt-get install -y texlive-latex-extra texlive-bibtex-extra texlive-fonts-recommended python3.12-venv git
```

## 2. Serve the models

### Option A — Ollama (simplest, recommended first)

```bash
docker compose -f docker/compose.v100.yaml --profile ollama up -d
docker exec -it $(docker ps -qf name=ollama) ollama pull qwen3:32b        # or qwen3:14b on 16 GB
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
export VLLM_MAIN_MODEL=Qwen/Qwen3-32B-GPTQ-Int4      # V100-16GB: Qwen/Qwen3-14B-GPTQ-Int4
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

## 3. Install and run the agents

```bash
git clone <your fork> Research_Agent && cd Research_Agent
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[tracing,experiments]"
cp .env.example .env            # set OLLAMA_HOST_URL / VLLM_MAIN_URL if the servers are on another host

# choose the profile once
sed -i 's/^profile: .*/profile: v100-ollama/' .llm_config.yaml      # or v100-vllm

# smoke test every role against the servers (no agents yet)
python scripts/smoke_models.py

# first real run; keep console output visible
python launch_multiagent.py --no-log-redirect --task "<your research task>"
```

Resume a run: `python launch_multiagent.py --resume results/freephdlabor_<timestamp> --task "..."`.
Interrupt a run: `nc 127.0.0.1 5001` then type `interrupt`, your instruction, two blank lines, and `m`.

## 4. Verifying the open-source-only guarantee

* Leave `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` **unset**. The launcher refuses any proprietary model
  name while `open_only: true` (default) and prints the full role → model → endpoint map at start.
* Audit egress: `sudo tcpdump -ni any 'port 443' -c 50` during a run should show only
  arXiv / Semantic Scholar / OpenAlex / Hugging Face hosts.

## 5. Running agent code in Docker

Set `executor: docker` in the profile (the V100 profiles already do). Worker agents then execute
their generated Python inside the `freephdlabor-kernel` image (`docker/Dockerfile.agent-kernel`,
built on first use) with the workspace bind-mounted. The manager stays on the local executor because
smolagents does not support remote executors for agents that manage other agents. Tune
`FREEPHDLABOR_KERNEL_MEM`, `FREEPHDLABOR_KERNEL_CPUS`, `FREEPHDLABOR_KERNEL_NO_NETWORK=1` in `.env`.

## 6. Known gaps (tracked in IMPLEMENTATION_PLAN.md)

* The AI-Scientist-v2 experiment subprocess still runs on the host Python (`RunExperimentTool`);
  wrapping it in a GPU container is Phase 1 item 5 / Phase 2 safety gate work.
* Web search uses a self-hosted SearXNG when `SEARXNG_INSTANCE_URL` is set (the `obs` compose profile starts one on :8080); without it, or a Serper key, the `web_search` tool reports itself unavailable and agents fall back to arXiv/Semantic Scholar tools. Pro-mode reranking expects an Infinity embedding server (`INFINITY_EMBEDDING_URL`, default http://localhost:7997).
* Quantised Qwen3 repo ids above were not downloaded here; confirm them on the server.
