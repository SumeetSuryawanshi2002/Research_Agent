# Architecture, models and technology stack

This document is the map of the system: how a research task flows through the agents, which
open-weight model serves each role, which frameworks each layer is built on, and where every
piece lives in the repository. Diagrams are Mermaid and render on GitHub.

Design rule behind every choice: **open source only**. Every model is open-weight and served on
our own GPUs; every package is open source; no proprietary LLM API is called anywhere, and the
model factory refuses a profile that names one (`open_only: true`).

---

## 1. System overview (layers)

```mermaid
flowchart TB
    subgraph OPS["Operator layer"]
        CLI["CLI<br/>launch_multiagent.py"]
        UI["Control panel<br/>FastAPI + vanilla JS<br/>python -m ui :8765"]
    end

    subgraph ORCH["Orchestration layer (smolagents CodeAgent)"]
        MGR["ManagerAgent<br/>plans, delegates, owns the task"]
        IDE["IdeationAgent"]
        EXP["ExperimentationAgent"]
        RES["ResourcePreparationAgent"]
        WRI["WriteupAgent"]
        REV["ReviewerAgent"]
        PRO["ProofreadingAgent"]
    end

    subgraph TOOLS["Tool layer"]
        T_IDEA["Idea tools<br/>generate / refine / novelty check"]
        T_LIT["Literature tools<br/>arXiv, Semantic Scholar, web_search"]
        T_EXP["RunExperimentTool<br/>AI-Scientist-v2 tree search (subprocess)"]
        T_TEX["Writeup tools<br/>LaTeX generate / verify / compile, plots, citations"]
        T_VLM["VLMDocumentAnalysisTool<br/>reads PDFs and figures"]
    end

    subgraph EXEC["Code execution"]
        LOCAL["WorkspacePythonExecutor<br/>all agents, host process, cwd = workspace"]
        DOCKER["DockerExecutor sandbox (experimental)<br/>freephdlabor-kernel image, falls back to local:<br/>smolagents runs tools inside the kernel"]
    end

    subgraph MODEL["Model layer"]
        MF["model_factory.py<br/>profile YAML -> per-role LiteLLMModel"]
        LL["LiteLLM<br/>ollama_chat/ and OpenAI-compatible routing"]
    end

    subgraph SERVE["Model serving (self-hosted)"]
        OLL["Ollama 0.22 (private instance :11435)<br/>qwen3:32b, qwen3-coder:30b,<br/>mistral-small:24b, qwen3-vl:4b, qwen3-embedding:0.6b"]
        VLLM["vLLM (optional profile)<br/>GPTQ, tensor parallel"]
        GPU["4x Tesla V100-SXM2-32GB (cards 4-7)"]
    end

    subgraph SEARCH["Web search stack"]
        SX["SearXNG :8888"]
        CR["crawl4ai + Playwright Chromium"]
        RR["Ollama embeddings reranker"]
    end

    subgraph OUT["Workspace (results/freephdlabor_TIMESTAMP)"]
        WS["idea JSON, experiment runs, figures,<br/>paper .tex/.pdf, review, memory .jsonl, LLM call log"]
    end

    CLI --> MGR
    UI -- "start / stop / resume / interrupt" --> CLI
    UI -. "reads live" .-> WS
    MGR --> IDE & EXP & RES & WRI & REV & PRO
    IDE --> T_IDEA & T_LIT & T_VLM
    EXP --> T_EXP
    RES --> T_LIT & T_VLM
    WRI --> T_TEX & T_VLM
    REV --> T_VLM
    PRO --> T_TEX & T_VLM
    MGR & IDE & EXP & RES & WRI & REV & PRO --> LOCAL
    LOCAL -. "executor: docker" .-> DOCKER
    T_LIT --> SX --> CR --> RR
    ORCH --> MF --> LL --> OLL & VLLM
    T_EXP -- "OpenAI-compatible /v1" --> OLL
    T_VLM -- "/v1 vision" --> OLL
    RR -- "/api/embed" --> OLL
    OLL & VLLM --> GPU
    ORCH --> WS
    T_EXP --> WS
    T_TEX --> WS
```

**Reading the diagram.** An operator starts a run from the CLI or the control panel. The manager
is a smolagents `CodeAgent`: it reasons in Python, and delegating to a worker is a function call
in that Python. Workers do the same with their domain tools. Every agent's Python runs through the
workspace executor on the host, with the run's folder as working directory. The Docker executor is
experimental: smolagents would run the tools inside the container as well, which our host-side tools
cannot do, so the launcher falls back to local; the planned sandbox is around the experiment subprocess. All language-model calls go through one model factory that maps the agent's role to
an open-weight model on our own Ollama (or vLLM) server, which in turn sits on four V100s. The
workspace folder is the shared state: agents hand each other files, not chat messages, and the
control panel reads the same folder to show progress.

---

## 2. Research pipeline (what happens during a run)

```mermaid
flowchart LR
    TASK(["Research task<br/>(CLI --task or panel form)"]) --> PLAN

    subgraph MANAGER["ManagerAgent loop"]
        PLAN["Plan + write task file<br/>inter_agent_messages/"]
        DECIDE{"Next stage?"}
        PLAN --> DECIDE
    end

    DECIDE -- "1" --> I
    DECIDE -- "2" --> R
    DECIDE -- "3" --> E
    DECIDE -- "4" --> W
    DECIDE -- "5" --> V
    DECIDE -- "6" --> P

    subgraph I["IdeationAgent"]
        I1["Search literature<br/>arXiv / Semantic Scholar / web_search"] --> I2["GenerateIdeaTool"] --> I3["CheckIdeaNoveltyTool"] --> I4["RefineIdeaTool"] --> I5[/"idea.json"/]
    end

    subgraph R["ResourcePreparationAgent"]
        R1["Find datasets, baselines, code"] --> R2["CitationSearchTool"] --> R3[/"resources + bibliography notes"/]
    end

    subgraph E["ExperimentationAgent"]
        E0["IdeaStandardizationTool<br/>idea -> AI-Scientist schema"] --> E1["RunExperimentTool"]
        E1 --> S1["Stage 1<br/>initial implementation"] --> S2["Stage 2<br/>baseline tuning"] --> S3["Stage 3<br/>creative research"] --> S4["Stage 4<br/>ablations"]
        S4 --> E2[/"experiment_results/<br/>metrics, plots, logs"/]
    end

    subgraph W["WriteupAgent"]
        W1["Organise results, plot tools"] --> W2["LaTeXGeneratorTool"] --> W3["LaTeXSyntaxChecker +<br/>ContentVerification"] --> W4["LaTeXCompilerTool<br/>pdflatex + bibtex"] --> W5[/"paper.pdf"/]
    end

    subgraph V["ReviewerAgent (second model family)"]
        V1["Paper text read from the PDF by code,<br/>experiment output, the task as given"] --> V2[/"reviewer_agent/review_report.md:<br/>review form with scores"/]
    end

    subgraph P["ProofreadingAgent"]
        P1["Corrections with replace_text"] --> P2["Compiled by code,<br/>put back if it breaks"] --> P3[/"final paper.pdf,<br/>proofreading_report.md"/]
    end

    I5 --> DECIDE
    R3 --> DECIDE
    E2 --> DECIDE
    W5 --> DECIDE
    V2 -- "score is reported" --> DECIDE
    P3 --> DONE(["final_answer"])

    HUMAN["Human instruction<br/>(panel Control tab -> TCP interrupt port)"] -. "read at next step boundary" .-> DECIDE
```

**Stage by stage.**

1. **Manager** reads the task, writes a plan into the workspace and calls a worker. A call blocks
   until the worker returns a text report; the manager decides the next stage from that report and
   from the files that appeared. Up to the experiment the order is the manager's decision. After it,
   code checks the order at the two places a run can end: a final answer is refused while a stage whose
   input is on disk has not run (bibliography and paper for an experiment with results, review and
   proofreading for a compiled paper), and when the manager's run ends without an accepted answer the
   launcher runs those stages itself.
2. **Ideation** searches the literature first (arXiv API, Semantic Scholar, and the open web through
   SearXNG), then generates candidate ideas, checks each against the literature for novelty, refines
   the survivor and writes a structured idea JSON.
3. **Resource preparation** gathers datasets, baseline code and citations the experiment and the paper
   will need, so the experimentation agent does not start from a blank page.
4. **Experimentation** converts the idea into the AI-Scientist-v2 schema and launches the tree-search
   runner as a subprocess. The runner writes code, executes it, reads the metrics, and expands the best
   nodes through four stages: get something working, tune the baseline, try the novel idea, then run
   ablations. Code and feedback models are chosen per profile (`qwen3-coder:30b` writes code,
   `qwen3:32b` judges results, `qwen3-vl:4b` reads the plots).
5. **Writeup** organises the results, drafts the paper in LaTeX against the ICML template shipped in
   `toolkits/writeup/`, verifies that every number and figure in the text exists in the results, and
   compiles with pdflatex and bibtex.
6. **Review** is done by a different model family (Mistral) on purpose, so the paper is not graded by
   the model that wrote it. Code reads the text of the compiled PDF and gives it to the reviewer with
   what the experiment printed, the user's request and the defects code found in the paper. The answer
   is a review form with scores (overall 1 to 10), which code saves to `reviewer_agent/review_report.md`.
   The score is a result to report: it does not send the paper back.
7. **Proofreading** corrects the language with exact-text replacements. Code keeps the paper as it was,
   compiles after the last edit, and puts the kept version back if the corrected one does not compile or
   lost text. The manager returns `final_answer`.

A human can inject an instruction at any point from the panel's Control tab. It travels over the
launcher's TCP interrupt port and is appended to the manager's memory at its next step boundary, so
it takes effect within one step.

---

## 3. Model layer: roles, profiles, serving

```mermaid
flowchart LR
    subgraph CFG["configs/llm/"]
        DEV["dev.yaml<br/>laptop, CPU"]
        V1["v100-ollama.yaml<br/>server, default"]
        V2["v100-vllm.yaml<br/>server, throughput"]
        PTR[".llm_config.yaml<br/>profile: v100-ollama"]
    end

    PTR --> V1
    V1 --> FACT

    subgraph FACT["freephdlabor/model_factory.py"]
        F1["load profile, expand ${ENV} vars"]
        F2["open_only policy:<br/>refuse gpt-4*, claude*, gemini*..."]
        F3["roles inherit 'default'"]
        F4["build RoleModels:<br/>one LiteLLMModel per role"]
        F1 --> F2 --> F3 --> F4
    end

    F4 --> RM

    subgraph RM["Role -> model (v100-ollama profile)"]
        R0["default / manager / ideation /<br/>resource_preparation / writeup / literature<br/>-> qwen3:32b, 32k ctx"]
        R1["experimentation -> qwen3-coder:30b"]
        R2["reviewer / proofreading -> mistral-small:24b<br/>(family: mistral)"]
        R3["vlm -> qwen3-vl:4b"]
        R4["run_experiment_tool:<br/>code qwen3-coder:30b, feedback/report qwen3:32b,<br/>vision qwen3-vl:4b"]
    end

    RM --> LLM["LiteLLM<br/>ollama_chat/MODEL with num_ctx"]
    R4 -- "OPENAI_BASE_URL = http://127.0.0.1:11435/v1" --> V1API["Ollama OpenAI-compatible /v1<br/>(AI-Scientist subprocess, VLM)"]
    LLM --> OLLAMA

    subgraph OLLAMA["Private Ollama 0.22.1  (screen ollama-research)"]
        ENV["OLLAMA_HOST=127.0.0.1:11435<br/>OLLAMA_MODELS=/data/cdac_mumbai/Sumeet/ollama-models<br/>CUDA_VISIBLE_DEVICES=4,5,6,7<br/>OLLAMA_CONTEXT_LENGTH=32768<br/>OLLAMA_NUM_PARALLEL=1<br/>OLLAMA_MAX_LOADED_MODELS=4"]
        M1["qwen3:32b  ~39 GB resident"]
        M2["qwen3-coder:30b  ~25 GB"]
        M3["mistral-small:24b  ~16 GB"]
        M4["qwen3-vl:4b  ~5 GB"]
        M5["qwen3-embedding:0.6b  (reranker)"]
    end
    V1API --> OLLAMA

    OLLAMA --> GPUS["GPU 4 | GPU 5 | GPU 6 | GPU 7<br/>Tesla V100-SXM2-32GB, fp16 (no bf16)"]
```

**Why these models.** The V100 is a 2017 part: compute capability 7.0, fp16 but no bf16, no
FlashAttention-2. That rules out bf16-only checkpoints and some vision runners (qwen2.5-vl crashes
on it; qwen3-vl:4b works). Memory is the binding constraint: a resident model costs its weights plus
a KV cache per parallel slot, about 8 GB for a 32B model at 32k context, so the profile is trimmed to
four resident models (about 77 GB of the 128 GB on cards 4-7) and `OLLAMA_NUM_PARALLEL=1`.
`OLLAMA_CONTEXT_LENGTH` is pinned to the agents' `num_ctx` so the `/v1` path reuses the loaded
runner instead of spinning up a second copy.

| Role | Model | Why |
|---|---|---|
| manager, ideation, writeup, resource prep, literature | `qwen3:32b` | Strongest general reasoning that fits one card at 32k ctx. Thinking model, so `max_tokens` kept at 6k. |
| experimentation (agent + AI-Scientist code model) | `qwen3-coder:30b` | MoE coder (3B active): fast code generation, strong on Python/PyTorch. |
| reviewer, proofreading | `mistral-small:24b` | Different family from the author model, so the review is independent. Shares one resident copy. |
| vision (`vlm`, plot reading) | `qwen3-vl:4b` | Only small VLM whose runner is stable on sm70. |
| reranker embeddings | `qwen3-embedding:0.6b` | Replaces the Infinity server; one more Ollama model instead of another service. |

The `dev` profile swaps everything for `qwen3:4b-instruct` and `qwen2.5vl:3b` on CPU so the full
agent tree can be exercised on a laptop. The `v100-vllm` profile serves the main model with vLLM
(GPTQ, tensor parallel 2) for higher throughput when many runs share the node.

---

## 4. Web search and literature stack (fully self-hosted)

```mermaid
flowchart LR
    Q["Agent calls web_search(query)"] --> ODS["OpenDeepSearchTool<br/>(lazy: builds on first call, reports unavailable without backend)"]
    ODS --> SX["SearXNG  http://127.0.0.1:8888<br/>format=json, meta-search over public engines"]
    SX --> HITS["top-k URLs + snippets"]
    HITS --> PRO{"pro_mode?"}
    PRO -- "no" --> SUM
    PRO -- "yes" --> CR["crawl4ai scraper<br/>Playwright Chromium, markdown output"]
    CR --> CH["chunk pages"]
    CH --> EMB["OllamaSemanticSearcher<br/>POST /api/embed qwen3-embedding:0.6b<br/>cosine rerank of chunks vs query"]
    EMB --> SUM["Literature-role LLM (qwen3:32b)<br/>summarises sources into an answer"]
    SUM --> ANS["answer with sources -> agent observation"]

    AX["FetchArxivPapersTool<br/>arxiv API + PyMuPDF text"] --> AGENT["IdeationAgent / ResourcePreparationAgent"]
    SS["PaperSearchTool<br/>Semantic Scholar API"] --> AGENT
    ANS --> AGENT
```

Nothing in this chain leaves our control except the public search engines SearXNG queries and the
pages it scrapes. There are no API keys. The reranker is a plain embedding call to the same Ollama
server, so no extra GPU service is needed.

---

## 5. Control panel, state and observability

```mermaid
flowchart TB
    subgraph PANEL["Control panel  (ui/)"]
        FE["static/index.html + app.js + styles.css<br/>no build step, hash router"]
        BE["server.py  FastAPI + uvicorn :8765"]
        JOBS["jobs.py<br/>Popen launcher, process-group stop (psutil),<br/>registry results/.ui_jobs.json"]
        PROF["profiles.py<br/>read/validate/save configs/llm/*.yaml,<br/>list models from endpoints"]
        INS["inspect_run.py<br/>steps, LLM calls, messages, file tree"]
        FE <-- "REST + SSE" --> BE
        BE --> JOBS & PROF & INS
    end

    JOBS -- "launch_multiagent.py --profile --workspace --callback-port" --> LAUNCH["Launcher process"]
    JOBS -- "TCP: interrupt / instruction / mode" --> LAUNCH
    LAUNCH --> AGENTS["Manager + workers"]

    subgraph WS["Workspace  results/freephdlabor_TIMESTAMP/"]
        CON["console.log"]
        MEM["AGENT/memory_backup/*.jsonl<br/>every step, written live<br/>(AutomaticContextCompactor)"]
        LLMLOG["agent_llm_calls.jsonl<br/>LLMCallLogger: prompt, output, tokens, ms"]
        MSG["inter_agent_messages/"]
        FILES["idea.json, experiment_results/, paper.tex, paper.pdf"]
    end
    LAUNCH --> CON
    AGENTS --> MEM & LLMLOG & MSG & FILES
    INS -. "polls" .-> WS

    PHX["Arize Phoenix (optional, --phoenix)<br/>OpenTelemetry traces via openinference-smolagents"]
    AGENTS -. "spans" .-> PHX

    HEALTH["/api/health<br/>nvidia-smi, docker version, endpoint ping, psutil"] --> BE
```

The panel is deliberately thin: it never talks to the agents' internals. It starts the launcher as
a child process, tails its console, and reads the same files the agents write. That makes it safe
to restart the panel during a run, and it means CLI-started runs appear in the panel too (as
"external", read-only but resumable). Steering goes through the launcher's existing TCP interrupt
protocol. Role and model changes edit the profile YAML through the same validation the launcher
uses, so a proprietary model name is refused in the UI exactly as it would be on the command line.

---

## 6. Technology stack

| Layer | Technology | Role in the system | License |
|---|---|---|---|
| Agent framework | **smolagents 1.26** (Hugging Face) | `CodeAgent` manager and workers, `managed_agents` delegation, tool interface, `LocalPythonExecutor` and `DockerExecutor` | Apache-2.0 |
| LLM routing | **LiteLLM** | Uniform chat interface over `ollama_chat/` and OpenAI-compatible endpoints; `num_ctx`, temperature, max tokens per role | MIT |
| Model serving | **Ollama 0.22** (llama.cpp backend) | GGUF inference for all roles, embeddings, vision; OpenAI-compatible `/v1` | MIT |
| Alternative serving | **vLLM** | GPTQ, tensor-parallel serving for the throughput profile | Apache-2.0 |
| Models | Qwen3 32B / Coder 30B / VL 4B / Embedding 0.6B, Mistral Small 24B | See section 3 | Apache-2.0 |
| Experiment engine | **AI-Scientist-v2** (vendored under `external_tools/run_experiment_tool/`) | Best-first tree search over generated experiment code, four stages, plot analysis | Apache-2.0 |
| ML stack inside experiments | PyTorch, transformers, datasets, scikit-learn, numpy, pandas, matplotlib, seaborn, scipy | Code the agents write and run | BSD/Apache |
| Code sandbox | **Docker** + Jupyter Kernel Gateway image `freephdlabor-kernel` | Experimental agent sandbox (falls back to local, see section 1); target is the experiment subprocess | Apache-2.0 |
| Web search | **SearXNG** | Self-hosted meta-search, JSON API | AGPL-3.0 |
| Scraping | **crawl4ai** + Playwright Chromium | Fetch and convert pages to markdown | Apache-2.0 |
| Reranking | Ollama `/api/embed` + torch cosine | Replaces Infinity embedding server | MIT |
| Literature APIs | `arxiv` package, Semantic Scholar REST, PyMuPDF | Paper search and PDF text | MIT / AGPL (PyMuPDF) |
| Paper production | TeX Live (pdflatex, bibtex), ICML 2024 template | Compile the paper | LPPL |
| Control panel | **FastAPI**, **uvicorn**, psutil, httpx; plain HTML/CSS/JS | Monitor, steer, configure | MIT / BSD |
| Tracing (optional) | Arize Phoenix, OpenInference smolagents instrumentor | Span-level traces of every agent step | Apache-2.0 / Elastic |
| Config and tests | PyYAML, python-dotenv, pydantic, pytest, ruff | Profiles, `.env`, validation, 37 tests | MIT |
| Infra | 8x Tesla V100-SXM2-32GB node (we use cards 4-7), CUDA, Docker Compose (`docker/compose.v100.yaml`) | Deployment | - |

---

## 7. Repository map

```
Research_Agent/
├── launch_multiagent.py          entry point: profile -> models -> agents -> run, interrupt port
├── freephdlabor/
│   ├── model_factory.py          profile YAML -> RoleModels (open-only policy, env expansion)
│   ├── config.py                 load_llm_config, legacy detection
│   ├── args.py                   CLI flags (--task --profile --workspace --resume --callback-port ...)
│   ├── utils.py                  initialize_agent_system (builds manager + 6 workers), memory save
│   ├── llm.py                    VLM client on the profile's local endpoint
│   ├── agents/                   ManagerAgent, IdeationAgent, ExperimentationAgent,
│   │                             ResourcePreparationAgent, WriteupAgent, ReviewerAgent,
│   │                             ProofreadingAgent; BaseResearchAgent (executor choice,
│   │                             import filtering), context_compaction (step backups)
│   ├── prompts/                  system prompt template + per-agent instructions
│   ├── toolkits/                 idea tools, paper_search, run_experiment_tool (subprocess),
│   │   ├── general_tools/        open_deep_search (SearXNG/crawl4ai/rerankers), fetch_arxiv_papers,
│   │   │                         file_editing, text_inspector, visual_qa, talk_to_user
│   │   └── writeup/              LaTeX generate/verify/compile/reflect, plot tools, citations, ICML style
│   ├── interpreters/             WorkspacePythonExecutor (local), docker_workspace_executor (sandbox)
│   ├── interaction/              TCP interrupt socket and step callback (human-in-the-loop)
│   ├── logging/llm_logger.py     agent_llm_calls.jsonl writer
│   └── supervision/              validation strategies (Phase 2 safeguards land here)
├── external_tools/run_experiment_tool/   vendored AI-Scientist-v2 (local OpenAI-compatible backend)
├── configs/llm/                  dev.yaml, v100-ollama.yaml, v100-vllm.yaml
├── docker/                       Dockerfile.agent-kernel (sandbox image), compose.v100.yaml (vLLM, Ollama, SearXNG, Phoenix)
├── ui/                           control panel backend (server, jobs, profiles, inspect_run) and static frontend
├── scripts/                      smoke_models.py, smoke_search.py, tiny_run.py
├── tests/                        model factory, UI API, Docker port allocation, local backend
├── docs/                         DEPLOY_V100.md, CONTROL_PANEL.md, ARCHITECTURE.md (this file)
├── IMPLEMENTATION_PLAN.md        phases, decisions, dated status log
└── .env.example                  endpoints, GPU placement, search and sandbox variables
```

---

## 8. Data and control flow in one sentence each

* **Control** flows top-down: operator → launcher → manager → worker → tool → subprocess/container.
* **Data** flows through the workspace folder: every agent reads and writes files there, and the
  worker's return value is only a short report pointing at them.
* **Model calls** flow through one factory so a single YAML line changes which model plays a role.
* **Observability** flows out of the same workspace: step backups, LLM call log, console, and
  optional Phoenix traces are all written by the run itself and only read by the panel.
* **Safety boundaries**: the open-only policy blocks proprietary endpoints; agent Python is confined to
  the workspace folder and an import allow-list, and the experiment subprocess is the planned Docker boundary; the panel binds to localhost and is reached over
  an SSH tunnel.
