# Open-Source Autonomous Research Organisation — Implementation Plan (v2)

**Goal:** a multi-agent system in which specialised agents research a topic autonomously, talk to each other, check each other's work, run experiments, and converge on written conclusions — built only from open-source packages and open-weight models, with no proprietary API in the loop.

**Base to customise:** [ltjed/freephdlabor](https://github.com/ltjed/freephdlabor) (MIT, smolagents + LiteLLM, manager–worker, file-based shared workspace).
**Scientific-rigour design to graft on:** arXiv 2610.40589 ("Collaborative AI agents for autonomous experimental research with solid-state quantum spins", Mansouri et al., Institute of Science Tokyo; code released as [Auctopus](https://github.com/E-zClap/auctopus), MIT).
**Additional sources (v2):** own survey of 2025–26 open-source AI-scientist systems, multi-agent frameworks and protocols, and MCP (sections 1.2, 3.2, 4a). Everything marked *unverified* was not confirmed from a primary source.

Changes in v2 are summarised in §11.

---

## 1. What the sources contribute

### 1.1 The three links you gave

| Source | Take | Leave |
|---|---|---|
| **freephdlabor** | Runnable skeleton: `BaseResearchAgent` (smolagents `CodeAgent`), `ManagerAgent` with `managed_agents`, workspace dir as shared state, memory persistence (`*_memory.jsonl`), context compaction callback, TCP human-interrupt channel, Phoenix tracing, LaTeX toolchain, vendored AI-Scientist-v2 tree-search experiment runner, `.llm_config.yaml` per-component model selection. | Hard dependence on Claude/GPT (model router in `utils.create_model`, AI-Scientist `llm.py` raises on unknown models, VLM helper GPT-only). Purely linear Ideation→Experiment→Writeup→Review flow with no independent verification. Deterministic (non-LLM) compaction. No sandbox. Linux-only env. |
| **arXiv 2610.40589 / Auctopus** | The *organisation design*: independent **Proposers** (no shared context) → **PI** that can reject whole batches with written reasons → **exclusion list** to force idea diversity → separate **Computational researcher** reproducing claims → **prediction lock** (criteria hashed before data is seen) → **Safety agent** inside human-set limits → **fresh-context Reviewers** who see only the artefact. Verdict vocabulary: *support / contradiction / inconclusive*. Pilots never replace the original verdict. Auctopus repo (15 stars) ships the engine, templates, a mock-model `dry-run`, docs for domain packs/safety/remote agents — but **not the study's prompts**; no documented open-model support. | Everything ran on GPT-6 / Claude via Codex and Claude Code; real NV-centre hardware. |
| **Google AI Mode thread** | Confirms the pattern space (Agent Laboratory, AI Scientist, VirSci, Sparks, FAROS, Co-Scientist: role specialisation, adversarial debate, closed-loop execution, rejection gates). | Nothing to implement directly. |

### 1.2 What my own survey added (systems worth borrowing from)

Ranked by reusability for an open-weights-only build. Licenses checked on GitHub 2026-12-04.

| # | System | License | What to borrow | Open-model support |
|---|---|---|---|---|
| 1 | [Kaimen-Inc/Co-Scientist](https://github.com/Kaimen-Inc/Co-Scientist) (open re-implementation of Google's AI Co-Scientist) | Apache-2.0 | Generation → Reflection → **Ranking by pairwise Elo debates** → Evolution → Proximity clustering → Meta-review; Supervisor over a **durable SQLite task queue** (lease / dead-letter / resume); termination on budget or Elo stability. | **Yes, out of the box** (`ollama`, `openai_compatible` → vLLM). Some debate modes raise `NotImplementedError`. |
| 2 | [DeepScientist](https://github.com/ResearAI/DeepScientist) (ICLR 2026) | Apache-2.0 | **Findings Memory** that keeps failed paths; Bayesian-optimisation over a Research Map; **one git repo per research "quest"** for auditability; human pause/take-over. | Ollama guide exists; runners are coding agents (use OpenCode to stay open). |
| 3 | [ASI-Arch](https://github.com/GAIR-NLP/ASI-Arch) | Apache-2.0 | **Blackboard pattern**: MongoDB "collective memory" of all experiments + FAISS dedup + Model Judger + paper-RAG "Cognition Base". | Provider not documented (*unverified*). |
| 4 | [SageAgent / InternAgent + MLEvolve](https://github.com/InternScience/SageAgent) | Apache-2.0 | MCTS over experiment variants, cross-session outcome memory, paper-reproduction tasks (ResearchClawBench). | OpenRouter-style config; experiment backend is Claude Code → swap. |
| 5 | [CycleReviewer / DeepReviewer](https://github.com/zhu-minjun/Researcher) (WestlakeNLP) | **custom licence, gated weights** | The only **open-weight reviewer models** (8B/70B/123B on Llama-3.1; DeepReviewer 7B/14B on Qwen) → a fully local, *different-model* critic to avoid self-grading and review-score hacking. | Yes (local weights). Read licence before commercial use. |
| — | [ToolUniverse](https://github.com/mims-harvard/ToolUniverse) | Apache-2.0 | 2,700+ scientific tools behind **4–5 MCP discovery tools** (`--compact-mode`), two-tier caching for reproducibility. Audit (arXiv 2609.26836) reports silent failures → verify outputs. | Explicitly supports Qwen/DeepSeek/open models. |
| — | [AI-Researcher (HKUDS)](https://github.com/HKUDS/AI-Researcher) | **no LICENSE file** | Scientist-Bench evaluation idea; `global_state.py` shared-state module. | LiteLLM naming → plausible. Don't vendor code until licensed. |
| — | [Denario](https://github.com/Denario-AI/Denario) + cmbagent | GPL-3.0 (cmbagent Apache-2) | Planner/controller/engineer loop; LaTeX journal styles. | *unverified* |
| — | [Robin](https://github.com/Future-House/robin) | Apache-2.0 | Pairwise-ranking prompts (`prompts.py`). | LiteLLM, but data-analysis agents need a paid Edison key. |
| — | AgentRxiv (branch of Agent Laboratory, MIT) | MIT | Parallel labs sharing a similarity-search preprint server (+9.6 pts on MATH-500 in paper). | — |

Skip or treat as warnings: Dolphin (CC BY-NC), jataware/open-coscientist and gomesgroup/coscientist (Commons Clause), Jr. AI Scientist (release paused; read its risk list: review-score hacking, citation fabrication, fabricated results), Kosmos/ScientistTwo/Zochi (closed).

**Cross-cutting evidence that shaped v2**
- Only 38 % of 24 runnable AI-scientist systems release seeds/traces or verify novelty (arXiv 2608.05179); MLR-Bench found ~80 % of agent outputs fabricated or flawed → trace logging, fixed seeds, novelty checks and reproduction gates from day one.
- LLM judges anchor on prior scores even as metadata (arXiv 2608.25869, follow-ups 2604.16790, 2611.29829); **prompt-level "ignore the anchor" fails, structural isolation works** → blinding enforced in the message bus, not in prompts.
- Three-LLM review panels disagree substantially (arXiv 2607.28631, ρ≈0.32) → use ≥2 reviewers from different model families.

---

## 2. Constraints and assumptions

- **Open-source only.** Framework, serving, tracing, search, sandboxing, and model weights must all be open. External *free data APIs* (arXiv, OpenAlex, Semantic Scholar, Materials Project) are allowed as data sources; flagged where used.
- **Host:** Windows 11. freephdlabor's pinned env is linux-64 and needs pdflatex. Plan assumes **WSL2 (Ubuntu 24.04) + Docker Desktop (WSL backend) + NVIDIA Container Toolkit**. All commands run inside WSL2.
- **GPU:** unknown → three hardware tiers (§6); Phase 0 detects and picks.
- **Domain:** default to computational/ML research. Safety agent and instrument layer become a pluggable `ExperimentBackend` so a lab/hardware domain can be added later.

---

## 3. Target architecture

### 3.1 Agents (roles)

| Agent | Origin | Responsibility | Context policy |
|---|---|---|---|
| **Manager / Router** | freephdlabor `ManagerAgent` (slimmed) | Routes messages between roles, enforces stage gates and budgets, maintains `exclusions.json`. Does *not* judge science. | Persistent per project |
| **Proposer ×N** (default 5) | Paper §2; Co-Scientist Generation | Each independently generates a batch of hypotheses from task + exclusions + organisation memory. Never sees siblings. | Fresh per batch |
| **Ranker** (new in v2) | Co-Scientist Ranking + Proximity | Dedups by mechanism (embeddings + LLM), then **pairwise Elo debates** between surviving proposals; passes a ranked shortlist to the PI. | Fresh per tournament |
| **PI (Principal Investigator)** | Paper §2–3 | Accepts/rejects with written reasons (novelty, validity, significance, feasibility, testability), may reject the whole batch; develops theory/method; writes prediction locks; issues verdicts; owns the internal manuscript. | One persistent conversation per project |
| **Literature agent** | freephdlabor search tools, **via MCP** (§4a) | Five closest works, `references.bib`, flags ideas lifted from published future-work sections (excluded by rule). | Fresh per request |
| **Computational Researcher** | Paper §3; freephdlabor `ExperimentationAgent`; **runs in a Docker sandbox** | Independently re-derives claims, stress-tests, builds the digital twin, implements and runs experiments. Working dir persists. | Persistent working dir, fresh conversation per task |
| **Feasibility Reviewer** | Paper §7 | Compute/data/time feasibility, separate from scientific review. | Fresh |
| **Safety Gate** | Paper (safety agent) | Checks each experiment plan against `limits.yaml` (GPU-hours, disk, network, packages; later voltage/power). Sole publisher of `experiment.approved`. | Fresh; stateless |
| **Writeup agent** | freephdlabor `WriteupAgent` | LaTeX manuscript; open-VLM figure check. | Persistent per project |
| **Manuscript Reviewers ×2–3** | Paper §5; CycleReviewer/DeepReviewer weights | Receive **only** the PDF/tex. At least one reviewer from a **different model family** than the PI. Referee report + recommendation + confidence. | Fresh per round, bus-blinded |
| **Proofreader** | freephdlabor | Typos / LaTeX QA. | Fresh |

### 3.2 Communication model (decision: smolagents + custom SQLite bus)

Framework alternatives were evaluated (LangGraph, AutoGen/AG2, Microsoft Agent Framework, CrewAI, CAMEL/OWL, OpenAI Agents SDK, Google ADK, Pydantic AI, LlamaIndex Workflows, MetaGPT, ChatDev, Letta, OpenHands). Verdict: **stay on smolagents for the per-agent loop; build a small bus; borrow designs, not frameworks.** Reasons: AutoGen is archived; AG2 broke its API at 1.0; CrewAI/ADK make custom visibility rules hard; A2A/AGNTCY/ANP are network protocols that are overkill for one machine; MetaGPT's role-subscribed message pool is the right *design* but the code is research-grade.

Verified in smolagents source: a managed agent is invoked through `run(..., reset=True)`, so **sub-agents already get fresh context per delegation**, and there is **no peer channel** — workers are callable only by their manager. Hence the bus.

Three channels, all logged and replayable:

1. **Hierarchical delegation (kept)** — smolagents `managed_agents` for stage transitions.
2. **Peer message bus (new)** — one SQLite file in WAL mode, `<workspace>/bus.sqlite`:
   - Tables: `messages(id, ts, thread_id, sender_role, topic, kind, payload_json, visibility_scope)`, `claims(msg_id, worker, lease_until)`, `heartbeats(worker, last_seen)`, `artifacts(path, sha256, producer, created)`.
   - Pub/sub by **topic** (MetaGPT pattern): `task.*`, `proposal.*`, `verdict.*`, `experiment.plan`, `experiment.approved`, `experiment.result`, `review.*`, `revision.*`, `status.*`.
   - Tools on every agent: `SendMessage(topic|role, kind, body, attachments, thread_id=None)`, `ReadInbox(unread_only=True)`, `ReadThread(thread_id)`, `PostToBoard(topic, body)`, `ReadBoard(topic)`. Kinds: `question`, `answer`, `request_review`, `verdict`, `revision_request` (numbered changes, as in the paper), `status`.
   - Agents drain their inbox at the start of each step via the existing `step_callbacks` hook, so a Computational Researcher can ask the PI a clarifying question mid-task without the Manager.
   - **Isolation is enforced in the bus read path, never in prompts** (anchoring literature): Proposers subscribe only to `task.*`; a Reviewer is spawned per review with an empty inbox and the bus strips author identity, prior scores and discussion threads; the Safety Gate cannot be messaged by the role whose plan it judges; Proposer→Proposer sends are refused.
   - Atomic claim with `UPDATE ... RETURNING`; the LLM call, not SQLite, is the bottleneck. Payloads are **A2A-shaped** (task id, status, artifacts, per-role Agent Card) so an [a2a-sdk](https://github.com/a2aproject/a2a-python) adapter is a thin layer later; a NATS JetStream backend slots in when moving to a cluster (subjects map 1:1 to topics).
3. **Shared artefacts (kept + formalised)** — the workspace is the lab notebook: `exclusions.json`, `verdicts.jsonl`, `prediction_locks/<id>.json` + `.sha256`, `findings/` (Findings Memory incl. failures, from DeepScientist), `decisions.md`. The workspace is a **git repo auto-committed at every gate** (DeepScientist quest-per-repo; FAROS-style evidence history). Reviewers get a **read-only, filtered copy** containing only the artefact under review, because a shared `results/` folder would defeat blinding.

### 3.3 Control loop (one project)

```
0. Human writes task.md + limits.yaml                          (HITL: required)
1. Manager spawns N Proposers → batches of ideas                (parallel, isolated)
2. Ranker: mechanism dedup → pairwise Elo tournament → shortlist
3. PI verdict per proposal (JSON schema, guided decoding)
   ├─ none accepted after K batches → Manager extends exclusions.json → 1
   ├─ "revise" → proposal + full PI critique to a fresh Proposer (one hop only)
   └─ accepted → 4
4. Literature agent (MCP): 5 closest works; PI confirms novelty by mechanism
5. Feasibility Reviewer (fresh) → pass/fail; fail → 3
6. PI: theory/method + internal manuscript draft
7. Computational Researcher independently verifies claims (reproduce / stress-test / twin)
   └─ disagreement → PI↔CompRes thread on the bus until resolved or PI withdraws
8. PI writes PREDICTION LOCK → hashed, git-committed, read-only
9. Safety Gate approves plan against limits.yaml                 (HITL optional pause)
10. Computational Researcher runs experiment in Docker → results + logs + seeds
11. PI verdict: support | contradiction | inconclusive (criteria never relaxed post hoc;
    protocol amendments → re-run; original verdict stays on record)
12. Writeup → PDF; Proofreader
13. 2–3 blinded Reviewers (≥1 different model family) → score ≥ threshold & no blockers → done
    else numbered revision requests → 12 (max R rounds) → else archive as "inconclusive"
14. Findings Memory updated (accepted, rejected and failed paths) → next project
```

Budgets and termination belong to the Manager/engine (max batches, revision rounds, GPU-hours, Elo stability), not to the PI.

### 3.4 Memory and knowledge

- Per-agent memory: keep `save_memory/resume_memory` for persistent roles.
- Compaction: LLM summary with a small local model (replaces the deterministic summariser); keep raw step backups.
- Organisation memory (continual mode): `findings/` + `exclusions.json` + a local vector index (Chroma or LanceDB, BGE-M3 / nomic-embed) over past proposals, verdicts, failures and papers; Proposers, Ranker and PI query it. Optional later: an ASI-Arch-style paper-RAG "cognition base".

### 3.5 Human-in-the-loop

- Keep the TCP interrupt (`interrupt` / `pause` → inject instruction).
- Gate pauses configurable in `workflow.yaml` (e.g. `pause_before: [safety_gate, experiment_run, final_submit]`).
- Phoenix for traces; FastAPI + HTMX page over `bus.sqlite` for threads, verdicts, and gate approvals.

---

## 4. Open-source stack

| Layer | Choice | Notes |
|---|---|---|
| Agent framework | **smolagents** (Apache-2.0, v1.26) | Keep. `CodeAgent` sidesteps JSON tool-call parsers (tools are Python callables in generated code) — an advantage with local models. Use `executor_type="docker"`; never `additional_authorized_imports` on the host (NCC Group RCE finding). |
| Experiment sandbox | smolagents Docker executor **or** [OpenHands Software Agent SDK](https://github.com/OpenHands/software-agent-sdk) (MIT, LiteLLM-based, Docker/K8s workspaces, documents Ollama/vLLM/SGLang, needs ≥22k context) as a separate worker behind the bus | Start with the smolagents executor (Phase 1); move the Computational Researcher to OpenHands in Phase 4 if long coding sessions need it. |
| LLM gateway | **LiteLLM** | `hosted_vllm/...`, `ollama_chat/...`, `openai/...` + `api_base`. Its proxy also has an **MCP gateway** (one choke point for allow-lists/logging). |
| Serving | **vLLM** (GPU, OpenAI-compatible, guided JSON) · **Ollama / llama.cpp** (dev, CPU) · SGLang optional | vLLM flags: `--enable-auto-tool-choice --tool-call-parser hermes|qwen3_xml|openai|deepseek_v3|llama3_json`, `--tool-strict-level function`; serve ≥32k, ideally 64k+ context. |
| Reasoning models | **Qwen3** (32B, 30B-A3B, 235B-A22B), **DeepSeek-V3.x / R1**, **GLM-4.5**, **gpt-oss-120b/20b**, **Llama 3.3 70B**, **Kimi K2** | Open weights; mix families across roles (§6). Re-check latest releases in Phase 0. |
| Coding models | **Qwen3-Coder** (30B-A3B / 480B-A35B), **DeepSeek-Coder-V2/V3** | Computational Researcher, tree search. |
| Reviewer models | **CycleReviewer / DeepReviewer** (custom licence) as one reviewer; a general model from another family as the second | Avoid self-grading. |
| Vision-language | **Qwen2.5-VL / Qwen3-VL** via vLLM | Figure/PDF checks. |
| Embeddings / vector store | **BGE-M3** or **nomic-embed-text** · **ChromaDB** or **LanceDB** | Dedup, Proximity, organisation memory. |
| Literature | **MCP servers** (§4a) over arXiv / OpenAlex / Semantic Scholar / PubMed · **SearXNG** self-hosted web search · **GROBID** PDF→structured text | S2/OpenAlex are external free services; the rest is local. |
| Scientific tools | **ToolUniverse** in `--compact-mode` via MCP; domain servers (Materials Project `mp_api[mcp]`, RDKit/PubChem community servers) | Only for the Computational Researcher / Literature roles. |
| Message bus | **SQLite (WAL)** custom, ~300 lines; later **NATS JetStream** | Avoid Redis (licence churn) and RabbitMQ (ops). Temporal/Hatchet only if cluster-scale retries are needed. |
| Tracing | **Arize Phoenix** (wired) or **Langfuse** (self-hosted) | Bus messages exported as spans. |
| LaTeX | **TeX Live** in WSL2 / writeup container | Remove hard-coded `/home/tl784/...` paths. |
| Schemas / config | **pydantic** models for Verdict, PredictionLock, SafetyDecision, Message; YAML for `workflow.yaml`, `limits.yaml`, `.llm_config.yaml` | |
| Dashboard | **FastAPI + HTMX** | Minimal. |
| Evaluation | **AstaBench** (Apache-2.0, has an "open source & open weights" leaderboard category), **MLR-Bench** (MIT, MLR-Judge rubric), **PaperBench Code-Dev**, **DeepReview-Bench** for reviewer quality | See Phase 5. |

### 4a. MCP — can we use it, and does it help?

**Verdict: yes, narrowly — as the tool/data boundary for the Literature agent, the Computational Researcher's domain tools, and optionally LaTeX. Not as the agents' communication backbone, and not for the code sandbox.**

Status (verified Dec 2026): MCP is governed by the Linux Foundation's Agentic AI Foundation; current spec **2026-07-28** is stateless (no session handshake), tools/list is cacheable, Tasks are an extension, and **Sampling, Roots and Logging are deprecated** (removable from 2027-07). Python SDK is MIT; the whole stack is open source. A2A has also joined the same foundation and is explicitly the agent↔agent layer; MCP maintainers' 2026 roadmap has no agent-messaging primitive.

Where it helps here
- **Decoupled, allow-listed tool surfaces per role.** `MCPClient([...]).get_tools()` in smolagents, then filter to ≤10–15 tools per agent (tool-count degradation is real for small models; RAG-MCP reports ~13 % → ~43 % accuracy with retrieval-filtered tools). Prefix names to avoid collisions; set `structured_output=True`.
- **Literature access without writing scrapers**: see table below.
- **Scientific databases** through ToolUniverse compact mode (4–5 discovery tools instead of 2,700).
- **A natural safety-gate seam**: every external action passes through servers you run, log, sandbox and hash-pin.
- **Future hardware domain**: early SiLA2/Opentrons MCP bridges exist (`labmcp-sila2`, tested only on simulators) — a plausible path for the paper's "experimentalist", not production-ready.

Where it does not help
- **Inter-agent messaging.** MCP is tool/resource-oriented; agent-as-MCP-server patterns relied on sampling/resumability features now deprecated. Use the SQLite bus (and A2A later).
- **Code sandbox.** smolagents already has a Docker executor; `pydantic/mcp-run-python` (archived Jan 2026) and `e2b-dev/mcp-server` (archived Apr 2026) are dead.
- **Proposers, PI, Rankers, Reviewers** get **no MCP servers** (or read-only literature only) — fewer tools, less injection surface, cleaner blinding.

Recommended servers (community-maintained unless noted; pin versions)

| Role | Server | Licence |
|---|---|---|
| Literature | [blazickjp/arxiv-mcp-server](https://github.com/blazickjp/arxiv-mcp-server) (search, download, read sections, citation graph) | Apache-2.0 |
| Literature | [openags/paper-search-mcp](https://github.com/openags/paper-search-mcp) (arXiv, OpenAlex, S2, PubMed/PMC, bioRxiv, Crossref, OpenReview; keep its Sci-Hub connector disabled) | MIT |
| Literature | [cyanheads/openalex-mcp-server](https://github.com/cyanheads/openalex-mcp-server) | Apache-2.0 |
| Literature / Writeup | [54yyyu/zotero-mcp](https://github.com/54yyyu/zotero-mcp) for BibTeX | check repo |
| Comp. Researcher | [datalayer/jupyter-mcp-server](https://github.com/datalayer/jupyter-mcp-server) against a Jupyter kernel *inside the sandbox* | BSD-3 |
| Comp. Researcher | official `filesystem` + `git` servers from [modelcontextprotocol/servers](https://github.com/modelcontextprotocol/servers), scoped to the workspace; read-only for reviewers | MIT / Apache-2.0 |
| Domain tools | [ToolUniverse](https://github.com/mims-harvard/ToolUniverse) `--compact-mode` | Apache-2.0 |
| Domain tools | Materials Project `mp_api[mcp]` (free key); RDKit / PubChem community servers (*licences unverified*) | BSD / ? |
| Writeup | a LaTeX MCP server (e.g. RobertoDure/mcp-latex-server, IBM context-forge latex) — or simply a smolagents tool calling `latexmk` | MIT / Apache-2.0 |

Integration notes for smolagents + local models
1. One `MCPClient` per role with an explicit allow-list; never pass a whole server's tool list.
2. Run stdio servers in containers ([Docker MCP Gateway](https://github.com/docker/mcp-gateway), MIT, gives per-profile allow-lists, secrets, container-per-server) on the same Docker network as the sandbox; `cap_drop ALL`, egress only to the specific API hosts.
3. **Hash-pin `tools/list`** at startup and refuse to start if any description changed (rug-pull defence).
4. Pass every tool result through a sanitiser before it reaches the model: strip/flag imperative text, truncate, log to `agent_llm_calls.jsonl`.
5. Pin `mcp`, `smolagents` and server versions (`uvx pkg==x.y.z`); expect SDK major bumps. *Unverified:* whether current smolagents speaks the 2026-07-28 stateless mode natively — check `smolagents/mcp_client.py` and the `mcpadapt` pin in Phase 0.

Risks specific to MCP in a days-long autonomous run: tool poisoning via descriptions/results/error strings (OWASP MCP cheat sheet, CSA 2026 whitepaper); one poisoned abstract can steer a run; local models' susceptibility not separately measured (*assume higher*); confused deputy / key leakage (per-server keys, no shared env); supply chain (most science servers are single-maintainer).

---

## 5. Repository layout (fork of freephdlabor)

```
freephdlabor/
  agents/
    base_research_agent.py         # + inbox drain in step_callback, + fresh_context flag, + mcp allow-list
    manager_agent.py               # slimmed to routing/budget/exclusions
    proposer_agent.py              # NEW
    ranker_agent.py                # NEW (dedup + Elo tournament; port from Kaimen Co-Scientist)
    pi_agent.py                    # NEW
    literature_agent.py            # NEW (MCP-backed)
    computational_researcher.py    # renamed experimentation_agent + verification duties; Docker executor
    feasibility_reviewer.py        # NEW
    safety_gate.py                 # NEW
    writeup_agent.py / reviewer_agent.py / proofreading_agent.py   # kept; reviewer blinded via bus
    context_compaction.py          # LLM summariser option
  bus/                             # NEW
    store.py                       # SQLite WAL schema, claims/leases, visibility rules, A2A-shaped payloads
    tools.py                       # SendMessage / ReadInbox / ReadThread / PostToBoard / ReadBoard
    schemas.py                     # pydantic: Message, Verdict, PredictionLock, SafetyDecision, Finding
    backends/{sqlite,nats}.py      # NATS later
  mcp/                             # NEW
    clients.py                     # per-role MCPClient factories with allow-lists + tools/list hash pinning
    sanitizer.py                   # tool-result sanitiser
  toolkits/
    prediction_lock_tool.py        # NEW: write + sha256 + git commit + chmod read-only
    exclusions_tool.py             # NEW
    findings_memory.py             # NEW: DeepScientist-style, incl. failures; vector index
    sandbox/docker_runner.py       # NEW: RunExperimentTool inside a container with limits.yaml
    writeup/vlm_backend.py         # NEW: open VLM via vLLM
  llm/model_factory.py             # replaces utils.create_model: provider/api_base/ctx/family per role
  prompts/                         # one *_instructions.py per role, written from paper §1–§7 + Co-Scientist
  workflow/engine.py + workflow.yaml   # §3.3 as data; gates, budgets, pause points
external_tools/run_experiment_tool/  # AI-Scientist-v2: llm.py/vlm.py → OpenAI-compatible local endpoints
configs/ .llm_config.yaml · limits.yaml · mcp_servers.yaml · hardware_tiers/{a,b,c}.yaml
docker/  Dockerfile.agents · Dockerfile.experiment · Dockerfile.writeup · compose.yaml
         (vllm, phoenix, searxng, chroma, mcp-gateway, jupyter-sandbox)
dashboard/                          # FastAPI + HTMX over bus.sqlite
eval/                               # AstaBench / MLR-Bench harness, egress audit
tests/                              # bus isolation, lock hashing, schema validation, model routing, MCP pinning
```

---

## 6. Hardware tiers and model assignment

| Tier | Hardware | Serving | Manager / Ranker | PI | Proposers | Comp. Researcher / code | Reviewers | VLM |
|---|---|---|---|---|---|---|---|---|
| **C – dev** | No/low GPU | Ollama | Qwen3-8B | Qwen3-14B | Qwen3-8B (varied temps) | Qwen3-Coder-30B-A3B (Q4) or Qwen3-8B | DeepReviewer-7B + Llama-3.x-8B | Qwen2.5-VL-3B |
| **A – single 24 GB** | RTX 3090/4090 | vLLM (AWQ) | Qwen3-30B-A3B | Qwen3-32B-AWQ | Qwen3-30B-A3B | Qwen3-Coder-30B-A3B | DeepReviewer-14B + gpt-oss-20b | Qwen2.5-VL-7B |
| **B – server ≥80 GB** | A100/H100, multi-GPU | vLLM TP | Qwen3-30B-A3B | Qwen3-235B-A22B or DeepSeek-V3.x | Qwen3-235B-A22B | Qwen3-Coder-480B-A35B / DeepSeek-V3.x | CycleReviewer-70B + GLM-4.5 or gpt-oss-120b | Qwen3-VL |

Rule: PI and at least one Reviewer come from **different model families**. Tier C is for plumbing only; research quality needs A or B.

---

## 7. Phased implementation

### Phase 0 — Environment (1–2 days)
- WSL2 Ubuntu 24.04, Docker Desktop (WSL backend), NVIDIA Container Toolkit, TeX Live, Python 3.11.
- Detect GPU → tier; `compose.yaml` with vLLM or Ollama, Phoenix, SearXNG, Chroma, Docker MCP Gateway.
- Pull models; smoke-test each endpoint with LiteLLM and a JSON-schema-constrained prompt; confirm vLLM tool-call parser per model.
- Check smolagents `MCPClient` against the 2026-07-28 stateless spec with one literature server.
- **Done when:** every role in `.llm_config.yaml` answers a schema-constrained prompt from a local endpoint, and one MCP tool call round-trips through smolagents.

### Phase 1 — freephdlabor on open models, end to end (≈1 week)
1. `utils.create_model` → `llm/model_factory.py`: per-role `provider`, `model`, `api_base`, `context_length`, `family`; map `vllm → hosted_vllm/`, `ollama → ollama_chat/`. Fix the argparse-default-override bug.
2. `context_compaction.py`: limits from config.
3. AI-Scientist `llm.py` / `vlm.py`: OpenAI-compatible branch from `OPENAI_BASE_URL` instead of `ValueError`.
4. `vlm_backend.py`: open VLM for `VLMDocumentAnalysisTool`.
5. Switch `ExperimentationAgent` to `executor_type="docker"`; `latex_compiler_tool.py` drop hard-coded paths; `environment.yml` → `pyproject.toml`; delete committed `.env`, add `.env.example`.
6. Replace Serper with SearXNG; add the Literature agent's MCP client with arxiv + paper-search servers, allow-listed and hash-pinned.
- **Done when:** `launch_multiagent.py --task "<small ML task>"` yields a compiled PDF with **no proprietary keys set**, and the egress log shows only local endpoints + arXiv/S2/OpenAlex.

### Phase 2 — Scientific safeguards + tournament (≈2–3 weeks)
1. `bus/schemas.py`: `Verdict`, `PredictionLock`, `SafetyDecision`, `Finding`.
2. Proposer pool (N isolated runs); **Ranker** ported from Kaimen Co-Scientist (mechanism dedup via embeddings, pairwise Elo debates, stability-based termination).
3. `PIAgent` with guided-decoding verdicts; batch rejection; exclusion growth after K no-accept batches; one-hop revision.
4. `FeasibilityReviewer`, `SafetyGate` + `limits.yaml`, `prediction_lock_tool` (hash + commit + read-only), support/contradiction/inconclusive verdicts with "criteria never relaxed" enforced by the engine.
5. Reviewers: fresh instance, artefact-only input, one from a different family (DeepReviewer/CycleReviewer where licence permits).
6. `workflow/engine.py` + `workflow.yaml` encode §3.3; Manager prompt shrinks to routing.
- **Done when:** on a seeded "bad idea" task the system rejects ≥1 full batch with reasons and extends exclusions; a tampered lock is caught by hash mismatch; Elo ranking is stable across two runs with fixed seeds.

### Phase 3 — Peer communication bus (≈1–2 weeks)
1. `bus/store.py` (WAL, atomic claims, leases, dead-letter, heartbeats, visibility scopes) + `bus/tools.py` on every agent; inbox drain in `BaseResearchAgent`.
2. Threaded PI↔Computational Researcher disagreement protocol; numbered Reviewer→Writeup revision requests.
3. Blinding: reviewer read-only filtered artefact copy; author/score stripping in the read path.
4. Bus messages exported as Phoenix spans; dashboard thread view.
- **Done when:** a CompRes agent asks the PI a question mid-experiment, gets an answer, and continues with no Manager involvement; a Proposer→Proposer send and a Reviewer read of `proposal.*` are refused (tests).

### Phase 4 — Persistent organisation / continual mode (≈2–3 weeks)
1. Multi-process mode: each persistent role is a worker with a heartbeat draining its inbox (Paperclip/Clawe pattern); optional OpenHands worker for the Computational Researcher.
2. Findings Memory + vector index; Proposers/Ranker/PI query it; failures stored, not just wins.
3. LLM compaction; git auto-commit at gates; `knowledge/` promoted across projects.
4. Dashboard gate approvals; A2A adapter stub over the bus (payloads already A2A-shaped).
- **Done when:** two consecutive projects run unattended, the second's Proposers avoid the first's rejected mechanisms, and a human approves the Safety gate from the dashboard.

### Phase 5 — Domain customisation and evaluation (ongoing)
1. `ExperimentBackend` interface: `ml_treesearch`, `python_script`, `simulation`, stub `instrument` (Safety limits become physical; SiLA2 MCP bridges as the eventual path).
2. Evaluation harness: AstaBench subset (literature, code, discovery tasks) and MLR-Bench with MLR-Judge; reviewer quality on DeepReview-Bench; internal metrics: proposals per acceptance, % inconclusive, reproduction pass rate, GPU-hours per paper, egress audit; **ablations**: ±exclusions, ±blinded reviewers, ±Elo ranking, single-family vs mixed-family roles.
3. Prompt refinement from local `agent_llm_calls.jsonl` (freephdlabor's analysis-command pattern, re-targeted).

---

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Mid-size open models drift in long ReAct loops | Short stage-scoped tasks; guided-decoding JSON; engine-enforced gates; fresh contexts for judgement roles; ≥32B for tool-heavy roles |
| Self-confirmation / review-score hacking | Different model families for PI vs Reviewers; blinding in the bus read path; open-weight reviewer models |
| Fabricated results (MLR-Bench ~80 %) | Reproduction gate before any claim; fixed seeds; prediction lock; raw logs attached to verdicts |
| Generated code harms the host | Docker executor, no network by default, `limits.yaml`, Safety Gate; never host-side `additional_authorized_imports` |
| MCP tool poisoning / rug pull | Allow-lists, hash-pinned `tools/list`, sanitiser, containerised servers, version pins |
| Tool sprawl for small models | ≤10–15 tools per role; ToolUniverse compact mode; no tools for judgement roles |
| Context limits (32k–128k locally) | LLM compaction, artefacts as files, retrieval over workspace |
| Idea homogeneity (paper: 52/56 proposals in rejected families) | Exclusions, Proximity/Elo, temperature/persona diversity, Findings Memory of past rejections |
| Licence contamination | Vendor only Apache/MIT code (Kaimen Co-Scientist, DeepScientist ideas, ASI-Arch design); treat CycleReviewer weights per their licence; avoid GPL/NC/Commons-Clause code |
| SQLite is single-host | Bus interface abstracts the backend; NATS JetStream when clustering |
| Upstream drift (smolagents small team; MCP SDK churn) | Pin versions; tests for bus, locks, routing, MCP pinning |
| "Open-source only" leakage | Egress allow-list in compose; CI test failing on any `api.openai.com` / `anthropic.com` host in LiteLLM logs |

---

## 9. Decisions needed from you before Phase 0

1. **Hardware:** which GPU(s) locally, any server/cluster? (picks the tier)
2. **Domain:** ML/computational research first (default), or a specific science domain with data/simulators?
3. **Experiments:** code-only sandbox, or will a real instrument/lab API ever be in the loop?
4. **Reviewer model licence:** are you fine using CycleReviewer/DeepReviewer weights under their custom licence, or should both reviewers be general open-weight models?
5. **Where to work:** a folder for the fork.

---

## 10. Source list (beyond your three links)

Systems: Kaimen-Inc/Co-Scientist · ResearAI/DeepScientist (arXiv 2509.26603) · GAIR-NLP/ASI-Arch (2507.18074) · InternScience/SageAgent (2505.16938, 2602.08990) · zhu-minjun/Researcher (2411.00816, 2503.08569) · mims-harvard/ToolUniverse (2509.23426) · HKUDS/AI-Researcher (2505.18705) · Denario-AI/Denario (2510.26887) · Future-House/robin (2505.13400) · AgentRxiv (2503.18102) · Jr. AI Scientist (2511.04583).
Evidence: Verification Gap survey (2608.05179) · judge anchoring (2608.25869, 2604.16790, 2611.29829) · 3-LLM review disagreement (2607.28631) · MLR-Bench (2505.19955) · AstaBench (2510.21652) · PaperBench (2504.01848) · "A Survey of AI Scientists" (2510.23045) · "AI-Research Agents in the Wild" (2609.11975) · awesome-ai-auto-research (worldbench).
Frameworks/protocols: smolagents · LangGraph multi-agent docs · microsoft/agent-framework · ag2ai/ag2 · OpenHands/software-agent-sdk · a2aproject/a2a-python (spec 1.0) · MetaGPT (2308.00352) · Paperclip · Clawe · OpenAgents · NATS vs RabbitMQ · SimpleBroker/djobs (SQLite queues).
MCP: modelcontextprotocol.io spec 2026-07-28 + deprecations + 2026 roadmap · Linux Foundation AAIF announcement · smolagents tools tutorial · vLLM tool-calling docs · Docker local-LLM tool-calling eval · a2a-protocol.org "A2A and MCP" · OWASP MCP cheat sheet · CSA MCP security whitepaper (2026) · RAG-MCP · docker/mcp-gateway · server repos listed in §4a.

---

## 11. Changes from v1

- Added **Ranker** role with mechanism dedup + pairwise Elo tournament (from the open Co-Scientist re-implementation).
- Added **Findings Memory** incl. failed paths and **git-per-project** auditing (DeepScientist); workspace is a git repo.
- Communication decision made explicit: smolagents loop + **custom SQLite bus with topic pub/sub and bus-enforced visibility**, A2A-shaped payloads, NATS as the cluster backend; frameworks evaluated and rejected listed in §3.2.
- **MCP section (§4a)** with a verdict, per-role server table, integration and security notes; MCP added to Literature and Computational Researcher roles only.
- Reviewers must span **two model families**; open-weight reviewer models (CycleReviewer/DeepReviewer) added with a licence caveat.
- Sandbox: smolagents Docker executor from Phase 1; OpenHands SDK as the Phase 4 option.
- Evaluation: AstaBench, MLR-Bench, PaperBench, DeepReview-Bench named; ablation list extended.
- Licence screening added to risks; ranked shortlist of reusable codebases in §1.2.

---

## 12. Status log

### 2026-12-04 — Phase 0/1 in progress (branch `feat/open-source-models`)

Done
- Fork cloned into `Research_Agent/`; Python 3.12 venv with smolagents 1.26, LiteLLM 1.112, openai 3.x.
- **Model layer rewritten**: `freephdlabor/model_factory.py` builds per-role `LiteLLMModel`s from `configs/llm/<profile>.yaml`
  (endpoints: ollama / vllm / openai_compatible; `open_only: true` refuses proprietary names, with `gpt-oss`/`gpt-neo` exempt).
  Legacy router moved to `freephdlabor/legacy_models.py`. `.llm_config.yaml` now only points at a profile.
- Profiles: `dev` (CPU, Ollama `qwen3:4b-instruct` + `qwen2.5vl:3b`), `v100-ollama`, `v100-vllm`.
- Launcher: `--profile`, `--no-log-redirect`, `--phoenix`, UTF-8 console, CLI override bug fixed, Phoenix optional.
- **AI-Scientist-v2 subprocess** talks to any OpenAI-compatible server: `ai_scientist/local_models.py`,
  `treesearch/backend/backend_local.py` (forced tool-call → JSON-mode fallback with schema validation), router patched,
  `gpt-4o` hard-codes in `journal.py` / `log_summarization.py` routed to the feedback/report model, `anthropic` optional.
- VLM path (`freephdlabor/llm.py`, `vlm_document_analysis_tool.py`) uses the profile's local VLM endpoint.
- OpenDeepSearch: SearXNG auto-selected when `SEARXNG_INSTANCE_URL` is set; summariser model routed to the local endpoint;
  fastText quality classifier made optional (no Windows wheel).
- LaTeX binaries found via PATH / `PDFLATEX_BIN` / `BIBTEX_BIN` (hard-coded user paths removed).
- Docker executor hook for worker agents (`interpreters/docker_workspace_executor.py`, `docker/Dockerfile.agent-kernel`);
  manager stays local (smolagents limitation).
- `.env` untracked; `.env.example`; `pyproject.toml`; `docker/compose.v100.yaml`; `docs/DEPLOY_V100.md`; `scripts/smoke_models.py`.
- `web_search` tool is now lazy: without `SEARXNG_INSTANCE_URL` (or a Serper key) agents still construct and the tool
  reports itself unavailable; Infinity reranker endpoint configurable via `INFINITY_EMBEDDING_URL`.
- Missing optional authorized imports (e.g. `sklearn`) are dropped with a warning instead of failing agent construction
  (smolagents >= 1.20 checks installation); `seaborn`/`scipy` added to `pyproject.toml`.
- Tests: `tests/` (21 passing) cover factory routing, open-only policy, profiles, local backend fallback paths, lazy search tool.
- Live check: dev profile smoke test answered from local Ollama for the agent path, the experiment-subprocess path and the VLM.
- Full agent tree imports on Windows; `scripts/tiny_run.py` builds the 7-agent system and runs the manager on a file task.
  Verified 2026-12-04 on the dev profile: manager wrote and listed the file in one step (291 s on CPU with qwen3:4b-instruct).

Findings worth keeping
- Ollama + Qwen3 *thinking* variants return empty `content` when `max_tokens` is small (reasoning consumes the budget);
  `reasoning_effort: none` via LiteLLM breaks the split. Use `qwen3:*-instruct` for tool-heavy roles, or keep ≥4k max_tokens.
- smolagents 1.26 refuses remote executors (Docker) for agents with `managed_agents` → Docker applies to workers only.
- **The node's torch cannot use the V100s** (2026-12-07): the venv has `torch 2.15.0+cu132`. CUDA 13 dropped Volta
  (sm_70) and PyTorch 2.15 publishes CUDA 13 wheels only; 2.14 on the cu126 index is the last build with Volta
  kernels. Fix: `pip install "torch==2.14.*" --index-url https://download.pytorch.org/whl/cu126` before the project
  install; `scripts/smoke_cuda.py` verifies a matmul on every visible card and the transformers import inside the
  agent interpreter (the dynamo "Duplicate dispatch rule" crash seen in the first run).
- **Root cause of the interpreter crash: the node's venv runs Python 3.11.0rc1.** A plain `import torch._dynamo` fails
  there with `AttributeError: module 'sys' has no attribute 'get_int_max_str_digits'` (added by the CVE-2020-10735 fix
  in September 2022, after rc1). The first failed import leaves dynamo's polyfills half-registered, so the retry inside
  the agent interpreter reports "Duplicate dispatch rule for sys.intern". Fix: rebuild the venv on a final Python
  (uv-managed 3.12, no root); the panel's health check and `smoke_cuda.py` now flag pre-release interpreters.
- (superseded by the entry above) `from transformers import ...` inside the smolagents interpreter failed on the node with torch 2.14.1+cu126 and
  2.15+cu132 alike (`scripts/smoke_cuda.py --interpreter`), but passes on the dev machine with torch 2.15+cpu. Raise site:
  `torch/_dynamo/decorators.py::substitute_in_graph` while `torch/_dynamo/polyfills/sys.py` registers `sys.intern`:
  `id(sys.intern)` is already in `VariableBuilder._id_dispatch()`, i.e. dynamo is being initialised a second time or
  under a second module identity while smolagents' import walker (`local_python_executor.py` safe-module copy) pulls in
  transformers' lazy submodules. Experiments are unaffected (AI-Scientist runs generated code with `multiprocessing` +
  `exec`, not the interpreter) and ML imports in the interpreter are opt-in, so this is a known gap, not a blocker.
- **First full run on the V100 (2026-12-07, task "ways to improve accuracy of rag application")** ran 7 manager steps
  and returned a paragraph: the manager never called a worker. It wrote RAG code itself (langchain import refused,
  then `from transformers import ...` crashed with torch._dynamo "Duplicate dispatch rule for <built-in function
  intern>" on the node's torch build, which does not reproduce with torch 2.15 locally), fell back to a toy BM25 and
  called `final_answer`. Fixes: operating rules at the top of the manager prompt (coordinator only, first action =
  `ideation_agent`, `final_answer` only with a reviewed PDF), user tasks framed as a research project by the launcher,
  the manager's interpreter limited to file/JSON/YAML modules, and heavy ML imports for all agents made opt-in
  (`FREEPHDLABOR_AGENT_ML_IMPORTS=1`).
- **Docker agent executor is a dead end with smolagents 1.26 for this tool set** (first real V100 run, 2026-12-07):
  the remote executor serialises every tool's source into the kernel (`send_tools` -> `validate_tool_attributes`)
  and runs tools *there*. Tools with required `__init__` args (`working_dir`) fail validation (`SeeFile` crashed the
  manager's first step), and host-side tools (LaTeX, VLM client, `RunExperimentTool` subprocess) could not run in the
  kernel anyway. Decision: `executor: local` for all profiles; `BaseResearchAgent` falls back to local with a warning
  when docker is requested for an agent with non-remote-safe tools. Sandboxing moves to the experiment subprocess
  (Phase 1 remainder), which is where generated ML code actually runs.
- smolagents' `DockerExecutor` publishes the kernel on a fixed host port (8888): first panel run on the V100 failed
  against SearXNG, and six workers would have clashed with each other → `make_docker_workspace_executor` now allocates
  a free localhost port per executor (`FREEPHDLABOR_KERNEL_PORT_BASE` pins a range).
- Upstream imports pull heavy optional deps at module import (crawl4ai, fasttext, camel, vllm); vllm/fasttext are not
  installable on Windows and are now guarded or unused.
- **smolagents' 30 s per-code-block time limit killed every delegation** (third V100 run, 2026-12-07, after the manager
  started delegating correctly). `LocalPythonExecutor` defaults `timeout_seconds=30`; a manager block that calls
  `ideation_agent(...)` runs for minutes, so it was aborted with `ExecutionTimeoutError` while the agent kept running
  in a background thread, the manager retried, and the ideation agent ended up running six times in parallel before
  the manager gave up ("all agent steps exceeded 30s limit"). `WorkspacePythonExecutor` now passes no limit
  (`FREEPHDLABOR_EXEC_TIMEOUT=<s>` sets one); manager rule 6 = one agent call per code block.
- **Idea tools returned `{"error": "string indices must be integers"}` on every call with Ollama models**:
  `GenerateIdeaTool`, `RefineIdeaTool`, novelty, standardisation, LaTeX generator/reflection and the plot interpreter
  built `ChatMessage(content="<str>")`; smolagents flattens messages to text for `ollama_chat/*` and reads
  `content[0]["text"]`. All tools now use `toolkits.model_utils.chat_message()` (list content); a test greps for
  regressions. The same run also showed the VLM tool rejecting bare filenames from a directory listing and being
  handed a directory: it now resolves unique basenames anywhere in the workspace and expands directories.
- Fourth run (topic "what causes pneumonia"): the ideation agent put web_search, arXiv, GenerateIdeaTool and
  `final_answer` in ONE code block, so its answer was written before any result existed. Ideation now has operating
  rules like the manager's: one tool per block, never `final_answer` next to a tool call, the idea is the tool's JSON,
  save it to `working_idea.json` before answering, and turn a plain question into one RunExperimentTool experiment.
- Steps tab showed "12 steps · 1 agent", every step as manager_agent, step numbers restarting (2026-12-09): all seven
  agents share `workspace/memory_backup/full_conversation_backup.jsonl` and the entries carried no agent name, so the
  reader attributed everything to the manager; a resume restarts numbering. Backup entries now carry `agent` and `pid`;
  for older files the reader infers the agent from the model-call log (first call inside the step's time span). New
  `/api/runs/{id}/activity`: steps with session/parent/delegations/tools, per-agent totals, and the step in progress
  reconstructed from the manager's latest model call (steps are only written when they finish). Steps tab rebuilt as a
  timeline: live header, agent cards, sessions, worker steps nested under the delegating manager step.
- Panel redesign (2026-12-09, user request: no dark theme, professional, self-explanatory): light neutral theme with one
  accent; pages renamed (Research runs, Models & profiles, System health) and tabs renamed (Live log, Agent timeline,
  Model calls, Agent messages, Files, Intervene), each with a one-line explanation; status pills spelled out (CLI run,
  Ended...); run page gained a six-stage pipeline strip (done / working now / not started from activity + outputs) and
  the Outputs box marks ✓ ready / ○ not yet with the stage that produces each file; New-run dialog explains what a good
  task looks like and hides rarely used options under "Advanced"; Overview has a "How a research run works" card.
- Fifth run (2026-12-09, topic still "what causes pneumonia"): five defects, all fixed with tests in
  `tests/test_fifth_run_fixes.py`. (1) `create_file_with_content` did not create parent folders, so
  `paper_workspace/x` failed with FileNotFoundError and the manager re-ran the same block four times (the "loop").
  (2) The AI-Scientist runner died on `import black` (now in the `experiments` extra). (3) The experimentation agent
  passed `str(dict)` to IdeaStandardizationTool, which returned a `conversion_failed` placeholder that RunExperimentTool
  launched anyway; the tool now accepts Python literals and the runner refuses the placeholder. (4) LiteLLM's 600 s read
  timeout aborted resource_preparation_agent twice: qwen3:32b runs at ~5 tok/s on the node and its thinking phase alone
  exceeded it. Model factory now sets `timeout` (default 1800 s) and maps a profile key `think: false` to Ollama's
  no-think mode; v100-ollama uses both. (5) SearXNG answered 403 (JSON format disabled in the recreated settings file);
  the error now says how to fix it. Prompts: manager rules 7-8 (never re-run a failed block, three failures -> honest
  final answer, never replace a specialist's output with own files); shared WORKER_OPERATING_RULES prepended to all
  five workers (one dependent tool call per block, no final_answer next to a tool, errors are not data, JSON strings).
- Sixth run (2026-12-09, "what causes pneumonia", 142 writeup steps, no final answer): the pipeline ran ideation ->
  experimentation -> resource prep -> writeup with NO results. Ideation proposed a mouse infection study (not runnable);
  the runner died on `import pypdf` anyway; the manager still went on to resource prep and writeup. Writeup then looped:
  25 steps indexing a JSON *string* (`result["content_quality"]`, same TypeError each time), 40 steps of compile ->
  "fix" -> compile replacing the text `\u03b1` instead of the character α, and the verifier reporting "0 chars, add
  missing abstract" because final_paper.tex is a skeleton of `\input{}` lines. Fixes, tests in
  `tests/test_sixth_run_fixes.py`: (1) `agents/loop_guard.py`, a step callback on every agent: same block failing 3x in
  a row, or the same block 4x in 10 steps, ends the run through smolagents' max-steps path so the worker still writes a
  final answer and the manager gets an honest report; known dead-end errors get a one-line hint on first occurrence.
  (2) LaTeXContentVerificationTool inlines `\input`/`\include` files (relative to the main file) before measuring and
  lists missing section files. (3) LaTeXCompilerTool replaces unsupported Unicode (Greek letters, dashes, curly quotes,
  math symbols) with LaTeX macros and comments out `\includegraphics` of files that do not exist, across all input
  files, before compiling. (4) IdeaStandardizationTool and `create_file_with_content` unwrap double-encoded JSON
  (ideation ran json.dumps on a JSON string, so working_idea.json held a quoted blob). (5) `create_file_with_content`
  refuses directory names (`paper_workspace` had been created as an empty FILE: NotADirectoryError thereafter) and .bib
  content that is raw JSON or one character per line (references.bib had 16,000 one-char lines). (6) `experiments`
  extra adds pypdf, pymupdf4llm, tiktoken. (7) Prompts: ideation rule 6 COMPUTATIONAL ONLY (reframe medical questions
  as public-dataset tasks; reject labs/animals/patients); manager rule 9 NO PAPER WITHOUT RESULTS (infeasible
  experiment -> one more ideation with constraints, else honest final answer); worker rules 6-7 (loop guard, tool
  results are JSON strings, directories are not files); resource prep template path comes from
  `FREEPHDLABOR_LATEX_TEMPLATES` (exported by the launcher) instead of the upstream authors' cluster path.
 (PDF download, LaTeX, idea, experiment results, reviews) that ignores
  downloaded literature; the Files tab accepts `?open=<path>`.

Hardware confirmed 2026-12-04 from the server's `nvidia-smi`: 8× Tesla V100-SXM2-32GB on the compute node; cards 2–3
busy with other jobs, cards 4–7 free (128 GB). Compose/profiles/docs now default to GPUs 4–7 (vLLM TP=2 on 4,5; vision
on 6; Ollama on 7 or 4–7). Server apt lacks `python3.12-venv`; docs give a no-root `uv` path and `requires-python` is
now `>=3.10`.

Web control panel added (`ui/`, `docs/CONTROL_PANEL.md`): FastAPI backend + static frontend; start/stop/resume runs,
live console (SSE), per-agent steps, LLM-call accounting, workspace file viewer, human-in-the-loop instructions
over the launcher's TCP port, per-role model editor with endpoint model lists and open-only validation, smoke test,
GPU/host telemetry. Launcher gained `--workspace`; `WorkspacePythonExecutor` drops uninstalled authorized imports.

Next (Phase 1 remainder)
- Wrap `RunExperimentTool`'s subprocess in a GPU container (`toolkits/sandbox/docker_runner.py`).
- First real run on the V100 server with `v100-ollama`, then egress audit.

### Seventh run (2026-12-16, task "label smoothing on CIFAR-10", stalled 1.5 h in the experiment runner)

Cause: every AI-Scientist-v2 draft imported `torchvision`, which was not in the node venv. The runner's
"Installed Packages" prompt (inherited from AIDE) was a fixed list that named torchvision and said "all packages are
already installed!", the tree search treated the `ModuleNotFoundError` as a code bug and re-drafted ten times
(10 to 20 min per step at 5 tok/s), and the experimentation agent's interpreter blocks subprocess/os.system, so no
agent could have installed anything even if it had understood the error.

Fixes
1. **Truthful environment manifest** (`freephdlabor/toolkits/experiment_env.py`, runner shim
   `ai_scientist/treesearch/env_manifest.py`): the prompt now lists what the interpreter really has and what is
   missing, and tells the model it cannot install packages.
2. **Preflight in `RunExperimentTool`**: packages the idea names (torchvision, timm, transformers, ...) plus
   torch/numpy/matplotlib are import-checked before launch; missing -> `status: preflight_failed` in seconds.
   `FREEPHDLABOR_SKIP_PREFLIGHT=1` bypasses it.
3. **Environment-error classification in the tree search**: when >= 2 nodes failed on the same missing module and
   none succeeded, the step writes `environment_failure.json` (path from `FREEPHDLABOR_ENV_FAILURE_FILE`) and raises
   `EnvironmentFailure`; the runner exits cleanly and the tool returns `status: environment_failure`.
4. **`install_package` tool** for the experimentation agent: allow-list from the profile's
   `experiment_env.installable_packages`, torch-family packages from `experiment_env.torch_index_url` with torch pinned
   to the installed version, `uv pip` when available, logged to `experimentation_agent/package_installs.jsonl`,
   refuses everything else. Prompt rule: install once per missing package, re-run once, otherwise report.
5. `torchvision` added to the `experiments` extra and to the V100 install lines.
Tests: `tests/test_seventh_run_fixes.py`.

### Eighth run (2026-12-16 14:05, same CIFAR-10 task, ended honestly after 4 failed launches)

Cause: my seventh-run shim imported `freephdlabor.toolkits.experiment_env` through the package, and
`freephdlabor/toolkits/__init__.py` imports the whole agent tree, which is circular inside the runner subprocess
(`cannot import name 'GenerateIdeaTool' from partially initialized module`). The local test had already imported
the package, so it passed. The tool's failure JSON only said "check terminal output above", which the agent cannot
read, so it relaunched three more times before the manager gave up (correctly, under rule 9).

Fixes
1. `env_manifest.py` loads `experiment_env.py` by file path (`importlib.util.spec_from_file_location`); nothing from
   the `freephdlabor` package is imported in the runner. A test imports the shim in a fresh `python -I` interpreter
   from outside the repo and asserts `freephdlabor` and `smolagents` are absent from `sys.modules`.
2. `RunExperimentTool` runs the launcher with `Popen`, tees stderr to the console and keeps the last 200 lines; a
   non-zero exit returns the last error line, the stderr tail and a "do not re-run" recommendation.
Also seen: ideation spent 42 min in one VLM PDF-analysis step (9 questions on one paper); the experimentation agent
chained standardise + run + list + run again + a test script in one code block despite rule 6.
3. `log_summarization.py` built its LLM client at import time with a `gpt-4o` fallback, so importing the runner
   without the profile's env vars demanded `OPENAI_API_KEY` (seen in the post-fix import check on the node). The
   client is now created on first use from `RUN_EXPERIMENT_REPORT_MODEL`, with a clear error and no proprietary
   fallback.

### Ninth run (2026-12-17 14:07, same CIFAR-10 task, no results after 3 h)

The runner started for the first time since the sixth run, and failed inside the tree search. Launch 1 (CIFAR-10)
crashed after 2 s. Launch 2 made 6 attempts in 90 min: four executed text such as `.org` / `igo` as code, one used
the short dataset id `imdb`, one died on a missing `isatty`. No GPU work was done.

Causes and fixes
1. **Workers shared one HTTP connection.** The parent makes a model call, then forks; both workers inherited its open
   socket and wrote into it together. Ollama parsed one worker's `POST ...` as the other's JSON body (HTTP 400
   `invalid character 'P'`; same message reproduced locally). `backend_local.py` now keeps one client per process.
2. **System-only prompts.** The runner sends almost every prompt as a system message with no user message. Ollama's
   qwen3-coder renderer (`model/renderers/qwen3coder.go`) opens the assistant turn only after a non-system message, so
   the model continued an unfinished conversation. Such prompts now go out as the user turn.
3. **One worker error ended the run.** openai's status errors cannot be unpickled, which broke the process pool and
   hid the message. Workers raise a plain-text `WorkerError`; one failure skips that attempt, three steps in which
   every worker fails stop the run.
4. **Slow verdicts.** On `/v1` Ollama thinks by default and the openai client times out at 600 s, so the profile's
   `think: false` / `timeout: 1800` did not reach the runner. Both are exported now (`RUN_EXPERIMENT_THINK`,
   `RUN_EXPERIMENT_TIMEOUT`). Best-node selection and the progress summary skip the LLM when every attempt failed
   (about 10 min per step), and summaries are cached per journal state.
5. **Script environment**: stdout has the stream attributes libraries probe; the prompt lists full Hub dataset ids and
   is also given to the debug step; text that is not a fenced script is never executed.
6. **GPUs**: experiments started at card 0 (the other team's Ollama). `run_experiment_tool.gpu_ids` limits them to
   4-7, most free memory first.
7. **Reporting**: zero working attempts is `no_working_experiment`, no longer `success`; a runner crash is labelled
   `runner_crash`. Manager rules 9-10: no new idea after a runner fault, and never replace the user's dataset/model
   (this run switched CIFAR-10 to BERT on MRPC).
8. **Paper reading**: one PDF cost 52 min because all 105 embedded thumbnails went to the VLM. Reading uses at most 4
   large distinct figures (`FREEPHDLABOR_VLM_MAX_FIGURES`); a folder or wildcard returns a text overview.
Not fixed here: SearXNG returned 403, so the running instance does not have the JSON format enabled (runbook section 2).
Tests: `tests/test_ninth_run_fixes.py`.

### Tenth run (2026-12-17 17:33, same task, partial log)

The manager delegated only the first sentence of the task, despite rule 10: epsilon values, seeds, epochs, subset and
`end_stage=1` did not reach the ideation agent. A second gap was found in the code: in stage 1 the code writer sees
only the idea's title, abstract and hypothesis, not its `Experiments` field.

The user's words no longer depend on a model copying them (`freephdlabor/user_task.py`):
1. The launcher saves the task in `<workspace>/.user_task.json`; a resumed run keeps the original and adds the new text.
2. The ideation and experimentation agents get it attached to every delegation.
3. `RunExperimentTool` adds it to the idea as `User Requirements`, which the runner puts in every code-writing prompt.
4. An `end_stage=N` in the task overrides the agent's argument; contradictory values are ignored.
Instructions sent from the panel during a run are not recorded; they still reach only the agent that reads them.
Tests: `tests/test_user_task_passthrough.py`.

### Eleventh run (2026-12-18 10:40, label-smoothing task with explicit settings)

The settings reached the agents and the code writer, and `end_stage=1` was applied. Both launches trained all 8
models (best attempt: 64.8-67.2 % accuracy, ECE 0.014-0.121), and both were reported as failures. Causes:

1. `NameError: name 'client' is not defined` in `log_summarization.annotate_history`, a leftover of commit ebde522.
   The line runs only for an attempt that has a parent, so no earlier run reached it. The runner exited with code 1
   after the experiments had finished.
2. Behind it: with `end_stage=1` the runner wrote `null` to `research_summary.json`, which the tool cannot read, and
   the final-figures step then failed on the same files and asked a proprietary default model for the script.
3. The plot analysis failed on every image message (`list + str` in the JSON fallback), so the best attempt was
   never marked as good and the seed runs were made from a worse one.
4. Seed aggregation indexed a third seed; the config runs two.
5. One experiment process died after 45 minutes: it had inherited `DISPLAY` from `ssh -X`.
6. After the crash the experimentation agent launched the same idea again (two more hours) and wrote "the
   experiment failed" in the same code block, before that launch had started.
7. The best attempt was chosen by a model call on every request, and the choice changed between calls.

Changes:
- Report: the plan history uses the report client and can no longer stop the report. Each stage summary is built
  from the journal (`stage_record`: best attempt, its seed runs, last 4000 characters of its output); the model's
  prose is added when it answers. `write_summaries` always writes the four files; a run that ends early gets the
  last stage's record as `research_summary.json`. Report requests are retried three times, not without limit.
- Final figures: runs with the report model, two reflection rounds, cannot fail the run; `figures/` is filled with
  the best attempt's own plots when the script draws nothing.
- Invented figures: in the check with a real model, `qwen3:4b-instruct` wrote a figures script with 9 plots for a
  run that had recorded one accuracy curve: accuracies typed into the script ("realistic values"), `linspace` loss
  curves, a ROC curve from random numbers. This step had never been reached on the node. `invented_data` now
  refuses such a script before it runs (random data, result numbers written as literals, generated curves, no file
  read) and tells the model why; the prompt no longer allows copying numbers into the script. The check is strict:
  a script refused by mistake only means that the experiment's own plots are used.
- Runner: image messages in the JSON fallback, any number of seeds, `MPLBACKEND=Agg` and no `DISPLAY` for
  experiment code, best attempt chosen once per set of candidates and never among seed runs, 60 s instead of 10 s
  for an experiment process to start.
- Tool: a launch of an idea that already ran to an end returns the earlier result. The success result is compact
  (numbers, script output, seed runs, absolute paths) instead of whole summaries. A crash after working attempts
  says that their results are on disk.
- Agent: a `final_answer` in the same step as `RunExperimentTool` is rejected, so the result is read first.
- Code-writer hint for HuggingFace image datasets (the second launch failed three drafts on `'img'` handling).

Tests: `tests/test_eleventh_run_fixes.py`, and `tests/test_runner_end_to_end.py`, which starts the real runner
through the tool against a scripted model server (`tests/scripted_model_server.py`) and follows one experiment from
draft to tool result, once with a report model that refuses every request. Against commit 40602e7 that test fails
with the run's `NameError`. The report, the best-attempt choice and the figures script were also run with a real
local model (Ollama `qwen3:4b-instruct`, CPU: 7 minutes for the report, 25 for the figures script). Both heavy
tests need the runner's packages (`black`, `pypdf`, `torch`, `matplotlib`) and are skipped without them; on Windows
they also need a short folder in `FREEPHDLABOR_E2E_DIR`, because the runner's result paths exceed 260 characters
under pytest's temporary folder.

Not changed: GPUs 4-7 were almost full during the run (117 MB free on one card, out-of-memory warnings). Checked
after the run with `nvidia-smi` and `ps`: four `/usr/bin/python3` processes owned by root, started at 10:04 (35
minutes before the run), hold about 26.8 GB on each of these cards; the private Ollama holds under 5 GB per card.
They are not ours. Before a run, check that cards 4-7 are free (runbook step 0). A seed run repeats a script that
already loops over the task's seeds (about 25 minutes extra in this run).

### Twelfth run (2026-12-18 15:59, same task; the experiment worked, no paper was written)

Run `freephdlabor_20261218_155915`. The experiment stage worked end to end for the first time on the node: one
launch, 8 trainings (4 smoothing values, 2 seeds), a compact result, an honest report (accuracy 0.54 to 0.62, ECE
0.021 to 0.144). Everything after it failed, and the manager's final answer said that the required files are
missing. Five faults, in the order they happened:

1. The experimentation agent's answer named two plot files and no folder, so the manager did not know where the
   results were.
2. The manager's instructions told it, in two places, to pass `experiment_results_dir` to the resource preparation
   agent. It typed `experiment_results/`, which did not exist; that agent's instructions said to use the manager's
   path exactly.
3. The resource preparation agent wrote the whole job as one code block with `os.symlink` and `open` (its 400-line
   instructions showed exactly that). It left a dangling link, wrote no inventory and no bibliography, and its
   `final_answer` ("Successfully organized ... Verified the successful creation of all required files") stood in the
   same block as the work and was accepted.
4. The writeup agent could never finish: its answer check was defined as `(final_answer, memory)` and smolagents
   1.26 calls checks with `agent=...`, so every answer failed with "unexpected keyword argument 'agent'". It also
   looked for `final_paper.tex` in the workspace root, while the generator writes to `paper_workspace/`. The loop
   guard ended it at step 34.
5. The manager then called the reviewer and the proofreader on a paper that did not exist.

Changes:

- `freephdlabor/paper_workspace.py` (new): the part that needs no judgement is done by code. It finds the newest
  experiment whose `research_summary.json` has a best attempt, links it at `paper_workspace/experiment_data/`
  (repairs a dangling or wrong link, copies where links are not permitted), copies the LaTeX templates and writes
  `paper_workspace/structure_analysis.txt` from the files: key files, figures, metric, script output, seed runs,
  plot paths with the vision model's notes, directory tree. A path given by a model is checked and ignored if it
  does not exist. `ExperimentLinkerTool` uses it and needs no arguments.
- `BaseResearchAgent` has two hooks around a delegation: `before_delegation` (may prepare inputs, or answer
  "NOT STARTED: ..." to the manager without a model call) and `after_delegation` (may attach facts read from disk).
- Resource preparation agent: the workspace is prepared before the model starts and the task says so; what is left
  for the model is the bibliography. `citation_search_tool(..., bib_file="paper_workspace/references.bib")` appends
  the entries itself (no JSON parsing, no `open`). `final_answer` is refused while the link, the inventory or the
  bibliography file is missing. The report ends with a "PAPER WORKSPACE STATUS" block read from disk. Instructions
  rewritten: about 4,400 characters instead of about 19,400.
- Experimentation agent: the report ends with an "EXPERIMENT FILES" block (results folder, best script, plots,
  summaries) taken from the tool result.
- Writeup agent: answer check fixed, paper looked for in `paper_workspace/` first, the verification tool checks the
  PDF and the bibliography next to the `.tex` it verifies. Before it starts, the paper workspace is prepared again
  (harmless if it exists); without a finished experiment it answers "NOT STARTED".
- Reviewer and proofreader answer "NOT STARTED" when there is no `final_paper.tex` / `.pdf`.
- Manager: rule 11 (paths come from reports, never typed; "NOT STARTED" means do what the report says and do not
  call the next stage), and the two passages that asked for `experiment_results_dir` are gone.

- Citation search (found in the trial below): the arXiv query was sent as `all:label smoothing`, newest first.
  arXiv reads that as "label OR smoothing", so the answer was that day's submissions: 5 of 7 bibliography entries
  were unrelated papers (video models, text embeddings), and the model called them relevant. The query is now
  `all:label AND all:smoothing`, most relevant first. Citation keys are ASCII (`muller2019`, not `müller2019`), a
  second paper with the same author and year gets `...b` instead of being dropped, and the status block lists every
  entry's title so that relevance can be judged by the reader.

Tests: `tests/test_twelfth_run_fixes.py` (finding and linking, the inventory, the tools, and the agents with a stub
model that replays the run's own code blocks: the false "success" is refused, the real paths are attached, the
later stages do not start). The dangling-link test needs permission to create symbolic links and is skipped on the
Windows laptop; it runs on the node.

Trial with a real model (laptop, Ollama `qwen3:4b-instruct`, CPU, the manager's call from the run including the
invented path): 3 steps, 32 minutes, link, inventory and bibliography present, results quoted as printed (ECE
0.0209 and 0.0251 for epsilon 0.1). The model still put several tool calls into one block. After the search fix the
same topics return "Does label smoothing mitigate label noise?", "CIFAR-10-Warehouse", "Understanding Model
Calibration ... (ECE)" and similar (checked against arXiv directly; the agent was not run a second time). The
writeup, reviewer and proofreading agents were not run with a real model.

Not changed: the agents' permitted imports (`os`, `shutil`, `subprocess`), the Semantic Scholar rate limit (no
key; every request was refused in the run and in the trial's second check, arXiv answered).

### Thirteenth run (2026-12-21 12:06, same task; results and paper workspace worked, the paper did not compile)

Run `freephdlabor_20261221_120610`, partial log up to the end of the writeup agent. The twelfth-run fixes held:
the experiment report carried the real paths, the resource preparation agent finished in one step ("Missing:
nothing"), the writeup agent started with real inputs and wrote all sections in 22 minutes. Then 13 steps and 35
minutes of failed compilations, ended by the loop guard at step 15.

1. Template: the generated `final_paper.tex` defined `\theHalgorithm` after `icml2024` had loaded the algorithm
   packages. By then the command exists (most likely hyperref defines it when the `algorithm` counter is
   created; not verified), so the later `\newcommand` stops pdflatex with "Command \theHalgorithm already
   defined". The official example has the line after hyperref and before `icml2024`. Every paper this fork generated had the fault; no run had reached a
   compilation before.
2. The agent's repairs made it worse: it blanked line 1 of `final_paper.tex` (`\documentclass`) several times and a
   line of `icml2024.sty`.
3. The agent answered four times, correctly, that the compilation fails with `\theHalgorithm`. Each answer was
   refused because there was no valid PDF, so it went back to recompiling.
4. pdflatex leaves a PDF behind when it stops on errors. That file was validated as the paper ("critical issues,
   no specific details") and would have let the reviewer start.

Changes:

- `latex_generator_tool.py`: the definition is `\providecommand`, placed as in the official example; the algorithm
  packages are no longer loaded a second time; `\bibliographystyle{icml2024}` instead of `plain` when the ICML
  style is used (natbib in author-year mode stops on a numeric style).
- `latex_compiler_tool.py`: records the outcome of the last call (`last_result`); after a failed compilation the
  leftover PDF is moved to `final_paper.failed_compile.pdf`, so `final_paper.pdf` exists only after a success.
- Writeup agent: the answer check is bounded. The first two answers that fail it are refused with the reason; the
  third is accepted. The report ends with a "PAPER STATUS" block written by code (source, result of the last
  compilation with its first errors, PDF, quality checks, verdict), so an accepted answer cannot pass a failed
  paper off as finished.
- Reviewer and proofreader need a compiled `final_paper.pdf`.
- Manager rule 12: the paper exists only if the status block says "PAPER READY"; after "NO COMPILED PAPER" no
  review stages, the writeup agent at most once more, then an honest final answer.

Tests: `tests/test_thirteenth_run_fixes.py`. `test_generated_paper_compiles` generates the main document, adds
small sections with an algorithm, a table and a citation, and runs pdflatex and bibtex; it needs a TeX
installation, so it is skipped on the laptop and must be run on the node before the next run.

Seen in the same log, not changed: the resource preparation agent's own sentences gave wrong numbers ("93.2%
accuracy, ECE 0.12, 21 entries"; the status block said 12 entries, the experiment 0.67 to 0.70 and 0.012 to
0.192), and about half of the 12 bibliography entries are off topic because the model searched generic topics
("neural network training", "classification accuracy") that its instructions tell it not to use. A failed
compilation returns the whole pdflatex log to the agent (25,000 to 30,000 input tokens per step).

### Thirteenth run, second pass over the log (2026-12-21)

The same log read again after the compilation fix, for what would spoil the next run. Three findings changed
code; the rest is listed at the end.

1. The paper was not written from the experiment. The writeup agent passed `latex_generator_tool` two to four
   qualitative sentences per section, and the tool showed its model nothing else: no table of results, no
   script, no figures (it scanned `paper_workspace/figures`, which nothing creates; the plots are in
   `paper_workspace/experiment_data/figures`), and no citation keys (`references.bib` was read once, in the
   tool's constructor, an hour before the file existed). From that it wrote a 4,200-character methods and a
   3,000-character results section. All citations in the first compilation were undefined (`he2016deep`,
   `guo2017calibration`, ...). The checker that decides "PAPER READY" was wrong in the other direction: it looked
   for `\title` (the template uses `\icmltitle`), resolved figures and `references.bib` from the workspace root
   instead of the folder of `final_paper.tex`, demanded three figures and 15,000 characters whatever the
   experiment produced, and did not recognise a "Methodology" heading. A correct paper could not pass it.
2. Prompts reached the context limit: 32,126, 31,825 and 32,270 tokens of 32,768 in the writeup agent, 32,587 in
   the experimentation agent, with 6,144 tokens reserved for the answer. The monitor estimated about 24,000 and
   never compacted: it did not count the system prompt (a constant 3,500 stood in for about 8,600), did not
   count the step that had just ended (callbacks run before the step is added to memory), and divided
   characters by 4. Each failed compilation returned pdflatex's complete output.
3. The resource agent called its six searches and `final_answer` in one code block, so the answer ("21 entries,
   93.2% accuracy, ECE 0.12") was typed before any search ran. Worker rule 2 forbids this in words; only the
   experimentation agent had a check in code.

Changes:

- `paper_workspace.py`: `paper_facts` reads what the experiment produced (the script's printed output, the
  script, the parsed metric, the outputs of the repeated runs, the figures with paths relative to
  `paper_workspace/`, the idea and its title). `unsupported_numbers` lists the decimal numbers and percentages
  of a text that are not in that material (rounding and percent form allowed; the model's own arithmetic is
  not). `clean_citations` removes keys that are not in `references.bib`. `paper_number_check` runs the number
  check over the finished sections.
- `latex_generator_tool.py`: each section is written from that material; the agent's `content_description`
  says what to argue and is not a source of numbers. A text with numbers the experiment did not produce is
  written once more with those numbers named; what remains is returned to the agent as
  `numbers_not_in_experiment_output`. Code, not the model, guarantees: only existing figures, every figure of
  the experiment in the results section, only keys of `references.bib`, section labels `sec:<name>`, no
  preamble inside a section, no repeated sentences. `references.bib` is read at every call. Section names are
  normalised ("Methodology" is saved as `methods.tex`) and `final_paper.tex` includes the sections that exist. The title falls back to the idea's title
  instead of "Research Paper Title". The prompt is one page instead of five.
- `latex_content_verification_tool.py`: finds `\icmltitle`; figures and `references.bib` are resolved from the
  folder of the .tex file; the figures required are the experiment's own, at most three; the length required
  is 6,000 characters (`MIN_CONTENT_CHARS`, was 15,000); "Methodology" and "Experimental Setup" count as the
  methods section.
- Writeup agent: instructions rewritten (3,700 characters, were 12,400) around the new tool. The "PAPER STATUS"
  block lists numbers in the paper that are not in the experiment's output and qualifies the verdict.
- `context_compaction.py`: the estimate is the larger of (a) system prompt + memory + the step that just ended
  at 3.4 characters per token and (b) the prompt size the model reported for that step plus what the step
  added. The threshold also leaves room for the answer and one more step: 32,768 - 6,144 - 3,000 = 23,624.
- `latex_compiler_tool.py`: the agent gets the errors, the lines around the first one and where to fix it
  (under 4,000 characters); the complete output goes to `final_paper.compile_log.txt`.
- `base_research_agent.py`: `final_answer_alone`, a final-answer check for every agent. An answer whose text
  is typed in the same code block as tool or agent calls is refused, and the agent is told that the calls ran
  and to answer in the next block. Handing a result on (`final_answer(report)`) is allowed.

Tests: `tests/test_thirteenth_run_review.py`.

Tried with a real model on the laptop (qwen3:4b-instruct on CPU, the run's real table of 8 runs, results and
methods sections, twice). Results section: all 8 runs and the 4 means copied digit for digit into a booktabs
table, the trend stated with the printed means, the figure added by code, no number outside the experiment's
output (one of the two attempts needed the second, corrective call). Two faults of the small model led to two
more guards:

- It wrote that its result was "consistent with the findings in" a paper of which it knows the title. The
  prompt now says so: cite for the topic, never state what a cited paper found.
- In the methods section it wrote eight correct sentences and then looped until its token limit, once with
  the same three sentences 25 times, once with sixty sentences beginning "The script does not include any
  analysis of". `drop_repeated_sentences` removes sentences that occurred before or whose first six words
  already began two earlier sentences, and the fragment the token limit cut off (7,280 characters became
  2,272). The prompt gives each section a length and says not to list what the script does not do.

Not tried: the writeup agent as a whole with a real model, the node's models, and any compilation (no TeX on
the laptop).

Seen, not changed:

- Runner: the feedback model judged a working attempt a bug by reading accuracy 0.58 to 0.63 as percent; the
  metric parser reports the best seed per epsilon; the separate plotting code failed inside try/except (the
  plots came from the training script); the figures script was refused three times by the `invented_data`
  guard before the fallback copied the plots; the final summary took 21 of 90 minutes.
- One experiment GPU had 52 MB free at 12:30:21 (out-of-memory warnings, the script finished). The log does
  not show what held the memory.
- Bibliography: half of the 12 entries are off topic (generic search topics); Semantic Scholar refused all six
  requests.
- `latex_reflection_tool` still reads `references.bib` in its constructor and rewrites sections without the
  experiment's material; it is optional in the new instructions and its output falls under the number check in
  the status block.

### Fourteenth run (2026-12-22, same task; no experiment was run)

First run on commit e7e56db. It ended after eleven minutes with "The project could not be completed as no
experiment results were produced". Ideation worked. The experimentation agent (qwen3-coder:30b) failed without
ever starting the runner:

1. Its first code block was `from IdeaStandardizationTool import IdeaStandardizationTool` followed by the tool
   calls. Tools are functions in the agent's Python, not modules, so the interpreter refused the import and
   nothing after it ran. The second block wrapped `from RunExperimentTool import RunExperimentTool` in
   try/except, printed the refusal and went on to write a report. The model concluded that "import restrictions
   on specialized tools" made the experiment impossible, and even tried `from final_answer import final_answer`.
2. After eight steps it answered "Experiment analysis complete. The experiment design is sound". No check
   refused it: `RunExperimentTool` had never been called.
3. The manager received that text without any sign that nothing had been tried. It did not retry; it called
   the four later agents one after another, each of which answered "NOT STARTED" without a model call, and
   then gave an honest final answer. The guards of runs 12 and 13 held; nothing was invented.

Nothing in the thirteenth-run changes caused this; the code model had not written such an import in earlier
runs. One side effect of those changes showed: the context estimate by characters was about 24% above the size
the model reported (22,627 estimated, 18,286 sent), so the experimentation agent compacted twice, early.

Changes:

- `workspace_executor.py`: `drop_tool_imports`. An `import` of one of the agent's tools or agents is replaced
  by a printed note ("... is a tool that already exists; tools are never imported; call it directly") and the
  rest of the block runs. Other imports are untouched; in `import json, RunExperimentTool` only the tool is
  taken out. Local executor only (the Docker executor is not used on the node).
- Experimentation agent: `experiment_was_run`, a final-answer check. An answer in a delegation in which
  `RunExperimentTool` was not called is refused twice, with the three lines to write; the third is accepted.
  Not applied when the workspace already holds a finished experiment (a question about existing results).
- Experimentation agent: a report without results ends with an "EXPERIMENT STATUS" block written by code:
  either "RunExperimentTool was never called: NO EXPERIMENT WAS RUN, call experimentation_agent once more", or
  how often the tool was called and the last failure. `RunExperimentTool` counts its calls and keeps the last
  failure for this.
- Worker rule 8: tools are functions, never imported. Manager rule 9: an experiment finished only if the
  report ends with "EXPERIMENT FILES"; after "never called", one retry.
- `context_compaction.py`: the prompt size the model reported is used when there is one; the count by
  characters only otherwise.

Tests: `tests/test_fourteenth_run_fixes.py` replays the run's first code block (it now runs the tool) and its
final answer (refused, then reported as "no experiment was run"). Not tried with a real model.

Seen, not changed: the manager called writeup_agent, reviewer_agent and proofreading_agent although each
"NOT STARTED" answer told it not to (about two and a half minutes of its own model calls, no other cost).

### Fifteenth run (2026-12-23 11:31, same task; experiment and paper worked, log read while the write-up was ending)

First run on commit 0379bdf, and the first with Phoenix tracing on (registered with the API key; no export
failures in the log). After 2 h 18 min: ideation 18 min, experiment 82 min (3 working attempts of 7, all 8
runs trained), resources 12 min, write-up 24 min so far. The fourteenth-run fixes held: the experimentation
agent called `RunExperimentTool` in its first step. The paper compiled at the first attempt, which is the first
time the template and the section layout of run 13 were seen working on the node.

Means reported by the script (accuracy / ECE): epsilon 0.0 0.6062 / 0.0794, 0.05 0.6103 / 0.0444,
0.1 0.6002 / 0.0204, 0.2 0.5805 / 0.0517. The agent's answer quoted them correctly.

What went wrong:

1. The write-up agent's answer was refused with "No specific issues identified, but PDF marked as not
   publication-ready". The closing check read `overall_assessment.publication_ready` from the PDF checker;
   the checker (`_analyze_pdf_comprehensively`) never returned that field. No compiled paper could pass, and
   after two refusals every write-up would be reported to the manager as failed. No earlier run had reached
   this check with a compiled paper, and no test called it.
2. The content check would have failed next: 4,559 characters counted against a floor of 6,000. The pattern
   `Discussion|Conclusion` stopped at the discussion, so the conclusion was never counted; text after an
   escaped percent sign (`60.6\%`) was dropped as a LaTeX comment, which is most of a paragraph written on one
   line. Its advice asked for a related-work section and "3-5 figures", which this pipeline does not make.
3. The bibliography has no paper on label smoothing. That search returned "found: 0, try a shorter or
   different query" because arXiv timed out and Semantic Scholar was rate-limited (as in every search of the
   run). The agent went on to the next topic. Each source was also asked for half the papers only, so a search
   for 4 gave 2. Of 13 entries most are off topic ("SGD optimizer" found plant-disease and brain-tumour papers).
4. The control panel showed Ideation "done · 0 steps", Experiments and Resources as not started, and
   "Experiment results: not yet". smolagents sets `agent_name` to the class name in its constructor, after
   `BaseResearchAgent` had set it, so step backups carried "WriteupAgent" and the panel, which looks for
   "writeup_agent", counted no steps for anyone. The results row looked for `experiment_results.json`; the
   runner writes `research_summary.json`.
5. One repeat run with another seed stopped with "CUDA error: out of memory" at 12:15: something else was
   using one of the cards 4-7. The best attempt and the other repeat were not affected.

Changes:

- Write-up agent: the closing check opens the PDF itself (PyMuPDF) and refuses one that cannot be opened. It
  then reads `publication_ready` and `blocking_issues`, which the checker now returns. A paper is refused
  only for what can be seen in the PDF: an image that is not there, a citation or reference printed as "?"
  ("[?]", "(?)", "??"). The checker's guesses (words such as "missing" or "unclear" in the VLM's answer, more
  than three question marks in the text) are printed as notes. A checker that cannot run (no VLM, an error
  inside it) is reported and does not fail the paper.
- Content check: the conclusion is a section of its own and is counted; an escaped percent sign is text; the
  floor is 4,000 characters (the six sections' lower word limits add up to about 6,000, so a paper written at
  those limits passed or failed by chance). No advice for a missing related-work section; the figure advice
  names the experiment's own figures and says not to create any.
- Citation search: a failed arXiv request is tried once more; arXiv is asked for the full number of papers
  and Semantic Scholar's answer takes its half when there is one; a search in which a source could not be
  reached returns `sources_not_reached`, and when nothing was found `search_failed: true` with the note "THE
  SEARCH DID NOT RUN ... call this tool once more with the same search_query". The resource agent's
  instructions say the same.
- `BaseResearchAgent` sets `agent_name` again after the smolagents constructor. The panel reads runs already
  on disk by turning class names into agent names (`agent_label`), and lists `research_summary.json` as the
  experiment's results (once: not the paper workspace's link to it).

Tests: `tests/test_fifteenth_run_fixes.py` (19). The closing check is run on real PDFs made with PyMuPDF, with
the VLM's answer scripted; the panel's step count is checked on a manager and a worker run with a scripted
model. Not tried with a real model or on the node.

Seen, not changed: Semantic Scholar refused every request, so the bibliography comes from arXiv alone, and the
topics the agent chooses ("SGD optimizer", "data augmentation") bring unrelated papers; the runner's figure
script was rejected twice for typed-in numbers before the fallback copied the experiment's own plot (as in
run 13); one experiment GPU was in use by another process.

### Sixteenth run (2026-12-23 14:10, same task; a compiled paper was refused for one "??", and the run would have ended without a review)

Run `freephdlabor_20261223_141059` on commit 6fcb892; the log ends in step 16 of the write-up. Until then:
ideation 11 min, experimentation 94 min (the tool call 88 min, all 8 runs trained), resource preparation
10 min with 24 bibliography entries, and the paper compiled at the first attempt of the write-up. For the
first time every stage up to the write-up's closing check worked at its first attempt.

Means of the selected attempt, which the paper's table uses (accuracy / ECE): epsilon 0.0 0.5596 / 0.0426,
0.05 0.5534 / 0.0556, 0.1 0.5673 / 0.0395, 0.2 0.5727 / 0.0697. A repetition with other seeds printed ECE
0.0504 / 0.0284 / 0.0389 / 0.0600, so the order of the ECE values is not stable between repetitions, and the
accuracies differ by less than the seeds do.

What went wrong:

1. One `\ref` in the paper had no label and printed as "??". The section writer was shown five plots and told
   it may refer to any of them; code put four into the paper (`MAX_FIGURES = 4`). pdflatex reports such a
   reference in `final_paper.log` and still succeeds, and nothing read that log or compared `\ref` with
   `\label`.
2. The closing check of the write-up found the mark by asking the vision model about every figure of the PDF:
   457 s and 541 s per check, after the agent's own call of the same tool (304 s, 20,000 characters into its
   context). It refused the paper twice with "Missing citation references detected (a citation or reference is
   printed as '?' in the PDF)": no page, no name, and the word "citation" for what was a figure reference. The
   agent looked for a citation.
3. After two refusals the next answer is accepted and reported as "A PDF EXISTS BUT DID NOT PASS THE QUALITY
   CHECKS", and the manager's rules of that commit treat that as a failed write-up: the project ends without
   review and proofreading. (Read from the code; the log ends before that point.)
4. The review and proofreading stages have never run on the node. Read now for the first time: their
   instructions made a vision-model pass over the whole PDF mandatory; nothing saved a review or read its
   score; nothing protected the compiled paper from an edit that does not compile; and the manager's inherited
   instructions demanded another round through write-up, experiment or idea for every review score below 6
   ("NEVER terminate with ReviewerAgent score < 6"), which a small experiment with a mixed result cannot reach.
5. The idea contradicted the settings the user had fixed (a three-layer CNN, other smoothing values, 100
   epochs with early stopping). The ideation agent passed `GenerateIdeaTool` the topic only. The experiment
   used the user's smoothing values and seeds and the idea's network.
6. The abstract says label smoothing "consistently reduces ECE ... with mean ECE decreasing from 0.0426 to
   0.0395 and 0.0697". Every number is in the experiment's output, so the number check passed.
7. `--resume` (the panel's Resume button) started fresh agents with the task "analyze the existing files":
   nothing told the manager which stage the earlier run had reached.

Looked up before changing anything (the user asked for alternatives): AI-Scientist's `perform_writeup.py` runs
the sections in a fixed order in code, checks cite keys, `\includegraphics` files and duplicate labels itself,
gives the model a bounded number of correction rounds and has a compile step that cannot raise; its
`perform_review.py` extracts the paper's text with PyMuPDF and gives it to the reviewer with a review form of
numbered scores. Denario's paper graph has a fixed order of nodes and a `fix_latex` node that tries three
times and then goes on. Anthropic's "Building effective agents" recommends a workflow with programmatic gates
where the steps are known beforehand. Taken from these: the order is checked by code where a stage ends,
attempts are bounded and the run goes on with what exists, a cosmetic defect never stops the pipeline, and the
last version that compiled is kept. Not built: replacing the manager agent by a fixed pipeline in code (see
the end of this entry).

Changes:

- References (`paper_workspace.py`, `latex_compiler_tool.py`). Before compiling, every `\ref` is compared with
  the labels of the document and every citation key with the bibliography: a spelling difference is corrected,
  anything else is replaced by words ("the figure") or removed, and the fix is listed in `fixes_applied`. After
  a successful compile the tool reads `final_paper.log`; what pdflatex still calls undefined (for example a key
  whose entry BibTeX rejected) is removed by name and the paper compiled once more; if that repair does not
  compile it is undone. What is left is returned as `undefined_references` / `undefined_citations`. A document
  without a bibliography gets a second pdflatex pass (with one pass every `\ref` printed as "??").
- Figures (`latex_generator_tool.py`). The writer is shown exactly the figures code inserts (up to six), each
  with its label, and is told not to write figure environments; figures a model writes anyway are removed.
- Direction claims. "falls from A to B and C" is compared with its own numbers when a section is written (one
  rewrite, then reported in the tool's result) and again on the finished paper.
- Write-up closing check (`writeup_agent.py`). No vision model: the check opens the PDF with PyMuPDF (under a
  second) and looks for "??" and "[?]" in its text. Such marks, unsupported numbers and contradicted claims
  are listed in the PAPER STATUS block with page and surrounding words and never refuse a paper that compiled.
  New verdict "PAPER COMPILED, WITH THE DEFECTS LISTED ABOVE ... call reviewer_agent next". The vision-model
  tool is no longer among this agent's tools.
- The last version that compiled is kept in `paper_workspace/.last_compiled/` (sources, PDF, log) after every
  successful compile and put back by code when an agent ends with a paper that no longer compiles. `list_dir`
  and `search_keyword` do not show hidden entries, so an agent does not find, and edit, the copy.
- Reviewer (`reviewer_agent.py`, instructions rewritten). The task carries the paper's text read from the PDF,
  what the experiment printed, the user's request and the defects code found. Read-only tools. The final
  answer must be the review (form: Summary, Strengths, Weaknesses, Questions, Limitations, Ethical concerns,
  Soundness, Presentation, Contribution, Overall 1-10, Confidence, Decision); a note about a review is refused
  twice at most. The wrapper smolagents puts around a delegated task asks every agent for a three-part
  report; the reviewer's wrapper asks for the review instead. Code saves it to
  `reviewer_agent/review_report.md` and appends a REVIEW STATUS block with the score and the next step.
- Proofreading (`proofreading_agent.py`, instructions rewritten). Code keeps the paper before the first edit,
  repairs "??"/"[?]" marks itself by compiling once, lists the files in reading order, compiles after the last
  edit if the agent did not, puts the paper back as it was if the edited one does not compile or if a file
  lost a fifth of its words or more, and writes `proofreading_agent/proofreading_report.md` with a
  PROOFREADING STATUS block.
- Manager. Rules 12-14 and a short pipeline table replace the inherited instructions (250 lines): every
  verdict with a compiled paper leads to the reviewer; each stage once; the review score is a result, not a
  gate. A final answer given while a stage's input is on disk and that stage was never called is refused by
  code with the call to make (`run_state.unfinished_stage`, at most two refusals per stage).
- Resume (`run_state.py`, launcher). The task of a resumed run starts with a WORKSPACE STATE block read from
  disk (idea, experiment, bibliography, paper, review, proofreading, NEXT STAGE), followed by the user's
  instruction and the original request. A run that stopped after the write-up continues at the reviewer.
- Idea tools. `GenerateIdeaTool` and `RefineIdeaTool` read the user's recorded request themselves and add it
  to their prompt as fixed settings.
- The launcher's default workspace path is absolute (the panel always passed an absolute one).

Second part: the stages after the write-up, run with a real model, and two readers of the diff.

The review and proofreading stages had never run anywhere, so before the next node run they were run on the
laptop: a workspace in the state run 16 stopped in (experiment, bibliography, a compiled paper with one "??"
and the contradicted abstract), continued the way the Resume button does, with qwen3:4b-instruct on CPU and a
stand-in for pdflatex (none is installed there). The manager called `reviewer_agent` in its first step, as the
WORKSPACE STATE block said. Then:

1. The reviewer opened `final_paper.pdf` with `see_file`: UnicodeDecodeError, and a step of 14 minutes lost.
2. Its next model call ended with "litellm.Timeout: Connection timed out after 1800.0 seconds" (the laptop had
   gone to sleep). smolagents ends an agent's whole run on a failed model call, and for a managed agent the
   exception goes on to the manager as a failed line of code: no report, no status block, nothing saved.
3. The stage counted as called, so the manager's next final answer was refused for proofreading only, and
   after proofreading the project ended, accepted, without a review. The state on disk then said
   "NEXT STAGE: none".
4. Proofreading itself worked: code had repaired the "??" before the agent started, and the PROOFREADING
   STATUS block was right and listed the contradicted claim. The small model made no edit.

On the node one failed model call (the server restarting, a card taken by another process) would have ended a
run in the same way, at any stage.

A second reader, an agent that had no part in writing the changes, was given the diff and asked for defects.
Eleven were confirmed and fixed; they are in the list below. It found nothing in the refusal counters (all
bounded), the regular expressions (no slow case), the compiler's error paths or the Linux/Windows differences.

Changes of the second part:

- A stage that stops with an error (`base_research_agent.py`). The error is caught where the manager calls the
  agent. The manager gets a report that starts "NOT FINISHED: <agent> stopped with an error before it gave an
  answer", the error text, and the stage's status block, written by code from the files as after any other
  call. What the report tells the manager to do is read from the files: an output of the stage is on disk (go
  on to the next stage); none is and this was the first call (call it once more); it was the second (go on
  with the next stage if its input exists, and name the error in the final answer). An error in one of the
  code hooks around a call is reported and no longer costs the agent's work.
- Which stages are open (`run_state.unfinished_stage`, `manager_agent.open_stage`). A stage has had its
  chance when its agent ran and gave an answer, or ran twice. A call that code refused before the agent
  started ("NOT STARTED": the input did not exist yet) is none, so a reviewer that was called too early is
  asked for again once the paper exists. The check on the manager's final answer asks for a stage that
  stopped with an error and says that this is why. A missing review is the next stage even when a
  proofreading report exists, and the PROOFREADING STATUS block names it.
- Model calls (`llm_logger.py`). A connection error or a 5xx answer of the model server is repeated after
  20 s and after 90 s, a timeout once; a prompt that is too long is not repeated. Each repetition is logged
  with the status "transient_retry".
- Open stages are finished by code (`manager_agent.finish_pipeline_by_code`, called by the launcher). The
  manager's final answer was checked against the files; a run that ends without one (all steps used, the loop
  guard, an error in the manager's own model call) was not. After the manager's run the launcher calls the
  agent of the stage whose input is on disk and that has not had its chance, and repeats this until none is
  open: an experiment with results gets its bibliography and paper, a compiled paper its review and
  proofreading. A stage the manager never called and ended the project without, after two refusals, is not
  run by code either. Starting an idea or an experiment is never decided by code.
- `see_file` returns the text of a PDF (read with PyMuPDF, 40,000 characters at most), names other binary
  files instead of failing, and reads text in any encoding.
- `replace_text(filename, old_text, new_text)`, a new file tool, replaces one exact piece of text that must
  occur once in the file. The proofreader has it in place of `modify_file`, which takes line numbers that
  `see_file` does not show (a miscounted range overwrites the neighbouring paragraph). For LaTeX files
  `replace_text`, `modify_file` and `create_file_with_content` put back the backslashes Python takes out of a
  string that was not written as a raw string: "\ref" arrives as a carriage return and "ef", "\begin" as a
  backspace and "egin".
- Scores. "Overall: 4." and a heading with the number alone on the next line are read (a full stop after the
  number made the review count as "no overall score"); a number that begins a sentence is not.
- Direction claims. Only "<direction word> ... from A to B" with at most six words in between, and no other
  subject among them, is read as a claim about A and B. "ECE decreases as the smoothing value goes from 0.0
  to 0.2" was reported as contradicted before, and the section written again for it.
- The paper on disk. A PDF counts as the compiled paper only next to its source (a copy in the workspace root
  hid a failed compilation from the code that puts the last good version back); `.last_compiled/` is written
  for `final_paper.tex` only; before proofreading the kept version is replaced only when it is not the PDF on
  disk (sources edited after the last compilation were being kept as "the version that compiled").
- References and citations. Labels are collected from files included at any depth. When pdflatex calls every
  citation undefined (BibTeX produced nothing) the citations stay and the result says so; before, all of them
  were removed from the text. "Table~\ref{results}" is no longer pointed at a section of that name. A citation
  that is the subject of its sentence leaves "Earlier work" behind when its key has no entry. `\citetext`,
  macro definitions with `#1` and an empty `\ref{}` are left alone or handled.
- Documents. The resume paragraph of `docs/NODE_RUNBOOK.md` and the review and proofreading parts of
  `docs/ARCHITECTURE.md` describe these stages as they are now.

Third part: another reader, and the bibliography.

Another agent was given the code as it stood after those fixes and asked to break it with cases of its own.
Seven defects were confirmed by running its cases, and are fixed:

1. A call written another way. `reviewer_agent(task=..., pdf_path=...)`, or `additional_args` given as a
   string, raised an exception inside smolagents before the agent's first step. That counted as a failed run,
   and two such calls closed the stage: no review, and the reviewer's model was never called. The call is now
   put into the form the agent takes: an unknown keyword and an `additional_args` that is not a dictionary
   become entries of `additional_args` (the agent sees them); `max_steps`, `stream`, `reset`, `images` and
   `return_full_result` are dropped.
2. Refusals that outlived a failed call. Refused final answers were counted per agent. Two refusals, then a
   call of the reviewer that stopped with an error, then one more final answer: accepted as "ended on
   purpose", and code left review and proofreading out. They are counted per attempt now, and code leaves a
   stage out only when the manager never called it.
3. Figures in comments. `strip_figures` read `% \begin{figure}` as a figure: the paragraph after a
   commented-out figure became a comment, and a comment that named the command cut the section from there to
   the next `\end{figure}`. Comments are left out of the search; the command in running text no longer cuts
   what follows it.
4. Compiling a part of the paper. The repairs of references and citations ran for any file: compiling
   `results.tex`, or a test file that includes it, replaced every correct reference to another section by
   words, in the real file, and the write-up status then read "NO COMPILED PAPER" with the PDF on disk. The
   repairs, the kept copy and the status now look at `final_paper.tex` only, and the result for another file
   says so (`this_file_is_not_the_paper`).
5. One `\cite` in a comment made "BibTeX produced nothing" count as "one citation resolved", and every
   citation of the paper was removed from its text. Citations in comments are not counted.
6. The proofreading status after one correction that compiled and a later one that did not said that no
   correction is in the paper. The first one was. The status names the files whose corrections are kept.
7. A second call of a stage that fails after the first succeeded gave "the output of this stage exists" next
   to "Review: NOT written ... could not be reviewed". The report says that the earlier review is kept.

From the same reader's list of cases it could not run without pdflatex, closed all the same:

- Bibliography (`paper_workspace.bib_value`, `sanitize_bibliography`). The entries are written from what
  arXiv and Semantic Scholar return, where a title is plain text. BibTeX copies "&", "%", "#" and "_" into
  `final_paper.bbl`, and pdflatex stops there in its second pass, on a line of a file no agent wrote. The
  values are escaped where an entry is written (`citation_search_tool`, the compiler's own entries) and, for
  entries already in the file, before every compilation of the paper: text fields that stand on one line
  only; maths, `\url{...}`, and what has a backslash already stay; a field joined with "#" and the url, doi
  and eprint fields are not touched. When pdflatex stops inside the `.bbl` file the tool's advice names
  `references.bib` instead of "the section file".
- A character pdflatex cannot print. The table of replacements holds the common ones (Greek letters, dashes,
  quotes); metadata from publishers has others (U+2010 for a hyphen, U+2212 for a minus). pdflatex names the
  code point ("Unicode character ... (U+2010) not set up for use with LaTeX"), so after such a failure
  exactly that character is replaced in the document's files and its .bib files by what says the same (a
  symbol by its LaTeX command, a letter with an accent pdflatex cannot set by the letter, a dash by "-", a
  ligature by its letters; a zero-width character is removed) and the paper is compiled again, within the
  tool's three repair rounds. A character with no such form stays, and the error with it (fourth part).
- Every compilation starts from the sources alone (`_remove_auxiliary_files`): the `.aux`, `.out`, `.toc`
  files of the earlier run are removed first, and the `.bbl` when BibTeX will write it again. The first
  pdflatex pass reads the old `.bbl`: after an error inside it, a corrected `references.bib` could not take
  effect, because pdflatex stopped at the same place before BibTeX ran, at every later attempt. Found while
  following the path of the two repairs above; without this they would have changed the file and failed
  again.
- The write-up agent has `replace_text` (it had `modify_file` only, and the advice for an error in the
  bibliography named a tool it did not have); its instructions and the section writer's advice name it. The
  saved review and the proofreading report are written with LaTeX backslashes restored: the review of the
  rehearsal had a carriage return and "ef{" where the reviewer had typed `\ref{`.
- Citations and references. A key that differs from a known one only in case is corrected when a section is
  written (it was removed there and corrected only at compile time); a removed citation leaves no "()" or
  "(; b)" behind; "Subsection~\ref{...}" is read like "Section"; no capital letter after "cf."; `\neq`,
  `\not`, `\to` and `\tanh` keep their backslash when written through a Python string (the first three
  inside a formula only, fourth part).

Fourth part: a third reader, of the changes of the third part.

Four defects, each reproduced with its cases and fixed:

1. Every error of the first pdflatex pass was reported as an error of `references.bib`. The check looked for
   ".bbl" in pdflatex's output, and the first pass prints "No file final_paper.bbl." when there is no
   bibliography yet, which is every compilation since the auxiliary files are removed first. A list left
   open in a section sent the agent to the bibliography. The check now needs the line that opens the file
   ("(./final_paper.bbl"), joins the lines pdflatex breaks after 79 characters, and does not count a ")" in
   the text shown with an "Underfull" report.
2. Text after a real line break or tab was made a command. A table row beginning with "mid" became `\nmid`
   (the row lost its line break: "Missing $ inserted"), a line beginning with "eq 3" became `\neq 3`, a tab
   before "able to" became `\table to`. Writing the same content again did the same, and the saved reports
   go through this function too. `nmid`, `nleq`, `ngeq`, `table` and `tabular` are out of the lists; `\neq`,
   `\not`, `\notin`, `\to` and `\top` are restored only inside a formula ("$", "$$", `\(`, `\[`, the equation
   environments); `\text` and `\tag` only before "{".
3. A character with no plain form was taken out without a word: "p ≪ 0.05" became "p 0.05" and "Nguyễn"
   became "Nguyn", and the paper compiled. Now a symbol is written as its command (`\ensuremath{\ll}`; about
   ninety operators, arrows and set letters), a letter keeps its base letter ("Nguyen"), and a character
   that has neither (a letter of another script, an emoji) is left where it is: the compilation fails with
   pdflatex's own error, and the advice names the character and says to replace it with `replace_text`.
4. `strip_figures` took the rest of a section with a figure whose end it did not see: `\end {figure}` with a
   space, an end behind the "%" of the figure's own caption or in a comment, a figure without an end
   followed later by a complete one (the paragraphs between them went). A figure without an end that LaTeX
   would read now ends at that end or at the end of its paragraph, one figure does not reach over the
   beginning of another, and a table set in a figure environment stays, as a table.

The same reader checked and found sound: the bibliography escaping (both .bib files of the repository come
out unchanged), the repairs of references and citations on a paper that needs none, the removal of the
auxiliary files, the normalised calls, `replace_text`, and the code that ends the run.

Not done: a general rule for other characters outside ASCII (only what pdflatex reports is replaced, and of
that only what has a form that says the same); `\nu`, `\ni`, `\ne`, `\neg`, `\tan`, `\nmid`, `\nleq`, `\ngeq`
in the backslash repair (what is left of them after Python reads the string is a likely start of an ordinary
line), and a short command of formulas written outside a formula.

Choices that can be reversed: the vision model is no longer used by the write-up, reviewer and proofreading
agents (it remains in the experiment runner and the ideation agent); the reviewer cannot write files; a low
review score does not start a revision round; the proofreader edits with `replace_text` only; a failed model
call is repeated, which with the node's limit of 1800 s per call can hold a hung timeout for an hour before
the stage reports it; a stage that stopped with an error gets one more call; code runs the open stages after
the manager's run; the values of bibliography entries are escaped by code; references and citations are
repaired only when `final_paper.tex` is compiled; a call of an agent with other arguments than `task` and
`additional_args` is accepted; every compilation starts without the auxiliary files of the one before; a
character pdflatex reports as unprintable is replaced by code where a form says the same; the write-up agent
has `replace_text`.

Tests: `tests/test_sixteenth_run_fixes.py` (199 tests), six older tests rewritten for the new closing check
and verdict. Whole suite: 491 passed, 4 skipped (three need pdflatex, one needs symbolic links). Two of the
new tests compile with the real pdflatex and BibTeX and are skipped on the laptop (no LaTeX there); they run
on the node, for the first time. Not run anywhere yet: the bibliography escaping and the two repairs that read
pdflatex's output (the `.bbl` advice, the unprintable character) against a real pdflatex; they are written
from the format of its messages and tested with those messages as text.

Run with a real model, after the second part (qwen3:4b-instruct on the laptop's CPU, the same workspace state,
a stand-in for pdflatex; 119 minutes): the stages after the write-up finished for the first time anywhere. The
manager called `reviewer_agent` in its first step. The reviewer gave its review together with a `see_file`
call twice and was refused each time by the rule that an answer stands alone in its code block; the third
answer was the review, saved by code (1,843 characters, overall 4 of 10). The manager called
`proofreading_agent`. Code had replaced the reference without a label before the agent started; the agent
changed one sentence, the claim in the abstract that its own numbers contradicted, with `replace_text`, and
compiled. The PROOFREADING STATUS block read: files corrected abstract.tex, compilation succeeded, no defect
left. The manager's next answer was the final one and was accepted; code had no stage left to run, and the
state on disk named no next stage. Seen in this run: the proofreader changed a claim, which its instructions
forbid, because the manager's task asked for it (the new sentence agrees with the table); one answer of the
proofreader came without a code block and cost a step; and the saved review had a carriage return and "ef{"
where the reviewer had typed "\ref{" in a Python string, so the two reports are now saved with the same repair
as the LaTeX files. This run used the code as it stood before the third and fourth parts.

Seen, not changed: Semantic Scholar was rate-limited for every request; generic search topics bring unrelated
papers; one attempt ran out of GPU memory with 0.2 of 32 GB free on its card (another process, or the
script's own evaluation of the whole test set in one batch; the log does not say which); the experimentation
agent spent four steps before calling the tool; the "Effect Direction Analysis" the script printed does not
match its own table.

The alternative, and how much of it was built: a fixed pipeline in code (the six stages called one after the
other by a loop, as AI-Scientist and Denario do), with the manager model removed. It would make the order
certain and save the manager's model calls. Against removing the manager now: in sixteen runs the order was
never what failed, every failure was inside a stage or at a stage's closing check, and the manager is what
handles a failed stage (one more call, or an honest report). Built instead: for the stages after the
experiment the order is enforced by code at the two places a run can end. The manager's final answer is
refused while a stage is open, and when its run ends without an accepted answer the open stages are run by
code (`finish_pipeline_by_code`). If a run still ends early or loops at the manager, removing the manager for
the stages after the experiment is the next step, and that function is already the loop.
