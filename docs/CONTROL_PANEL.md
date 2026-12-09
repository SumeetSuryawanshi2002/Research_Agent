# Control panel (web UI)

Light, single-accent theme; every page and tab opens with a one-line explanation of what it shows, and status values are spelled out (Running, Finished, Failed, Stopped, Ended, CLI run).

A local web app to start, watch and steer research runs, and to assign models to agent roles,
without touching YAML by hand. Backend: FastAPI (`ui/server.py`); frontend: plain HTML/JS
(`ui/static/`), no build step, no external CDN.

```bash
pip install -e ".[ui]"
python -m ui                       # http://127.0.0.1:8765
python -m ui --host 0.0.0.0 --port 8765   # only behind a firewall: the panel has no login
```

On the GPU server, keep it on localhost and tunnel: `ssh -L 8765:127.0.0.1:8765 user@server`,
then open http://127.0.0.1:8765 on your laptop.

## Pages

| Page | What it shows / does |
|---|---|
| **Overview** | Active runs, active profile and endpoint reachability, GPU memory, host CPU/RAM/disk, Docker status, recent runs. |
| **Research runs** | Every workspace under `results/`. Runs started from the panel carry status, profile, task and elapsed time; CLI runs appear as *external* (read-only, resumable). |
| **Run → Pipeline and Outputs** | Top of every run page: a six-stage strip (Ideation → Experiments → Resources → Write-up → Review → Proofreading) coloured done / working now / not started, derived from the agents' activity and the output files; then the Outputs box: the compiled paper (**⬇ Download PDF**), its LaTeX source, `working_idea.json`, `experiment_results.json` files and figure count, reviewer/proofreading reports. Each link opens the file in the Files tab. Downloaded literature is ignored. While a stage has not run yet the row says *not produced yet*. |
| **Run → Live log** | Live console of the launcher (server-sent events), colourised; raw log download. |
| **Run → Agent timeline** | Timeline of the run. **What is happening now** (while running): the manager step in progress, who it delegated to and with what task, how many worker steps that delegation has finished, which agent made the last model call and how long ago (a long gap means a tool such as the experiment runner or LaTeX is busy). Then one card per agent (steps, errors, busy time, last call) and the step list grouped by **launcher session** (session 2 = first resume): manager steps at the top level, each worker step nested under the manager step that delegated it, with a one-line summary (→ delegation and task, tool names, ✓ final answer, ✗ error). Click a step for model output, tool calls and observations. Steps are written when they finish, so the first finished manager step appears only after its delegation returns; the header covers the meantime. |
| **Run → Model calls** | Call count, input/output tokens and model time, per agent; the last 60 calls with input/output excerpts. |
| **Run → Agent messages** | Inter-agent message files the manager writes when it delegates. |
| **Run → Files** | Workspace browser with inline viewer for text, images and the compiled PDF; `#/run/<id>/files?open=<path>` opens a file directly. Any file can be downloaded through `/api/runs/<id>/file?path=<path>&raw=true`. |
| **Run → Intervene** | Human-in-the-loop instruction (modify current task / give a new task), Stop, Resume, Delete. |
| **Models & profiles** | Profile picker, per-role endpoint/model/context/max-tokens/temperature/family table with model lists fetched from the endpoint, vision and experiment-subprocess models, endpoint editor, executor (local/docker) and open-only policy, validate, save, save-as, activate, smoke test. |
| **System health** | Per-GPU memory/utilisation/temperature/power (nvidia-smi), host stats, Docker, LaTeX, background jobs. |

## How control works

* **Start**: the panel runs `launch_multiagent.py --workspace results/freephdlabor_<ts> --profile <p> --callback-port <free port> --task "..."`
  as a child process with its console captured to `<workspace>/console.log`. The registry is `results/.ui_jobs.json`.
* **Instruction**: sent over the launcher's TCP interrupt port using its own protocol
  (`interrupt`, the text, two blank lines, `m`/`n`). The manager reads it at its next step boundary and
  appends it to memory; expect a delay of one step. Sent instructions are kept in `<workspace>/.ui_interrupts.jsonl`.
* **Stop**: terminates the launcher and every child process (experiment subprocesses included). Files stay.
* **Resume**: starts a new launcher with `--resume <workspace>`; agents reload their memory files.
* **Role changes** are written to `configs/llm/<profile>.yaml` and validated with the same open-only policy
  the launcher enforces (a proprietary model name is refused). They apply to runs started afterwards; a running
  run keeps the models it was built with.
* **Smoke test** runs `scripts/smoke_models.py --profile <p>` as a background job and streams its output.

## Security notes

No authentication, no TLS: bind to localhost (default) or tunnel. File access is restricted to the
`results/` tree; profile names are validated. The panel can delete workspaces and stop processes, so do not
expose it to an untrusted network.
