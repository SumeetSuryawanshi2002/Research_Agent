"""
Entry point for the open-source-only freephdlabor fork.

All LLM calls go to locally served open-weight models defined in an LLM profile
(configs/llm/<profile>.yaml). No proprietary API key is needed or read.
"""
import os
import sys
from datetime import datetime

# Upstream prints emoji; Windows consoles default to cp1252. Force UTF-8 so logging never crashes.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass

from dotenv import load_dotenv

from freephdlabor.args import parse_arguments

# Load environment variables from .env file (hosts, ports, tokens for local services)
load_dotenv(override=True)

# Add the current directory to Python path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


def setup_tracing(enabled: bool) -> None:
    """Register Arize Phoenix tracing for smolagents when requested."""
    if not enabled:
        print("ℹ️ Phoenix tracing disabled (use --phoenix or set PHOENIX_COLLECTOR_ENDPOINT)")
        return
    try:
        from phoenix.otel import register
        from openinference.instrumentation.smolagents import SmolagentsInstrumentor

        print(f"🔍 PHOENIX_COLLECTOR_ENDPOINT = {os.environ.get('PHOENIX_COLLECTOR_ENDPOINT', 'NOT SET')}")
        register(set_global_tracer_provider=False, verbose=True)
        SmolagentsInstrumentor().instrument()
        print("✅ Phoenix tracing registered")
    except Exception as exc:  # noqa: BLE001
        print(f"⚠️ Phoenix tracing unavailable: {exc}")


def main():
    """Main entry point for the smolagents launcher."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Parse command line arguments first so --no-log-redirect can take effect
    args = parse_arguments()

    if not args.no_log_redirect:
        os.makedirs("logs", exist_ok=True)
        out_path, err_path = f"logs/freephdlabor_{timestamp}.out", f"logs/freephdlabor_{timestamp}.err"
        print(f"📝 Redirecting console output to {out_path} / {err_path} (use --no-log-redirect to keep it here)")
        sys.stdout = open(out_path, "w", buffering=1, encoding="utf-8")
        sys.stderr = open(err_path, "w", buffering=1, encoding="utf-8")

    setup_tracing(args.phoenix or bool(os.environ.get("PHOENIX_COLLECTOR_ENDPOINT")))

    import litellm
    from freephdlabor.config import load_llm_config, filter_model_params, is_legacy_config
    from freephdlabor.interaction.callback_tools import setup_user_input_socket, make_user_input_step_callback
    from freephdlabor.interpreters import WorkspacePythonExecutor
    from freephdlabor.model_factory import build_role_models, apply_profile_env, OpenOnlyViolation
    from freephdlabor.utils import initialize_agent_system, save_agent_memory
    from freephdlabor.prompts.manager_instructions import frame_research_task
    from freephdlabor.run_state import has_progress, resume_task, workspace_state_block
    from freephdlabor.user_task import load_user_tasks, record_user_task

    # LiteLLM: drop params a given server does not support instead of failing
    litellm.drop_params = True
    if args.debug:
        os.environ["LITELLM_LOG"] = "DEBUG"
    litellm.completion = filter_model_params(litellm.completion)

    # ---- LLM configuration -----------------------------------------------------------
    llm_config = load_llm_config(profile=args.profile, config_path=args.llm_config)

    if args.model:
        if is_legacy_config(llm_config):
            llm_config.setdefault("main_agents", {})["model"] = args.model
        else:
            llm_config["roles"]["default"]["model"] = args.model
            for role, spec in list(llm_config["roles"].items()):
                if role != "default" and isinstance(spec, dict):
                    spec.pop("model", None)
        print(f"📋 CLI override: using model {args.model} for every role")
    if is_legacy_config(llm_config):
        if args.reasoning_effort:
            llm_config["main_agents"]["reasoning_effort"] = args.reasoning_effort
        if args.verbosity:
            llm_config["main_agents"]["verbosity"] = args.verbosity

    try:
        role_models = build_role_models(llm_config)
        exported = apply_profile_env(llm_config)
    except OpenOnlyViolation as exc:
        print(f"❌ {exc}")
        return 1

    print("\nfreephdlabor (open-source-only) initialized")
    print("🤖 Role → model map:")
    print(role_models.describe())
    if exported:
        print("🔬 Exported for tools/subprocesses: " + ", ".join(f"{k}={v}" for k, v in sorted(exported.items())))

    # ---- Human interrupt channel ---------------------------------------------------------
    input_queue = setup_user_input_socket(args.callback_host, args.callback_port)
    print(f"✅ Interruption port available at {args.callback_host}:{args.callback_port}")
    interrupt_callback = make_user_input_step_callback(input_queue=input_queue)

    # ---- Workspace -----------------------------------------------------------------------
    if args.resume:
        results_base_dir = os.path.abspath(args.resume)
        if not os.path.isdir(results_base_dir):
            print(f"❌ Workspace directory does not exist: {results_base_dir}")
            return 1
        print(f"🔄 Resuming from existing workspace: {results_base_dir}")
        # The agents start with an empty memory: what the earlier run produced is read from disk and put into
        # the task, with the stage to continue at and the request the project started with.
        earlier = load_user_tasks(results_base_dir)
        task = resume_task(results_base_dir, args.task, earlier[0] if earlier else None)
    elif args.workspace:
        results_base_dir = os.path.abspath(args.workspace)
        os.makedirs(results_base_dir, exist_ok=True)
        task = frame_research_task(args.task) if args.task else "Continue working on the research task described in the workspace."
        if has_progress(results_base_dir):
            task += "\n\n" + workspace_state_block(results_base_dir)
        print(f"📁 Using workspace: {results_base_dir}")
    else:
        task = args.task or (
            "Investigate whether training small language models with multiple paraphrased responses reduces hallucinations "
            "and improves response quality. Generate research ideas exploring: (1) Fine-tuning GPT-2 Small (124M) on "
            "instruction-following datasets with single vs multiple response variants, using small subsets (5K samples) for "
            "rapid experimentation, (2) Comparing response diversity and factual accuracy between single-response and "
            "multi-response training regimes, (3) Testing whether exposure to diverse correct answers during training acts as "
            "implicit regularization against repetitive or factually incorrect outputs, (4) Measuring trade-offs between "
            "response quality, diversity, and training efficiency with automated metrics. Use small-scale datasets like "
            "Alpaca-5K with automated paraphrase generation. Focus on fast automated evaluation including response diversity "
            "via Self-BLEU, factual consistency via rule-based checks, and response quality via ROUGE scores. Target achieving "
            "measurable improvements in response diversity while maintaining quality, with each experimental run completing in under 1 hour."
        )
        # Absolute, like the two branches above: agents and their code-written checks run with the workspace
        # as working directory, where a relative "results/..." would point inside the workspace itself.
        results_base_dir = os.path.abspath(os.path.join("results", f"freephdlabor_{timestamp}"))
        os.makedirs(results_base_dir, exist_ok=True)
        print(f"📁 Created new workspace: {results_base_dir}")

    record_user_task(results_base_dir, args.task, resume=bool(args.resume))
    os.environ["RESULTS_BASE_DIR"] = results_base_dir
    print(f"📁 Active workspace: {results_base_dir}")
    print(f"📝 Task: {task[:100]}{'...' if len(task) > 100 else ''}")

    manager, exit_code = None, 0
    try:
        essential_imports = [
            "json", "os", "posixpath", "ntpath", "sys", "datetime", "uuid", "typing", "pathlib", "shutil",
            "functools", "copy", "pickle", "logging", "warnings", "gc",
            "argparse", "configparser", "yaml", "tomllib", "requests", "urllib",
            "tqdm", "zipfile", "tarfile",
        ]
        # Heavy ML libraries in the *agent interpreter* invite the agents to do experiments inline
        # instead of through RunExperimentTool, and importing them through smolagents' attribute-walking
        # importer crashed torch._dynamo on the V100 node. Opt in only if you know you need them.
        if os.environ.get("FREEPHDLABOR_AGENT_ML_IMPORTS", "0") == "1":
            essential_imports += ["datasets", "transformers", "huggingface_hub", "tokenizers", "wandb", "tensorboard"]

        workspace_executor = WorkspacePythonExecutor(
            workspace_dir=results_base_dir,
            additional_authorized_imports=essential_imports,
        )
        print(f"✅ Configured workspace executor for: {results_base_dir} (executor={os.environ.get('FREEPHDLABOR_EXECUTOR', 'local')})")

        manager = initialize_agent_system(
            model=role_models,
            workspace_dir=results_base_dir,
            workspace_interpreter=workspace_executor,
            essential_imports=essential_imports,
            enable_planning=args.enable_planning,
            planning_interval=args.planning_interval,
            interrupt_callback=interrupt_callback,
        )

        print("\n" + "=" * 50)
        print("🔬 Running ManagerAgent with the research task...")
        print(f"📝 Task: {task}")
        print("=" * 50)

        result = manager.run(task)

        print("\n" + "=" * 50)
        print("✅ Task finished!")
        print(f"📋 Final Result from ManagerAgent:\n{result}")
        print("=" * 50)

    except Exception as e:  # noqa: BLE001
        print(f"❌ Error during ManagerAgent execution: {e}")
        import traceback

        traceback.print_exc()
        exit_code = 1

    # The manager's final answer is checked against the files on disk before it is accepted. A run can also end
    # without such an answer (all steps used, a model call of the manager failed). The stages after the experiment
    # need no decision, so code runs the ones that are open: a compiled paper is reviewed and proofread, an
    # experiment with results gets its paper.
    if manager is not None and hasattr(manager, "finish_pipeline_by_code"):
        try:
            finished_by_code = manager.finish_pipeline_by_code()
        except Exception as e:  # noqa: BLE001
            finished_by_code = []
            print(f"⚠️  The open stages could not be run by code: {type(e).__name__}: {e}")
        if finished_by_code:
            print("\n" + "=" * 50)
            print("📋 Stages run by code after the manager's run ended: "
                  + ", ".join(name for name, _ in finished_by_code))
            for name, report in finished_by_code:
                print(f"\n--- {name} ---\n{report[-3000:]}")
            print("=" * 50)

    if manager is not None and exit_code == 0:
        print("Saving Agents Memory...")
        save_agent_memory(manager)
        print("✅ Memory Saved!")

    return exit_code


if __name__ == "__main__":
    sys.exit(main() or 0)
