"""
Args for system initialization
"""
import argparse


def parse_arguments(argv=None):
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="freephdlabor (open-source-only fork) - Multi-Agent AI Research Automation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with the default profile from .llm_config.yaml (configs/llm/dev.yaml)
  python launch_multiagent.py --task "Research transformer attention mechanisms"

  # Pick another profile (configs/llm/v100-vllm.yaml) and keep console output
  python launch_multiagent.py --profile v100-vllm --no-log-redirect --task "..."

  # Override the model for every role (must be served by the profile's default endpoint)
  python launch_multiagent.py --model qwen3:14b --task "..."

  # Resume from existing workspace
  python launch_multiagent.py --resume results/freephdlabor_20250929_143022/ --task "Continue writing the conclusion"
        """,
    )

    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="LLM profile name (configs/llm/<name>.yaml) or path. Default: profile in .llm_config.yaml, else 'dev'.",
    )

    parser.add_argument(
        "--llm-config",
        type=str,
        default=None,
        help="Path to the LLM config entry file (default .llm_config.yaml).",
    )

    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override the model name for ALL roles (served by the profile's default endpoint).",
    )

    parser.add_argument(
        "--interpreter",
        type=str,
        default="python",
        help="Python interpreter path for experiment execution",
    )

    parser.add_argument("--debug", action="store_true", help="Enable debug logging (incl. LiteLLM debug)")

    parser.add_argument(
        "--no-log-redirect",
        action="store_true",
        help="Keep stdout/stderr on the console instead of redirecting to logs/*.out|.err",
    )

    parser.add_argument(
        "--phoenix",
        action="store_true",
        help="Enable Arize Phoenix tracing (also enabled when PHOENIX_COLLECTOR_ENDPOINT is set)",
    )

    # Legacy GPT-5 parameters (only meaningful with open_only: false)
    parser.add_argument("--reasoning-effort", type=str, choices=["minimal", "low", "medium", "high"], default=None)
    parser.add_argument("--verbosity", type=str, choices=["low", "medium", "high"], default=None)

    parser.add_argument(
        "--callback-host", "--callback_host", dest="callback_host",
        type=str, default="127.0.0.1", help="Host for the human-interrupt callback server",
    )
    parser.add_argument(
        "--callback-port", "--callback_port", dest="callback_port",
        type=int, default=5001, help="Port for the human-interrupt callback server",
    )

    parser.add_argument(
        "--enable-planning",
        action="store_true",
        help="Enable planning feature for research agents (creates systematic step-by-step plans)",
    )

    parser.add_argument(
        "--planning-interval",
        type=int,
        default=3,
        help="Interval for planning steps (e.g., 3 = replan every 3 steps). Only used if --enable-planning is set.",
    )

    parser.add_argument(
        "--workspace",
        type=str,
        default=None,
        help="Use this directory as the run workspace (created if missing). Used by the web UI to own the run folder.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        help="Resume from an existing workspace directory (e.g., results/freephdlabor_20250128_143022/).",
    )

    parser.add_argument(
        "--task",
        type=str,
        help="The research task description. Can be used with --resume to continue a previous task.",
    )

    return parser.parse_args(argv)
