from smolagents import Tool
import json
import subprocess
import tempfile
import os
import shutil
import uuid
from datetime import datetime

class RunExperimentTool(Tool):
    """
    A tool that takes a research idea in JSON format and executes a full, 
    autonomous research workflow using the AI-Scientist-v2 framework. 
    It handles code implementation, experimentation, and result analysis, 
    returning a summary of the findings.
    """
    name: str = "RunExperimentTool"
    description: str = (
        "A tool that takes a research idea in JSON format and executes a full, "
        "autonomous research workflow using the AI-Scientist-v2 framework. "
        "It handles code implementation, experimentation, and result analysis, "
        "returning a summary of the findings. "
        "CRITICAL PREREQUISITE: You MUST use IdeaStandardizationTool BEFORE calling this tool to convert "
        "the research idea to AI-Scientist-v2 format. This ensures correct model selection "
        "(e.g., Pythia-410M not DistilBERT) and dataset usage (e.g., C4/MMLU not synthetic data). "
        "The idea_json must have: Name, Title, Short Hypothesis, Abstract, Experiments fields."
    )
    
    inputs = {
        "idea_json": {
            "type": "string",
            "description": "A JSON string representing the research idea, matching the output format of GenerateIdeaTool."
        },
        "code_model": {
            "type": "string",
            "description": "LLM model to use for code generation (default: from RUN_EXPERIMENT_CODE_MODEL env or 'gpt-5.6')",
            "nullable": True
        },
        "feedback_model": {
            "type": "string",
            "description": "LLM model to use for feedback and evaluation (default: from RUN_EXPERIMENT_FEEDBACK_MODEL env or 'gpt-5.6')",
            "nullable": True
        },
        "vlm_model": {
            "type": "string",
            "description": "VLM model to use for visual feedback on plots (default: from RUN_EXPERIMENT_VLM_MODEL env or 'gpt-5.6')",
            "nullable": True
        },
        "report_model": {
            "type": "string",
            "description": "LLM model to use for report generation (default: from RUN_EXPERIMENT_REPORT_MODEL env or 'gpt-5.6')",
            "nullable": True
        },
        "end_stage": {
            "type": "integer",
            "description": "Final stage to run (1-4). Stage 1: initial_implementation (basic working baseline), Stage 2: baseline_tuning (hyperparameter optimization), Stage 3: creative_research (novel improvements), Stage 4: ablation_studies (systematic component analysis). Default: 4 (run all stages)",
            "nullable": True
        }
    }
    output_type = "string"

    def __init__(self, workspace_dir=None):
        """
        Initializes the RunExperimentTool.
        The path to the AI-Scientist-v2 directory is hardcoded relative to this file's location.
        
        Args:
            workspace_dir: Optional workspace directory to save experiment results
        """
        super().__init__()
        # The tool is in freephdlabor/toolkits, so we go up two levels to the repo root
        # and then into external_tools/run_experiment_tool.
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
        self.ai_scientist_path = os.path.join(repo_root, "external_tools", "run_experiment_tool")
        # Convert workspace_dir to absolute path immediately to avoid issues when working directory changes
        self.workspace_dir = os.path.abspath(workspace_dir) if workspace_dir else None
        # Results of launches that ran to an end in this process, by idea: such a launch is never repeated.
        self._finished = {}
        # True from a call until the agent's step ends (ExperimentationAgent resets it). Lets the agent refuse a
        # final_answer that was written in the same code block, i.e. before the result was known.
        self.called_this_step = False
        # The last successful result, for the agent's report (ExperimentationAgent attaches the real paths).
        self.last_success = None
        # Calls since the agent's task began and the last result that was not a success (the agent resets both).
        self.calls = 0
        self.last_failure = None

    # Outcomes that a second launch with the same idea cannot change. A missing package can be installed, so
    # "preflight_failed" and "environment_failure" stay repeatable.
    _FINAL_FAILURES = ("runner_crash", "no_working_experiment")

    @staticmethod
    def _fingerprint(idea_json):
        import hashlib
        try:
            parsed = json.loads(idea_json) if isinstance(idea_json, str) else idea_json
            if isinstance(parsed, list) and parsed:
                parsed = parsed[0]
            text = json.dumps(parsed, sort_keys=True, default=str)
        except (TypeError, ValueError):
            text = str(idea_json)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @staticmethod
    def _absolute(path, roots):
        """The runner records paths relative to its own folders; an agent needs one it can open as it is."""
        if not isinstance(path, str) or os.path.isabs(path):
            return path
        for root in roots:
            candidate = os.path.join(root, path)
            if os.path.exists(candidate):
                return os.path.abspath(candidate)
        return path

    @classmethod
    def _brief(cls, node, output_chars=4000, roots=()):
        """The parts of a node record an agent needs to report results; code stays in the files."""
        if not isinstance(node, dict):
            return None
        keep = ("metric", "analysis", "vlm_feedback_summary", "plot_paths", "exp_results_dir", "exp_results_npy_files")
        brief = {k: node[k] for k in keep if node.get(k)}
        for key in ("plot_paths", "exp_results_npy_files"):
            if isinstance(brief.get(key), list):
                brief[key] = [cls._absolute(p, roots) for p in brief[key]]
        if "exp_results_dir" in brief:
            brief["exp_results_dir"] = cls._absolute(brief["exp_results_dir"], roots)
        if node.get("plot_analyses"):
            brief["plot_analyses"] = [a.get("analysis") for a in node["plot_analyses"] if isinstance(a, dict)]
        if node.get("output_tail"):
            brief["script_output"] = node["output_tail"][-output_chars:]
        return brief

    def forward(self, idea_json: str, code_model: str = None,
                feedback_model: str = None, vlm_model: str = None,
                report_model: str = None, end_stage: int = None) -> str:
        """Run the experiment once per idea; a launch that ran to an end is answered from memory."""
        self.called_this_step = True
        self.calls += 1
        key = self._fingerprint(idea_json)
        if key in self._finished:
            earlier = dict(self._finished[key])
            if earlier.get("status") == "success":
                self.last_success = earlier
            earlier["repeat_call"] = (
                "NOT launched again: this idea already ran to an end in this session and the result below is that "
                "run's result. Running it again cannot change it. Write your final_answer from this result."
            )
            print("🎯 RunExperimentTool: this idea already ran; returning the earlier result without launching")
            return json.dumps(earlier)
        result = self._launch(idea_json, code_model, feedback_model, vlm_model, report_model, end_stage)
        try:
            parsed = json.loads(result)
        except (TypeError, ValueError):
            return result
        if parsed.get("status") == "success":
            self.last_success = parsed
        elif isinstance(parsed, dict):
            self.last_failure = parsed
        if parsed.get("status") == "success" or parsed.get("failure_kind") in self._FINAL_FAILURES:
            self._finished[key] = parsed
        return result

    def _get_python_executable(self):
        """
        Auto-detect the correct Python executable based on the current environment.
        Tries multiple strategies to find the right Python path.
        """
        import sys
        
        # Strategy 1: Use current Python interpreter (most reliable)
        current_python = sys.executable
        if current_python and os.path.exists(current_python):
            return current_python
        
        # Strategy 2: Look for conda environment Python
        conda_env = os.environ.get('CONDA_DEFAULT_ENV')
        if conda_env:
            # Try common conda paths
            possible_paths = [
                os.path.expanduser(f"~/.conda/envs/{conda_env}/bin/python"),
                os.path.expanduser(f"~/anaconda3/envs/{conda_env}/bin/python"),
                os.path.expanduser(f"~/miniconda3/envs/{conda_env}/bin/python"),
                f"/opt/conda/envs/{conda_env}/bin/python"
            ]
            for path in possible_paths:
                if os.path.exists(path):
                    return path
        
        # Strategy 3: Check for specific environment names
        env_names = ['ai_scientist', 'ai_scientist_v2', 'as_env']
        for env_name in env_names:
            possible_paths = [
                os.path.expanduser(f"~/.conda/envs/{env_name}/bin/python"),
                os.path.expanduser(f"~/anaconda3/envs/{env_name}/bin/python"),
                os.path.expanduser(f"~/miniconda3/envs/{env_name}/bin/python"),
                f"/opt/conda/envs/{env_name}/bin/python"
            ]
            for path in possible_paths:
                if os.path.exists(path):
                    return path
        
        # Strategy 4: Fall back to system python
        return "python"

    @staticmethod
    def _node_counts(run_log_dir: str):
        """(attempts, working attempts) over every stage journal of a run; (0, 0) when no journal was saved."""
        import glob

        total, working = 0, 0
        for path in glob.glob(os.path.join(run_log_dir, "stage_*", "journal.json")):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    nodes = json.load(fh).get("nodes", [])
            except (OSError, ValueError):
                continue
            total += len(nodes)
            working += sum(1 for n in nodes if n.get("is_buggy") is False)
        return total, working

    @staticmethod
    def _run_streaming(cmd, cwd, env, keep_lines: int = 200):
        """Run the runner, streaming its output to the console while keeping the stderr tail.

        The eighth V100 run crashed on import four times and the agent only ever saw "check terminal output
        above", which it cannot read. The tail goes into the failure JSON so the agent and manager see the cause.
        """
        import collections
        import sys as _sys
        import threading

        tail = collections.deque(maxlen=keep_lines)
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, text=True, stderr=subprocess.PIPE,
                                encoding="utf-8", errors="replace")

        def _pump():
            for line in proc.stderr:
                tail.append(line.rstrip("\n"))
                try:
                    _sys.stderr.write(line)
                    _sys.stderr.flush()
                except (OSError, ValueError):
                    pass

        pump = threading.Thread(target=_pump, daemon=True)
        pump.start()
        proc.wait()
        pump.join(timeout=5)
        return proc.returncode, list(tail)

    def _launch(self, idea_json, code_model=None, feedback_model=None, vlm_model=None,
                report_model=None, end_stage=None) -> str:
        """
        Executes the AI-Scientist-v2 workflow for a given research idea.
        
        Model parameters are read from environment variables if not provided.
        This allows configuration via .llm_config.yaml file.
        """
        # Read models from environment if not provided
        code_model = code_model or os.environ.get('RUN_EXPERIMENT_CODE_MODEL', 'gpt-5.6')
        feedback_model = feedback_model or os.environ.get('RUN_EXPERIMENT_FEEDBACK_MODEL', 'gpt-5.6')
        vlm_model = vlm_model or os.environ.get('RUN_EXPERIMENT_VLM_MODEL', 'gpt-5.6')
        report_model = report_model or os.environ.get('RUN_EXPERIMENT_REPORT_MODEL', 'gpt-5.6')
        
        # An end_stage written in the user's task wins over whatever the agent passed (or forgot to pass).
        from ..user_task import user_end_stage, user_task_text
        requested_stage = user_end_stage(self.workspace_dir)
        if requested_stage and requested_stage != end_stage:
            print(f"🎯 RunExperimentTool: using end_stage={requested_stage} from the user's task (agent passed {end_stage})")
            end_stage = requested_stage

        # Validate and set end_stage parameter
        end_stage = end_stage or 4
        if end_stage not in [1, 2, 3, 4]:
            return json.dumps({
                "status": "failure",
                "summary": f"Invalid end_stage: {end_stage}. Must be 1, 2, 3, or 4.",
                "valid_stages": {
                    1: "initial_implementation", 
                    2: "baseline_tuning",
                    3: "creative_research", 
                    4: "ablation_studies"
                }
            })

        print(f"🎯 RunExperimentTool: Configured to run stages 1-{end_stage}")
        
        # Create a unique run directory in workspace for accessibility
        # Store results directly in workspace so WriteupAgent can access them
        if self.workspace_dir:
            # Ensure workspace_dir is absolute to avoid path resolution issues in subprocess
            workspace_abs = os.path.abspath(self.workspace_dir)
            run_base_dir = os.path.join(workspace_abs, "experiment_runs")
        else:
            run_base_dir = "/tmp/experiment_runs"
        os.makedirs(run_base_dir, exist_ok=True)
        run_dir = os.path.join(run_base_dir, str(uuid.uuid4()))
        os.makedirs(run_dir)

        try:
            # 2. Prepare Inputs
            idea_path = os.path.join(run_dir, "idea.json")
            with open(idea_path, "w") as f:
                # Handle both JSON strings and dict objects
                if isinstance(idea_json, str):
                    try:
                        parsed_json = json.loads(idea_json)
                    except json.JSONDecodeError:
                        # If it's not valid JSON, try to evaluate it as a Python literal
                        try:
                            import ast
                            parsed_json = ast.literal_eval(idea_json)
                        except (ValueError, SyntaxError):
                            return json.dumps({"status": "failure", "summary": f"Invalid idea_json format. Expected JSON string or dict, got: {type(idea_json)}"})
                else:
                    # Assume it's already a dict/object
                    parsed_json = idea_json
                
                # IdeaStandardizationTool returns JSON array [idea_object] (AI-Scientist-v2 format)
                # Extract the single idea object for validation and processing
                if isinstance(parsed_json, list) and len(parsed_json) > 0:
                    idea_data = parsed_json[0]  # Take first idea from array
                elif isinstance(parsed_json, dict):
                    idea_data = parsed_json  # Already a single object
                else:
                    return json.dumps({"status": "failure", "summary": f"Invalid idea format. Expected JSON array or object, got: {type(parsed_json)}"})
                
                # Validate that the idea is in the correct format
                # The ExperimentationAgent MUST use IdeaStandardizationTool before calling this tool
                required_fields = ["Name", "Title", "Short Hypothesis", "Abstract", "Experiments"]
                missing_fields = [field for field in required_fields if field not in idea_data]

                if idea_data.get("Name") == "conversion_failed":
                    return json.dumps({
                        "status": "failure",
                        "summary": "IdeaStandardizationTool failed to convert the idea; nothing was run.",
                        "error": idea_data.get("Abstract", ""),
                        "recommendation": "Fix the idea input (pass a JSON string, e.g. json.dumps(idea), or the content of "
                                          "working_idea.json), call IdeaStandardizationTool again, and only then RunExperimentTool.",
                    })
                
                if missing_fields:
                    error_msg = (
                        f"Research idea is missing required AI-Scientist-v2 fields: {missing_fields}. "
                        f"The ExperimentationAgent MUST use IdeaStandardizationTool BEFORE calling RunExperimentTool. "
                        f"This ensures experiments use the correct models and datasets specified in the research idea, "
                        f"not generic defaults like DistilBERT and synthetic data."
                    )
                    import logging
                    logging.getLogger(__name__).error(f"ERROR: {error_msg}")
                    
                    # Return clear error instead of silently using wrong conversion
                    return json.dumps({
                        "status": "failure",
                        "summary": "Invalid research idea format - IdeaStandardizationTool was not used",
                        "error": error_msg,
                        "missing_fields": missing_fields,
                        "recommendation": "Use IdeaStandardizationTool to convert the idea before calling RunExperimentTool"
                    })
                
                # The code writer only sees the idea, which went through several rewrites: add the user's own words.
                # A copy, so that the package preflight below still judges the idea alone.
                requirements = user_task_text(self.workspace_dir)
                json.dump([{**idea_data, "User Requirements": requirements} if requirements else idea_data], f)
            
            # Extract idea name for logging directory
            idea_name = idea_data.get("Name", idea_data.get("Title", "unknown_idea"))
            idea_name = idea_name.replace(" ", "_").replace("/", "_")[:50]  # Sanitize

            # Preflight: refuse to start a multi-hour tree search on an interpreter that lacks a package the
            # idea depends on (seventh V100 run: 1.5 h of ModuleNotFoundError: torchvision).
            if os.environ.get("FREEPHDLABOR_SKIP_PREFLIGHT", "0") != "1":
                from .experiment_env import preflight
                check = preflight(json.dumps(idea_data))
                if not check["ok"]:
                    missing = list(check["missing_required"]) + list(check["missing_mentioned"])
                    return json.dumps({
                        "status": "preflight_failed",
                        "summary": (
                            f"Not launching the experiment: the experiment interpreter ({check['python']}) is missing "
                            f"{', '.join(missing)}. Nothing was run."
                        ),
                        "missing_packages": missing,
                        "missing_required": check["missing_required"],
                        "missing_mentioned_in_idea": check["missing_mentioned"],
                        "how_to_fix": (
                            "Call install_package(package=<name>) once per missing package (it only installs allow-listed "
                            "packages from the profile), then call RunExperimentTool again ONCE. If install_package refuses, "
                            "report the missing packages in your final answer; do not try to install via code."
                        ),
                        "results_directory": run_dir,
                    })

            # Check if we're in POC mode and use simplified config
            is_poc = os.environ.get('POC_MODE', 'false').lower() == 'true'
            if is_poc:
                config_template_path = os.path.join(self.ai_scientist_path, "bfts_config_poc.yaml")
                if not os.path.exists(config_template_path):
                    # Fall back to regular config if POC config doesn't exist
                    config_template_path = os.path.join(self.ai_scientist_path, "bfts_config.yaml")
            else:
                config_template_path = os.path.join(self.ai_scientist_path, "bfts_config.yaml")
            
            if not os.path.exists(config_template_path):
                return json.dumps({"status": "failure", "summary": f"Config template not found at {config_template_path}"})
            
            # Copy config and modify to use GPT-5 for all models
            config_path = os.path.join(run_dir, "bfts_config.yaml")
            shutil.copy(config_template_path, config_path)
            
            # Update config to use specified models (default to GPT-5)
            import yaml
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            
            # Set models for all configurations
            config['agent']['code']['model'] = code_model
            config['agent']['feedback']['model'] = feedback_model
            config['agent']['vlm_feedback']['model'] = vlm_model
            config['report']['model'] = report_model
            
            # Write updated config
            with open(config_path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False)
            
            # Log model configuration
            model_info = f"code={code_model}, feedback={feedback_model}, vlm={vlm_model}, report={report_model}"
            print(f"🤖 Configured AI-Scientist-v2 models: {model_info}")
            
            # Special note for GPT-5 models
            if any(model.startswith('gpt-5') for model in [code_model, feedback_model, vlm_model, report_model]):
                print(f"✨ GPT-5 models will use reasoning_effort='high' automatically")

            # 3. Execute AI-Scientist-v2
            # Auto-detect the correct python executable based on environment
            python_executable = self._get_python_executable()
            script_path = os.path.join(self.ai_scientist_path, "launch_scientist_bfts.py")
            cmd = [
                python_executable,
                script_path,
                "--load_ideas",
                idea_path,
                "--idea_idx",
                "0",
                "--debug",  # Enable debug mode to preserve all temporary files
                "--skip_writeup",  # Skip writeup stage to avoid LaTeX failures
                "--skip_review",   # Skip review stage since no writeup is generated
                "--end_stage", str(end_stage),  # ADD THIS LINE
                # Upstream defaults this to a proprietary model, which has no client in this fork.
                "--model_agg_plots", report_model,
            ]
            
            # Pass environment variables to subprocess
            env = os.environ.copy()
            # The tree search writes here when every attempt dies on the same missing module, then stops.
            env_failure_file = os.path.join(run_dir, "environment_failure.json")
            env["FREEPHDLABOR_ENV_FAILURE_FILE"] = env_failure_file
            # Figures are only saved. An inherited DISPLAY (ssh -X) made matplotlib open an X connection that
            # killed the experiment process when the SSH session ended.
            env["MPLBACKEND"] = "Agg"
            env.pop("DISPLAY", None)
            
            # Create log directory in workspace if available
            log_dir = None
            if self.workspace_dir:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                log_dir = os.path.join(
                    self.workspace_dir, 
                    "experimentation_agent",
                    f"{timestamp}_{idea_name}"
                )
                os.makedirs(log_dir, exist_ok=True)
                
                # Save the command that was run
                with open(os.path.join(log_dir, "command.txt"), "w") as f:
                    f.write(" ".join(cmd))
                
                # Save run directory info for reference
                with open(os.path.join(log_dir, "run_directory.txt"), "w") as f:
                    f.write(f"AI-Scientist-v2 working directory: {run_dir}\n")
                    f.write(f"Results will be in: {run_dir}/experiments/\n")
                
                print(f"📝 Log directory created: {log_dir}")
                print(f"🔬 AI-Scientist-v2 working directory: {run_dir}")
            
            # Run without capturing output - stream to terminal
            print(f"\n🚀 Starting AI-Scientist-v2 experiment...")
            print(f"   You will see real-time progress below:\n")
            
            returncode, stderr_tail = self._run_streaming(cmd, cwd=run_dir, env=env)

            if os.path.exists(env_failure_file):
                with open(env_failure_file, "r", encoding="utf-8") as f:
                    failure = json.load(f)
                failure.update({"results_directory": run_dir, "log_directory": log_dir})
                return json.dumps(failure)

            if returncode != 0:
                import glob

                error_line = next((ln for ln in reversed(stderr_tail) if ln.strip()), "")
                counts = [self._node_counts(d) for d in glob.glob(os.path.join(run_dir, "experiments", "*", "logs", "*-run"))]
                attempts, working = sum(c[0] for c in counts), sum(c[1] for c in counts)
                progress = (
                    f"after {attempts} attempts ({working} working)" if attempts else "before running any experiment"
                )
                return json.dumps({
                    "status": "failure",
                    "failure_kind": "runner_crash",
                    "summary": (
                        f"AI-Scientist-v2 script exited with code {returncode} {progress}. "
                        f"Last error: {error_line[:300]}"
                    ),
                    "error": error_line[:500],
                    "stderr_tail": stderr_tail[-25:],
                    "attempts": attempts,
                    "working_attempts": working,
                    "results_directory": run_dir,
                    "log_directory": log_dir,
                    "command": " ".join(cmd),
                    "recommendation": (
                        "This is a crash of the runner itself (import error, bad config, missing dependency), not a "
                        "failed experiment. Do not re-run with the same inputs; report the error line in your final answer. "
                        "The research idea is not the problem: do not propose a different one, and do not guess at causes "
                        "the error line does not state."
                        + (
                            f" {working} attempt(s) finished before the crash: their scripts, metrics and plots are in "
                            "the journal.json files and experiment_results folders under results_directory. Say so in "
                            "your final answer; do not state that there are no results."
                            if working else ""
                        )
                    ),
                })

            # 4. Parse and Return Results
            experiments_path = os.path.join(run_dir, "experiments")
            if not os.path.isdir(experiments_path) or not os.listdir(experiments_path):
                return json.dumps({
                    "status": "failure",
                    "summary": "AI-Scientist-v2 did not produce an experiment directory.",
                    "results_directory": run_dir,
                    "log_directory": log_dir,
                    "note": "Check terminal output above for details"
                })

            exp_dir_name = os.listdir(experiments_path)[0]
            exp_dir = os.path.join(experiments_path, exp_dir_name)
            
            # Find the latest run directory (highest index)
            logs_dir = os.path.join(exp_dir, "logs")
            if not os.path.isdir(logs_dir):
                return json.dumps({
                    "status": "failure",
                    "summary": f"Logs directory not found: {logs_dir}",
                    "results_directory": exp_dir,
                    "log_directory": log_dir,
                    "note": "AI-Scientist-v2 may not have completed properly"
                })
            
            # Find all run directories and select the latest one
            run_dirs = [d for d in os.listdir(logs_dir) if d.endswith('-run') and os.path.isdir(os.path.join(logs_dir, d))]
            if not run_dirs:
                return json.dumps({
                    "status": "failure", 
                    "summary": f"No run directories found in {logs_dir}",
                    "results_directory": exp_dir,
                    "log_directory": log_dir,
                    "note": "Expected to find directories like '0-run', '1-run', etc."
                })
            
            # Get the latest run (highest index)
            latest_run = max(run_dirs, key=lambda x: int(x.split('-')[0]))
            attempts, working = self._node_counts(os.path.join(logs_dir, latest_run))
            if attempts and not working:
                # The runner exits normally when stage 1 uses up its attempts; that is not a result to write up.
                return json.dumps({
                    "status": "failure",
                    "failure_kind": "no_working_experiment",
                    "summary": (
                        f"The tree search made {attempts} attempts and none of the generated scripts produced a valid "
                        "result. There are no experimental results."
                    ),
                    "attempts": attempts,
                    "results_directory": exp_dir,
                    "log_directory": log_dir,
                    "recommendation": (
                        "Report this failure. Do not describe or estimate results. The generated scripts and their "
                        "errors are in the journal.json files under the results directory."
                    ),
                })
            summary_path = os.path.join(logs_dir, latest_run, "research_summary.json")
            if not os.path.exists(summary_path):
                return json.dumps({
                    "status": "failure",
                    "summary": f"research_summary.json not found in {os.path.join(logs_dir, latest_run)}",
                    "results_directory": exp_dir,
                    "log_directory": log_dir,
                    "latest_run": latest_run,
                    "note": "Check terminal output above for details"
                })

            with open(summary_path, "r") as f:
                research_summary = json.load(f)
            if not isinstance(research_summary, dict) or "best node" not in research_summary:
                # A run limited with end_stage wrote `null` here before the runner filled it from the last stage.
                research_summary = {}
                for name in ("baseline_summary.json", "draft_summary.json"):
                    try:
                        with open(os.path.join(logs_dir, latest_run, name), "r") as f:
                            candidate = json.load(f)
                    except (OSError, ValueError):
                        continue
                    if isinstance(candidate, dict) and "best node" in candidate:
                        research_summary = candidate
                        break
            best_node = research_summary.get("best node")
            if not isinstance(best_node, dict):
                return json.dumps({
                    "status": "failure",
                    "failure_kind": "no_summary",
                    "summary": (
                        f"The tree search finished ({working} working of {attempts} attempts) but wrote no summary of "
                        "the best attempt. The results themselves are on disk."
                    ),
                    "attempts": attempts,
                    "working_attempts": working,
                    "results_directory": exp_dir,
                    "log_directory": log_dir,
                    "recommendation": (
                        "Do not re-run. Report this in your final answer and name the results directory: scripts, "
                        "metrics and plots are in its journal.json files and experiment_results folders."
                    ),
                })

            # The script that the results stand on (the aggregation node only holds a placeholder)
            best_code = best_node.get("code")

            best_code_path = None
            if best_code:
                best_code_path = os.path.join(exp_dir, "logs", "best_code.py")
                with open(best_code_path, "w") as f:
                    f.write(best_code)

            # Copy comprehensive experiment results to workspace if available
            if self.workspace_dir and log_dir:
                # If run_dir is already in workspace, results are accessible - just create symlinks
                if run_dir.startswith(self.workspace_dir):
                    print(f"📁 Experiment results already in workspace: {exp_dir}")
                    # Create a convenient symlink in the log directory
                    symlink_path = os.path.join(log_dir, "experiment_results")
                    try:
                        if not os.path.exists(symlink_path):
                            os.symlink(exp_dir, symlink_path)
                        print(f"🔗 Created symlink to experiment results: {symlink_path}")
                    except OSError as e:
                        print(f"⚠️  Could not create symlink: {e}")
                else:
                    # Fallback: Copy results if they're outside workspace
                    logs_dir = os.path.join(exp_dir, "logs", "0-run")
                    if os.path.exists(logs_dir):
                        summary_files = ["draft_summary.json", "baseline_summary.json", 
                                       "research_summary.json", "ablation_summary.json"]
                        for summary_file in summary_files:
                            src_path = os.path.join(logs_dir, summary_file)
                            if os.path.exists(src_path):
                                dst_path = os.path.join(log_dir, summary_file)
                                shutil.copy2(src_path, dst_path)
                                print(f"📋 Copied {summary_file} to workspace")
                    
                    # Copy the entire experiment directory for complete results
                    workspace_exp_dir = os.path.join(log_dir, "full_experiment_results")
                    try:
                        shutil.copytree(exp_dir, workspace_exp_dir, dirs_exist_ok=True)
                        print(f"📁 Copied full experiment results to workspace")
                    except Exception as e:
                        print(f"⚠️  Warning: Could not copy full experiment results: {e}")
                
                # Save the experiment path for reference
                with open(os.path.join(log_dir, "experiment_path.txt"), "w") as f:
                    f.write(f"Experiment directory: {exp_dir}\n")
                    f.write(f"Run directory: {run_dir}\n")
                    f.write(f"Results are accessible within workspace\n")

            # Code and plotting code stay in the files: the full summary is tens of thousands of characters and
            # would fill the agent's context.
            run_log_dir = os.path.join(exp_dir, "logs", latest_run)
            skip = {"best node", "best node with different seeds", "aggregated results of nodes with different seeds",
                    "stage", "attempts", "working_attempts", "note"}
            stage_summary = {k: v for k, v in research_summary.items() if k not in skip}
            seeds = research_summary.get("best node with different seeds") or []
            roots = (run_dir, run_log_dir, exp_dir)
            return json.dumps({
                "status": "success",
                "summary": (
                    f"The experiment ran: {working} working of {attempts} attempts in stage "
                    f"{research_summary.get('stage', 'unknown')}. Results are below and in the files listed."
                ),
                "stage": research_summary.get("stage"),
                "attempts": attempts,
                "working_attempts": working,
                "best_result": self._brief(best_node, roots=roots),
                "seed_runs": [
                    {k: v for k, v in (self._brief(n, output_chars=1500, roots=roots) or {}).items()
                     if k in ("metric", "script_output", "exp_results_dir")}
                    for n in seeds
                ],
                "stage_summary": stage_summary or None,
                "results_directory": exp_dir,
                "log_directory": log_dir,
                "best_code_path": best_code_path,
                "summary_files": [
                    os.path.join(run_log_dir, n) for n in
                    ("research_summary.json", "draft_summary.json", "baseline_summary.json", "ablation_summary.json")
                    if os.path.exists(os.path.join(run_log_dir, n))
                ],
                "next_step": (
                    "Do not call RunExperimentTool again. In a new step, write your final_answer from best_result: "
                    "quote the numbers in script_output and metric exactly, name the plot files, and give "
                    "results_directory and best_code_path. If the numbers look implausible, say so; do not correct them."
                ),
            }, default=str)

        except Exception as e:
            python_executable = self._get_python_executable()
            return json.dumps({
                "status": "failure",
                "summary": f"An error occurred in RunExperimentTool: {str(e)}",
                "results_directory": run_dir,
                "python_executable_used": python_executable,
                "error_type": "execution_failure",
                "next_steps": [
                    "The experimental execution failed due to environment or configuration issues",
                    "Consider creating a detailed implementation plan instead of running experiments",
                    "Focus on theoretical analysis and methodology design",
                    "Clearly report this as a limitation in any research output"
                ],
                "important_note": "DO NOT generate synthetic experimental results. Report the failure honestly and focus on methodology and theoretical contributions."
            }) 
