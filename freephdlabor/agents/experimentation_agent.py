"""
ExperimentationAgent implementation using smolagents framework.
Minimal implementation focused on running experiments via RunExperimentTool.
Designed to be managed by ManagerAgent for delegation-based workflow.
"""

import os
from typing import Optional
from .base_research_agent import BaseResearchAgent

from ..toolkits.run_experiment_tool import RunExperimentTool
from ..toolkits.idea_standardization_tool import IdeaStandardizationTool
from ..toolkits.install_package_tool import InstallPackageTool
from ..toolkits.general_tools.file_editing.file_editing_tools import (
    SeeFile, CreateFileWithContent, ModifyFile, ListDir, SearchKeyword, DeleteFileOrFolder
)
from ..prompts.experimentation_instructions import get_experimentation_system_prompt


def answer_written_after_result(final_answer, memory, agent=None):
    """final_answer check: the answer must come in a later step than the RunExperimentTool call it reports on."""
    tool = (getattr(agent, "tools", None) or {}).get("RunExperimentTool")
    if tool is not None and getattr(tool, "called_this_step", False):
        raise ValueError(
            "final_answer was called in the same code block as RunExperimentTool, so it was written before the "
            "result was known. It was NOT accepted. The tool's result is printed above: read it, then call "
            "final_answer alone in your next step and report what that result says. Do not call RunExperimentTool "
            "again; a repeated call returns the same result."
        )
    return True


MAX_NO_RUN_REFUSALS = 2


def experiment_was_run(final_answer, memory, agent=None):
    """final_answer check: an answer without any call of RunExperimentTool has nothing to report.

    Fourteenth run: "Experiment analysis complete. The experiment design is sound" after eight steps in which
    RunExperimentTool was never called. The answer is refused twice with the call to make; the third is
    accepted, and the report then carries a status block that says no experiment was run.
    """
    tool = getattr(agent, "_run_tool", None)
    if tool is None or tool.calls > 0 or getattr(agent, "_results_existed", False):
        return True
    if agent._no_run_refusals >= MAX_NO_RUN_REFUSALS:
        return True
    agent._no_run_refusals += 1
    raise ValueError(
        "final_answer NOT accepted: RunExperimentTool has not been called in this task, so no experiment was "
        "run and there is nothing to report. A description of the planned experiment is not a result.\n"
        "Your tools are Python functions that ALREADY EXIST in this environment. They are not modules: never "
        "write `import` or `from ... import` for a tool, call it directly. In your next code block write "
        "exactly this and nothing else:\n"
        "idea = see_file(filename=\"working_idea.json\")\n"
        "result = RunExperimentTool(idea_json=idea, end_stage=1)\n"
        "print(result)\n"
        "(use the end_stage your task names). Then read the printed result and report it with final_answer in a "
        f"later block. This was refusal {agent._no_run_refusals} of {MAX_NO_RUN_REFUSALS}."
    )


def experiment_status_block(tool) -> str:
    """For a report without results: what happened, checked in code, and what the manager should do."""
    lines = ["## EXPERIMENT STATUS (checked automatically, not written by the agent)"]
    if tool.calls == 0:
        lines += [
            "- RunExperimentTool was never called in this delegation: NO EXPERIMENT WAS RUN. Whatever the text "
            "above says, there are no results, no plots and no files.",
            "- This is a failure of the agent, not of the idea or the environment. Call experimentation_agent "
            "ONCE more with the same task and add this sentence: \"Call RunExperimentTool directly; tools are "
            "functions that already exist and are never imported.\" If that report also has no EXPERIMENT FILES "
            "block, write an honest final answer.",
        ]
    else:
        failure = tool.last_failure or {}
        reason = failure.get("failure_kind") or failure.get("status") or "unknown"
        detail = " ".join(str(failure.get("error") or failure.get("message") or "").split())[:300]
        lines.append(
            f"- RunExperimentTool was called {tool.calls} time(s) and none finished with results "
            f"(last outcome: {reason}{'; ' + detail if detail else ''})."
        )
    lines.append(
        "- Do not call resource_preparation_agent, writeup_agent, reviewer_agent or proofreading_agent: they "
        "need a finished experiment."
    )
    return "\n".join(lines)


def experiment_files_block(result: dict) -> str:
    """Locations of a finished experiment, taken from RunExperimentTool's result (not from the model's text).

    Twelfth run: the agent's answer named two plot files and no folder. The manager then sent the next agent
    to an invented "experiment_results/".
    """
    lines = ["## EXPERIMENT FILES (attached automatically from the tool result; use these exact paths)"]
    for label, key in (("Results folder", "results_directory"), ("Script of the best attempt", "best_code_path")):
        if result.get(key):
            lines.append(f"- {label}: {result[key]}")
    for path in (result.get("best_result") or {}).get("plot_paths") or []:
        lines.append(f"- Plot: {path}")
    for path in result.get("summary_files") or []:
        lines.append(f"- Summary: {path}")
    lines.append(
        "- Next stage: resource_preparation_agent finds this folder by itself; do not pass it a path you typed."
    )
    return "\n".join(lines)


class ExperimentationAgent(BaseResearchAgent):
    """
    An agent specialized in running experiments and analyzing results.
    
    Design Philosophy:
    - Minimal implementation focused on experiment execution
    - Uses RunExperimentTool as primary capability
    - Workspace-aware for file-based collaboration
    - Designed to be managed by ManagerAgent
    
    Workflow Process:
    1. Receive experiment task from ManagerAgent
    2. Read research idea from workspace files if needed
    3. Execute experiments using RunExperimentTool
    4. Save results to workspace for other agents
    5. Report completion back to ManagerAgent
    """
    
    receives_user_task = True

    def __init__(self, model, workspace_dir: Optional[str] = None, **kwargs):
        """
        Initialize the ExperimentationAgent.
        
        Args:
            model: The LLM model to use for the agent
            workspace_dir: Directory for workspace operations
            **kwargs: Additional arguments passed to BaseResearchAgent
        """
        # Convert workspace_dir to absolute path immediately to prevent nested directory issues
        if workspace_dir:
            workspace_dir = os.path.abspath(workspace_dir)
            
        # Legacy compatibility: set agent_folder for any code that might reference it
        if workspace_dir:
            self.agent_folder = os.path.join(workspace_dir, "experimentation_agent")
        
        # Initialize tools - minimal set focused on experimentation
        # NOTE: Tools get raw model for efficiency, agents use LoggingLiteLLMModel for decision tracking
        from ..toolkits.model_utils import get_raw_model
        raw_model = get_raw_model(model)
        
        tools = [
            IdeaStandardizationTool(model=raw_model),  # Standardize research ideas before experiments (use raw model)
            RunExperimentTool(workspace_dir=workspace_dir),  # Primary tool for experiment execution
            InstallPackageTool(workspace_dir=workspace_dir),  # Allow-listed package installs when preflight/runner report a missing module
        ]
        
        # Add file editing tools if workspace_dir is provided
        if workspace_dir:
            file_editing_tools = [
                SeeFile(working_dir=workspace_dir),
                CreateFileWithContent(working_dir=workspace_dir),
                ModifyFile(working_dir=workspace_dir),
                ListDir(working_dir=workspace_dir),
                SearchKeyword(working_dir=workspace_dir),
                DeleteFileOrFolder(working_dir=workspace_dir),
            ]
            tools.extend(file_editing_tools)
        
        # Generate complete system prompt using template
        system_prompt = get_experimentation_system_prompt(
            tools=tools,
            managed_agents=None  # ExperimentationAgent typically doesn't manage other agents
        )
        
        # The eleventh V100 run put RunExperimentTool and final_answer in one code block: the answer ("the experiment
        # failed") was written before the second, two-hour launch had even started. Refuse such an answer, and clear
        # the tool's flag when a step ends.
        run_tool = next(t for t in tools if isinstance(t, RunExperimentTool))

        def _step_ended(memory_step, agent=None):
            run_tool.called_this_step = False

        kwargs["step_callbacks"] = list(kwargs.get("step_callbacks") or []) + [_step_ended]
        kwargs["final_answer_checks"] = list(kwargs.get("final_answer_checks") or []) + [
            answer_written_after_result, experiment_was_run]
        self._no_run_refusals = 0
        self._results_existed = False

        self._run_tool = run_tool

        # Initialize BaseResearchAgent with specialized tools
        super().__init__(
            model=model,  # Pass original model, BaseResearchAgent will handle logging
            agent_name="experimentation_agent",
            workspace_dir=workspace_dir,
            tools=tools,
            **kwargs
        )

        # Set system prompt after initialization (correct smolagents pattern)
        self.prompt_templates["system_prompt"] = system_prompt
        
        # Resume memory if possible
        self.resume_memory()

    def before_delegation(self, task: str, kwargs: dict):
        self._run_tool.last_success = None  # only a result of THIS delegation is attached to its report
        self._run_tool.last_failure = None
        self._run_tool.calls = 0
        self._no_run_refusals = 0
        # A task about results that already exist (a question, a second look) needs no new run
        from ..paper_workspace import find_experiment_dir, has_results
        try:
            existing = find_experiment_dir(self.workspace_dir) if self.workspace_dir else None
            self._results_existed = bool(existing and has_results(existing))
        except Exception:
            self._results_existed = False
        if any(r.get("status") == "success" for r in self._run_tool._finished.values()):
            self._results_existed = True     # an experiment finished earlier in this session
        return task, None

    def after_delegation(self, report: str) -> str:
        result = self._run_tool.last_success
        if result:
            return f"{report}\n\n{experiment_files_block(result)}"
        if self._results_existed:
            return report
        return f"{report}\n\n{experiment_status_block(self._run_tool)}"
