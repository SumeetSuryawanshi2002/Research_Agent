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
        kwargs["final_answer_checks"] = list(kwargs.get("final_answer_checks") or []) + [answer_written_after_result]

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
        return task, None

    def after_delegation(self, report: str) -> str:
        result = self._run_tool.last_success
        if not result:
            return report
        return f"{report}\n\n{experiment_files_block(result)}"
