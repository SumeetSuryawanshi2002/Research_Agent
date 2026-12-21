"""
ResourcePreparationAgent implementation using smolagents framework.
Simplified agent for comprehensive experimental resource organization.
"""

import os
from typing import Optional
from .base_research_agent import BaseResearchAgent

from ..toolkits.writeup.citation_search_tool import CitationSearchTool
from ..toolkits.writeup.vlm_document_analysis_tool import VLMDocumentAnalysisTool
from ..toolkits.general_tools.file_editing.file_editing_tools import (
    SeeFile, CreateFileWithContent, ModifyFile, ListDir, SearchKeyword, DeleteFileOrFolder
)
from ..toolkits.general_tools.file_editing.experiment_linker_tool import ExperimentLinkerTool

from ..prompts.resource_preparation_instructions import get_resource_preparation_system_prompt
from ..paper_workspace import (
    BIBLIOGRAPHY_FILE, INVENTORY_FILE, NOT_STARTED, PAPER_WORKSPACE, missing_deliverables,
    prepare_paper_workspace, status_block,
)


def deliverables_exist(final_answer, memory, agent=None):
    """final_answer check: the answer is accepted only when the files it is about are on disk.

    Twelfth run: "Successfully organized experimental resources ... Verified the successful creation of all
    required files" was written in the same code block as the work, and none of the files existed.
    """
    workspace = getattr(agent, "workspace_dir", None)
    if not workspace:
        return True
    missing = missing_deliverables(workspace)
    if missing:
        raise ValueError(
            "final_answer NOT accepted: the paper workspace is incomplete. Missing: " + "; ".join(missing)
            + ". Do the missing part with one tool call per step, then answer. A search that finds nothing still "
            f"creates {PAPER_WORKSPACE}/{BIBLIOGRAPHY_FILE} (empty), which is accepted if your answer says that no "
            "citations could be retrieved; a claim that files exist is not."
        )
    return True


class ResourcePreparationAgent(BaseResearchAgent):
    """
    Agent for comprehensive experimental resource organization.
    Locates experiment results, creates complete file inventories, and prepares bibliography.
    """

    def __init__(self, model, workspace_dir: Optional[str] = None, **kwargs):
        """Initialize ResourcePreparationAgent with minimal essential tools."""
        if workspace_dir:
            workspace_dir = os.path.abspath(workspace_dir)

        if workspace_dir:
            self.agent_folder = os.path.join(workspace_dir, "resource_preparation_agent")
            os.makedirs(self.agent_folder, exist_ok=True)

        from ..toolkits.model_utils import get_raw_model
        raw_model = get_raw_model(model)

        tools = [
            ExperimentLinkerTool(working_dir=workspace_dir),
            CitationSearchTool(working_dir=workspace_dir),
            VLMDocumentAnalysisTool(model=raw_model, working_dir=workspace_dir),
        ]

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

        system_prompt = get_resource_preparation_system_prompt(
            tools=tools,
            managed_agents=None
        )

        default_imports = ['json', 'os', 'subprocess', 'tempfile', 'shutil', 'pathlib', 'glob', 'numpy', 'pandas']
        passed_imports = kwargs.pop('additional_authorized_imports', [])
        combined_imports = list(set(default_imports + passed_imports))
        kwargs["final_answer_checks"] = list(kwargs.get("final_answer_checks") or []) + [deliverables_exist]

        super().__init__(
            model=model,
            agent_name="resource_preparation_agent",
            workspace_dir=workspace_dir,
            tools=tools,
            additional_authorized_imports=combined_imports,
            max_steps=50,
            **kwargs
        )

        # Set system prompt after initialization (correct smolagents pattern)
        self.prompt_templates["system_prompt"] = system_prompt
        
        # Resume memory if possible
        self.resume_memory()

    def before_delegation(self, task: str, kwargs: dict):
        """Find and link the experiment, copy the templates and write the inventory before the model starts."""
        if not self.workspace_dir:
            return task, None
        hints = [v for v in (kwargs.get("additional_args") or {}).values() if isinstance(v, str)]
        state = prepare_paper_workspace(self.workspace_dir, hints)
        if not state["ready"]:
            return task, (
                f"{NOT_STARTED}: there is no finished experiment to prepare a paper from. {state['error']} "
                "Nothing was created. Do not call writeup_agent, reviewer_agent or proofreading_agent: run "
                "experimentation_agent first, or report honestly that the project has no results."
            )
        entries = state["bibliography_entries"]
        task += (
            "\n\n## PAPER WORKSPACE (prepared automatically before you started; do not redo it)\n"
            f"- Experiment folder found: {state['experiment_dir']}\n"
            f"- Available at {state['link']}/ ({state['operation']}). Path arguments from the manager were checked "
            "against the disk; ignore any that differ from this.\n"
            f"- Inventory with the results, every file and every plot: {state['inventory']} (already written)\n"
            f"- LaTeX templates copied: {', '.join(state['templates']) or 'none found'}\n"
            f"- {PAPER_WORKSPACE}/{BIBLIOGRAPHY_FILE}: "
            + ("NOT written yet. This is your job." if entries < 0 else f"{entries} entries so far.")
            + "\nYour work starts at step 1 of your instructions: read the inventory, then build the bibliography."
        )
        return task, None

    def after_delegation(self, report: str) -> str:
        if not self.workspace_dir:
            return report
        return f"{report}\n\n{status_block(self.workspace_dir)}"