"""
ManagerAgent implementation using smolagents framework.
Orchestrates IdeationAgent and other agents in the multi-agent system.
"""

import os
from typing import List
from .base_research_agent import BaseResearchAgent

from .reviewer_agent import ReviewerAgent
from .ideation_agent import IdeationAgent
from .experimentation_agent import ExperimentationAgent
from .resource_preparation_agent import ResourcePreparationAgent
from .writeup_agent import WriteupAgent
from ..toolkits.general_tools.file_editing.file_editing_tools import (
    SeeFile,
    CreateFileWithContent,
    ModifyFile,
    ListDir,
    SearchKeyword,
    DeleteFileOrFolder,
)
from ..prompts.manager_instructions import get_manager_system_prompt


class ManagerAgent(BaseResearchAgent):
    """
    A manager agent that orchestrates other agents in the AI scientist system.
    This agent decides which specialist agent to use to accomplish a task.

    Workflow Intelligence:
    - Automatically delegates idea generation to IdeationAgent
    - Delegates experiment execution to ExperimentationAgent
    - Delegates paper writing to WriteupAgent
    - Handles failures gracefully without generating synthetic results
    - Manages workspace coordination between agents
    """

    # How often a final answer is refused for the same unfinished stage before it is accepted as it is.
    MAX_PIPELINE_REFUSALS = 2

    def __init__(
        self, model, interpreter, workspace_dir=None, managed_agents=None, **kwargs
    ):
        """
        Initialize the ManagerAgent.

        Args:
            model: The LLM model to use for the agent.
            interpreter: Code interpreter for the agent.
            workspace_dir: Optional workspace directory for agent coordination.
            managed_agents: Optional list of pre-initialized agents to manage.
                          If None, will create default agents internally.
            **kwargs: Additional arguments passed to BaseResearchAgent.
        """
        # Store the interpreter for later use (BaseResearchAgent will handle workspace executor)
        self.interpreter = interpreter

        # Create inter-agent messages folder (specific to ManagerAgent)
        if workspace_dir:
            os.makedirs(
                os.path.join(workspace_dir, "inter_agent_messages"), exist_ok=True
            )

        # Use provided managed agents or create them if not provided
        if managed_agents is not None:
            # Use pre-initialized agents (recommended approach)
            self.managed_agents = managed_agents
        else:
            # Fallback: Create agents internally (legacy behavior)
            # Essential imports for tool-centric agents (shared across all agents)
            essential_imports = kwargs.get("additional_authorized_imports", [])

            # Create managed agents for delegation - they will initialize their own file editing tools
            # Note: Managed agents will get their own logging wrappers in their constructors
            from ..prompts.ideation_instructions import get_ideation_system_prompt
            ideation_agent = IdeationAgent(
                model=model,  # Pass original model, they'll wrap it themselves
                workspace_dir=workspace_dir,
                name="ideation_agent",
                description=f"""A specialist agent for generating, refining, and evaluating research ideas.

--- SYSTEM INSTRUCTIONS ---
{get_ideation_system_prompt()}
--- END SYSTEM INSTRUCTIONS ---""",
                additional_authorized_imports=essential_imports,
            )

            from ..prompts.experimentation_instructions import get_experimentation_system_prompt
            experimentation_agent = ExperimentationAgent(
                model=model,  # Pass original model, they'll wrap it themselves
                workspace_dir=workspace_dir,
                name="experimentation_agent",
                description=f"""A specialist agent for running experiments and analyzing results using RunExperimentTool.

--- SYSTEM INSTRUCTIONS ---
{get_experimentation_system_prompt()}
--- END SYSTEM INSTRUCTIONS ---""",
                additional_authorized_imports=essential_imports,
            )

            from ..prompts.writeup_instructions import get_writeup_system_prompt
            writeup_agent = WriteupAgent(
                model=model,  # Pass original model, they'll wrap it themselves
                workspace_dir=workspace_dir,
                name="writeup_agent",
                description=f"""A specialist agent for academic paper writing that works with pre-organized resources from ResourcePreparationAgent.

--- SYSTEM INSTRUCTIONS ---
{get_writeup_system_prompt(tools=[], managed_agents=None)}
--- END SYSTEM INSTRUCTIONS ---""",
                additional_authorized_imports=essential_imports,
            )

            from ..prompts.resource_preparation_instructions import get_resource_preparation_system_prompt
            resource_preparation_agent = ResourcePreparationAgent(
                model=model,  # Pass original model, they'll wrap it themselves
                workspace_dir=workspace_dir,
                name="resource_preparation_agent",
                description=f"""Prepares the paper workspace for WriteupAgent after an experiment has finished.

Done by code before the agent starts, with no path arguments needed: the newest experiment with results is found
on disk, linked at paper_workspace/experiment_data/, the LaTeX templates are copied, and
paper_workspace/structure_analysis.txt is written (results, every file, every plot). The agent itself builds the
bibliography paper_workspace/references.bib with CitationSearchTool.

Its report ends with a "PAPER WORKSPACE STATUS" block read from disk. If no experiment has finished, it answers
"NOT STARTED" at once.

--- SYSTEM INSTRUCTIONS ---
{get_resource_preparation_system_prompt()}
--- END SYSTEM INSTRUCTIONS ---""",
                additional_authorized_imports=essential_imports,
            )

            from ..prompts.reviewer_instructions import get_reviewer_system_prompt
            reviewer_agent = ReviewerAgent(
                model=model,  # Pass original model, they'll wrap it themselves
                workspace_dir=workspace_dir,
                name="reviewer_agent",
                description=f"""A specialist agent for peer-reviewing AI research paper.

--- SYSTEM INSTRUCTIONS ---
{get_reviewer_system_prompt()}
--- END SYSTEM INSTRUCTIONS ---""",
                additional_authorized_imports=essential_imports,
            )

            self.managed_agents = [ideation_agent, experimentation_agent, resource_preparation_agent, writeup_agent, reviewer_agent]

        # Build dynamic agent list for prompt
        available_agents = [agent.name for agent in self.managed_agents]

        # Initialize file editing tools for ManagerAgent
        file_editing_tools = []
        if workspace_dir:
            file_editing_tools = [
                SeeFile(working_dir=workspace_dir),
                CreateFileWithContent(working_dir=workspace_dir),
                ModifyFile(working_dir=workspace_dir),
                ListDir(working_dir=workspace_dir),
                SearchKeyword(working_dir=workspace_dir),
                DeleteFileOrFolder(working_dir=workspace_dir),
            ]

        tools: List = file_editing_tools

        # Generate complete system prompt using template
        system_prompt = get_manager_system_prompt(
            tools=tools, managed_agents=self.managed_agents
        )

        # The one decision that ends a run is checked by code. Sixteenth run and the runs before it: the stages
        # worked, and the manager ended the project with stages left, each time on its reading of a report
        # (a paper with a defect, a write-up that had not started). Whether a stage's input exists and whether
        # the stage was called are facts; a final answer that leaves such a stage out is refused, with the call
        # to make. Bounded, so that a stage that cannot run does not hold the run open. The refusals are counted
        # per (stage, how often its agent has run): a final answer given again after the stage was called and
        # stopped with an error is a new situation, not the third repetition of the old one.
        self._pipeline_refusals = {}

        def pipeline_is_finished(final_answer, memory, agent=None):
            if not self.workspace_dir:
                return True
            try:
                agents = self.managed_agents if isinstance(self.managed_agents, dict) else {}
                stage = self.open_stage()
            except Exception as e:  # noqa: BLE001 - a check that cannot run must not hold the answer back
                print(f"⚠️  The pipeline check could not run ({e}); the final answer is accepted.")
                return True
            if stage is None or stage["agent"] not in agents:
                return True
            key = self._refusal_key(stage["agent"])
            count = self._pipeline_refusals.get(key, 0) + 1
            self._pipeline_refusals[key] = count
            if count > self.MAX_PIPELINE_REFUSALS:
                print(f"⚠️  Final answer accepted with a stage open ({stage['reason']}); "
                      f"{self.MAX_PIPELINE_REFUSALS} refusals were given.")
                return True
            raise ValueError(
                f"The project is not finished: {stage['reason']}. Your final answer was NOT accepted. Call the "
                f"agent now, alone in a code block:\n\nreport = {stage['agent']}(task=\"{stage['task']}\")\n"
                "print(report)\n\nThen go on as operating rule 13 says and give your final answer after the last "
                "stage. Only if the user's request itself says to stop before this stage, call final_answer "
                f"again and say so. (Refusal {count} of {self.MAX_PIPELINE_REFUSALS}.)"
            )

        kwargs["final_answer_checks"] = [pipeline_is_finished] + list(kwargs.get("final_answer_checks") or [])

        super().__init__(
            model=model,  # Pass original model, BaseResearchAgent will handle logging
            agent_name="manager_agent",
            workspace_dir=workspace_dir,
            tools=tools,
            managed_agents=self.managed_agents,
            **kwargs
        )

        # Set system prompt after initialization (correct smolagents pattern)
        self.prompt_templates["system_prompt"] = system_prompt

    # The run method is inherited from the parent CodeAgent and is what should be called
    # to execute a task. It uses the LLM to reason and create a plan.
    
        # Resume memory if possible
        self.resume_memory()

    # ---- the end of the pipeline, as code sees it ----------------------------------------------------------------

    def _refusal_key(self, name: str) -> tuple:
        """(agent, number of times it has run): what the refusals of a final answer are counted by."""
        agents = self.managed_agents if isinstance(self.managed_agents, dict) else {}
        return name, getattr(agents.get(name), "runs", 0)

    def open_stage(self, also_called=()):
        """The stage that should still run before the project ends, or None (see run_state.unfinished_stage).

        An agent has had its chance when it ran and answered, or ran as often as allowed after an error
        (BaseResearchAgent.had_its_chance); a call that code refused before the agent started is none.
        `also_called`: agents to count as called whatever they say.
        """
        from ..run_state import unfinished_stage
        agents = self.managed_agents if isinstance(self.managed_agents, dict) else {}
        called, stopped = set(also_called), {}
        for name, worker in agents.items():
            chance = getattr(worker, "had_its_chance", None)
            if chance is None:                       # not one of this project's agents: called is called
                chance = getattr(worker, "delegations", 0) > 0
            if chance:
                called.add(name)
            elif getattr(worker, "failures", 0):
                stopped[name] = getattr(worker, "last_error", None) or "an error"
        return unfinished_stage(self.workspace_dir, called, stopped)

    def finish_pipeline_by_code(self):
        """Call, in code, the stages after the experiment that the manager's run left open.

        Returns [(agent name, its report)], empty when nothing was open. The manager's final answer is checked
        by `pipeline_is_finished`, but a run can end without a final answer that passed that check: the manager
        used all its steps, the loop guard ended it, or one of its own model calls failed. The stages after
        the experiment need no decision (their input is a file on disk), so code calls them in order, each as
        often as the manager could have. A stage the manager left out on purpose is not run: it never called
        the stage and gave its final answer again after every refusal, which is what it is told to do when the
        user's request ends earlier. A stage it did call (and whose call stopped with an error, or was made
        before the stage's input existed) was wanted, and is run.
        """
        ran = []
        if not self.workspace_dir or not isinstance(self.managed_agents, dict):
            return ran
        counted = set()
        for _ in range(2 * len(self.managed_agents) + 2):
            try:
                stage = self.open_stage(counted)
            except Exception as e:  # noqa: BLE001
                print(f"⚠️  The state of the pipeline could not be read ({e}); no stage is run by code.")
                break
            if stage is None or stage["agent"] not in self.managed_agents:
                break
            name = stage["agent"]
            worker = self.managed_agents[name]
            never_called = getattr(worker, "delegations", 0) == 0
            if never_called and self._pipeline_refusals.get(self._refusal_key(name), 0) > self.MAX_PIPELINE_REFUSALS:
                print(f"⏭️  {name} is left out: the manager never called it and ended the project without it "
                      f"after {self.MAX_PIPELINE_REFUSALS} refusals.")
                break
            print(f"\n▶️  The manager's run ended and a stage is open: {stage['reason']}. Code calls {name} now.")
            runs_before = getattr(worker, "runs", None)
            try:
                report = str(worker(task=stage["task"]))
            except Exception as e:  # noqa: BLE001 - an agent that is not one of ours may raise
                report = f"{name} could not be run by code: {type(e).__name__}: {e}"
                counted.add(name)
            if not hasattr(worker, "had_its_chance") or getattr(worker, "runs", None) == runs_before:
                counted.add(name)        # it did not start (refused by its own check): a second call changes nothing
            ran.append((name, report))
        return ran
