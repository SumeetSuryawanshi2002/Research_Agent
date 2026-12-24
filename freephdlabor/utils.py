import json
import os
import re
from typing import Optional

def extract_content_between_markers(response: str, start_marker: str, end_marker: str) -> Optional[str]:
    """
    Extract content between specified start and end markers from a response string.
    
    Args:
        response: The raw response string to extract content from
        start_marker: The starting marker/delimiter
        end_marker: The ending marker/delimiter
        
    Returns:
        Extracted content as string, or None if not found
    """
    try:
        # Build regex pattern to find content between markers
        # Escape special regex characters in markers
        start_escaped = re.escape(start_marker)
        end_escaped = re.escape(end_marker)
        
        # Pattern to match content between start and end markers
        pattern = f"{start_escaped}(.*?){end_escaped}"
        matches = re.findall(pattern, response, re.DOTALL)
        
        if matches:
            # Return the first match, stripped of whitespace
            return matches[0].strip()
        
        return None
        
    except Exception as e:
        return None

# Legacy proprietary router lives in legacy_models; re-exported for backwards compatibility
from freephdlabor.legacy_models import AVAILABLE_MODELS, create_model  # noqa: E402,F401

from freephdlabor.agents.manager_agent import ManagerAgent
from freephdlabor.agents.ideation_agent import IdeationAgent
from freephdlabor.agents.experimentation_agent import ExperimentationAgent
from freephdlabor.agents.writeup_agent import WriteupAgent
from freephdlabor.interpreters import WorkspacePythonExecutor
from freephdlabor.agents.reviewer_agent import ReviewerAgent
from freephdlabor.agents.proofreading_agent import ProofreadingAgent

# The manager coordinates; it must not be able to run experiments inline. Keep its interpreter to
# file/JSON/YAML utilities even if the workers get more.
MANAGER_AUTHORIZED_IMPORTS = [
    "json", "os", "posixpath", "ntpath", "sys", "datetime", "uuid", "typing", "pathlib", "shutil",
    "functools", "copy", "logging", "warnings", "re", "yaml", "collections", "math", "time",
]


def manager_authorized_imports(essential_imports):
    allowed = set(MANAGER_AUTHORIZED_IMPORTS)
    return [m for m in (essential_imports or []) if m in allowed] + [m for m in MANAGER_AUTHORIZED_IMPORTS if m not in (essential_imports or [])]


def initialize_agent_system(model, workspace_dir, workspace_interpreter, essential_imports, enable_planning=False, planning_interval=3, interrupt_callback=None):
    """
    Initialize the complete multi-agent system with consistent configuration.

    This function ensures all agents get the same workspace interpreter,
    configuration, and imports, solving the working directory confusion.

    Args:
        model: The LLM model instance
        workspace_dir: Directory where all agents will operate
        workspace_interpreter: Custom interpreter that runs code in workspace
        essential_imports: List of authorized Python imports
        enable_planning: Enable planning feature for research agents
        planning_interval: Interval for planning steps (e.g., 3 = replan every 3 steps)
        interrupt_callback: Setup Interrupt Callback

    Returns:
        ManagerAgent: Configured with pre-initialized specialist agents
    """
    print("🔧 Initializing multi-agent system...")

    # `model` may be a single model (legacy) or a RoleModels map (open-source-only fork)
    from freephdlabor.model_factory import RoleModels

    def role_model(role):
        return model.get(role) if isinstance(model, RoleModels) else model

    # Determine planning configuration
    planning_config = {}
    if enable_planning:
        planning_config = {"planning_interval": planning_interval}
        print(f"📋 Planning enabled: agents will replan every {planning_interval} steps")

    # Create all agents with workspace-aware configuration
    # Each agent overrides create_python_executor() to use WorkspacePythonExecutor
    ideation_agent = IdeationAgent(
        model=role_model("ideation"),
        workspace_dir=workspace_dir,
        name="ideation_agent",
        description="A specialist agent for generating, refining, and evaluating research ideas.",
        additional_authorized_imports=essential_imports,
        step_callbacks=[interrupt_callback],
        **planning_config
    )
    print("✅ IdeationAgent initialized")
    
    experimentation_agent = ExperimentationAgent(
        model=role_model("experimentation"),
        workspace_dir=workspace_dir,
        name="experimentation_agent",
        description="A specialist agent for running experiments and analyzing results using RunExperimentTool.",
        additional_authorized_imports=essential_imports,
        step_callbacks=[interrupt_callback],
        **planning_config
    )
    print("✅ ExperimentationAgent initialized")

    # Initialize ResourcePreparationAgent (NEW - handles heavy preparatory work)
    from freephdlabor.agents.resource_preparation_agent import ResourcePreparationAgent
    resource_preparation_agent = ResourcePreparationAgent(
        model=role_model("resource_preparation"),
        workspace_dir=workspace_dir,
        name="resource_preparation_agent",
        description="""Prepares the paper workspace for WriteupAgent after an experiment has finished. Needs no path arguments.

Done by code before the agent starts: the newest experiment with results is found on disk, linked at paper_workspace/experiment_data/, the LaTeX templates are copied, and paper_workspace/structure_analysis.txt is written (results, every file, every plot). The agent itself builds the bibliography paper_workspace/references.bib with CitationSearchTool.

Its report ends with a "PAPER WORKSPACE STATUS" block read from disk. If no experiment has finished, it answers "NOT STARTED" at once.""",
        additional_authorized_imports=essential_imports,
        step_callbacks=[interrupt_callback],
        **planning_config
    )
    print("✅ ResourcePreparationAgent initialized")

    writeup_agent = WriteupAgent(
        model=role_model("writeup"),
        workspace_dir=workspace_dir,
        name="writeup_agent",
        description="""Writes the paper for the finished experiment and compiles it to PDF. Needs no path arguments; call it after resource_preparation_agent.

Its report ends with a "PAPER STATUS" block written by code: what is on disk, the defects code found in the PDF, and a verdict line that says whether a compiled paper exists.""",
        additional_authorized_imports=essential_imports,
        step_callbacks=[interrupt_callback],
        **planning_config
    )
    print("✅ WriteupAgent initialized")

    reviewer_agent = ReviewerAgent(
        model=role_model("reviewer"),
        workspace_dir=workspace_dir,
        name="reviewer_agent",
        description="""Reviews the compiled paper. Needs no path arguments: the paper's text, the experiment's printed output and the defects code found are put into its task by code. Call it once, after writeup_agent.

Its report is the review itself and ends with a "REVIEW STATUS" block written by code: where the review was saved, its overall score, and the next step. If no compiled paper exists, it answers "NOT STARTED" at once.""",
        additional_authorized_imports=essential_imports,
        step_callbacks=[interrupt_callback],
        **planning_config
    )
    print("✅ Reviewer initialized")

    proofreading_agent = ProofreadingAgent(
        model=role_model("proofreading"),
        workspace_dir=workspace_dir,
        name="proofreading_agent",
        description="""Corrects slips of language and LaTeX in the compiled paper. Needs no path arguments. Call it once, after reviewer_agent.

The paper is kept by code before the first edit and put back if the corrected version does not compile. Its report ends with a "PROOFREADING STATUS" block written by code. If no compiled paper exists, it answers "NOT STARTED" at once.""",
        additional_authorized_imports=essential_imports,
        step_callbacks=[interrupt_callback],
        **planning_config
    )
    print("✅ ProofreadingAgent initialized")

    # Create ManagerAgent with pre-initialized agents (including NEW ResourcePreparationAgent)
    managed_agents = [ideation_agent, experimentation_agent, resource_preparation_agent, writeup_agent, reviewer_agent, proofreading_agent]
    manager = ManagerAgent(
        model=role_model("manager"),
        interpreter=workspace_interpreter,
        workspace_dir=workspace_dir,
        managed_agents=managed_agents,
        additional_authorized_imports=manager_authorized_imports(essential_imports),
        step_callbacks=[interrupt_callback],
    )
    print("✅ ManagerAgent initialized with specialist agents")
    
    return manager

def save_agent_memory(manager):
    # Save All agents' memories
    manager.save_memory()
    if hasattr(manager, 'managed_agents') and isinstance(manager.managed_agents, dict):
        for agent_name, agent in manager.managed_agents.items():
            agent.save_memory()
