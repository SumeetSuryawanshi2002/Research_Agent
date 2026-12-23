"""
BaseResearchAgent - Minimal base class for all research agents.

This class eliminates code duplication by providing common functionality
that all research agents need: workspace setup, logging, and workspace-aware
Python code execution.
"""

import ast
import os
import json
from smolagents import CodeAgent
from smolagents.agents import PlanningPromptTemplate
from ..interpreters import WorkspacePythonExecutor
from ..logging.llm_logger import create_agent_logging_model
from ..prompts.research_planning_templates import get_research_planning_templates
from .context_compaction import ContextMonitoringCallback
from .loop_guard import LoopGuardCallback
from ..user_task import attach_user_task


def calls_in(code: str) -> set:
    """Names of the functions a code block calls (`tool(...)`), without running it."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    return {node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}


def _is_call_to(node, names) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in names


def typed_answer_text(code: str, tool_names) -> str:
    """The text of the final answer that was TYPED in this code block, as opposed to computed by it.

    `final_answer(report)` where `report = writeup_agent(...)` hands on a result: nothing was typed.
    `final_answer("21 entries, 93.2% accuracy")` and `text = "..."; final_answer(text)` are typed. Variables
    are followed through the block's assignments; what a tool returns is a result and is not looked into.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    assignments = {}
    for node in ast.walk(tree):
        targets = node.targets if isinstance(node, ast.Assign) else \
            [node.target] if isinstance(node, (ast.AugAssign, ast.AnnAssign)) and node.value is not None else []
        for target in targets:
            for name in ast.walk(target):
                if isinstance(name, ast.Name):
                    assignments.setdefault(name.id, []).append(node.value)
    literals, seen_names = [], set()
    pending = [arg for node in ast.walk(tree) if _is_call_to(node, {"final_answer"})
               for arg in list(node.args) + [keyword.value for keyword in node.keywords]]
    while pending:
        node = pending.pop()
        if _is_call_to(node, tool_names):
            continue                                    # a tool's return value: computed, not typed
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            literals.append(node.value)
        elif isinstance(node, ast.Name) and node.id not in seen_names:
            seen_names.add(node.id)
            pending.extend(assignments.get(node.id, []))
        pending.extend(ast.iter_child_nodes(node))
    return " ".join(literals)


MIN_TYPED_ANSWER = 30  # characters of typed text that make an answer a statement rather than a label


def final_answer_alone(final_answer, memory, agent=None):
    """final_answer check for every agent: an answer typed in the same code block as tool calls is refused.

    A block is written in one piece, before any of it runs. Text typed into final_answer in the same block as
    the calls it reports on was therefore written before their results existed. Thirteenth run: the resource
    agent ran its six searches and final_answer together and reported "21 entries, 93.2% accuracy, ECE 0.12"
    (on disk: 12 entries, accuracy 0.67-0.70). Runs 11 and 12 had the same from other agents. The written rule
    (worker rule 2) did not prevent it, so the answer is refused and the agent writes it again after reading
    the output. Handing a result on, `final_answer(report)`, is not typed text and is allowed.
    """
    code = getattr(getattr(agent, "_current_step", None), "code_action", None)
    if not code:
        return True
    callable_names = set(getattr(agent, "tools", None) or {}) | set(getattr(agent, "managed_agents", None) or {})
    callable_names.discard("final_answer")
    others = sorted(calls_in(str(code)) & callable_names)
    if others and len(typed_answer_text(str(code), callable_names).strip()) >= MIN_TYPED_ANSWER:
        raise ValueError(
            "final_answer was called in the same code block as " + ", ".join(others) + ", so the answer was "
            "written before their results existed. It was NOT accepted. Those calls DID run: their output is "
            "printed above. Do not run them again. Read that output, then write a code block that contains "
            "only final_answer(...) and reports what the output actually says (counts, numbers and file names "
            "copied from it)."
        )
    return True


class BaseResearchAgent(CodeAgent):
    """
    Base class for all research agents in the multi-agent system.
    
    Provides minimal common functionality:
    - Workspace directory setup and agent folder creation
    - Workspace-aware Python executor (WorkspacePythonExecutor)
    - Standardized LLM call logging
    
    This eliminates code duplication across IdeationAgent, ExperimentationAgent,
    WriteupAgent, and ManagerAgent while maintaining identical behavior.
    """
    
    # Agents that design or run the experiment set this: they then get the user's original request with every task.
    receives_user_task = False

    def __init__(self, model, agent_name, workspace_dir=None, planning_interval=None, **kwargs):
        """
        Initialize base research agent with common functionality.

        Args:
            model: The LLM model to use for the agent
            agent_name: Name identifier for this agent (e.g., "ideation_agent")
            workspace_dir: Optional workspace directory for file operations
            planning_interval: Optional interval for planning steps (e.g., 5 = plan every 5 steps)
            **kwargs: Additional arguments passed to CodeAgent (including system_prompt)
        """
        # Store agent identification and workspace
        self.agent_name = agent_name
        self.back_up_agent_name = agent_name
        self.workspace_dir = workspace_dir
        
        # Create agent-specific folder in workspace
        if workspace_dir:
            os.makedirs(os.path.join(workspace_dir, self.agent_name), exist_ok=True)
        
        # Wrap model with logging for agent LLM calls
        if workspace_dir:
            logged_model = create_agent_logging_model(
                base_model=model,
                agent_type=self.__class__.__name__,
                agent_name=self.agent_name,
                workspace_dir=workspace_dir
            )
        else:
            logged_model = model
        
        # Set up automatic context compaction if enabled
        enable_auto_compaction = kwargs.pop('enable_auto_compaction', True)  # Default enabled
        token_threshold = kwargs.pop('token_threshold', None)  # Auto-calculate from model if None
        keep_recent_steps = kwargs.pop('keep_recent_steps', 3)  # Keep last 3 steps
        safety_margin = kwargs.pop('safety_margin', 0.75)  # Use 75% of model context before compaction
        
        # Add context monitoring callback if auto compaction is enabled
        if enable_auto_compaction:
            context_callback = ContextMonitoringCallback(
                model=model,  # Use original model for compaction and context limit detection
                token_threshold=token_threshold,  # Auto-calculated if None
                keep_recent_steps=keep_recent_steps,
                safety_margin=safety_margin
            )
            # Add to existing callbacks or create new list
            step_callbacks = kwargs.get('step_callbacks', [])
            step_callbacks.append(context_callback)
            kwargs['step_callbacks'] = step_callbacks

        # The answer is written after the results, in a block of its own (see final_answer_alone)
        kwargs['final_answer_checks'] = [final_answer_alone] + list(kwargs.get('final_answer_checks') or [])

        # Loop guard: ends a run that repeats the same failing/identical code block (see loop_guard.py)
        if kwargs.pop('enable_loop_guard', True):
            step_callbacks = kwargs.get('step_callbacks', [])
            step_callbacks.append(LoopGuardCallback())
            kwargs['step_callbacks'] = step_callbacks

        # Handle planning templates setup if planning is enabled
        if planning_interval is not None:
            planning_templates = get_research_planning_templates()
            # If prompt_templates not already provided, create with our planning templates
            if 'prompt_templates' not in kwargs:
                from smolagents.agents import PromptTemplates, ManagedAgentPromptTemplate, FinalAnswerPromptTemplate
                kwargs['prompt_templates'] = PromptTemplates(
                    system_prompt="",  # Will be set by individual agents after init
                    planning=PlanningPromptTemplate(
                        initial_plan=planning_templates['initial_plan'],
                        update_plan_pre_messages=planning_templates['update_plan_pre_messages'],
                        update_plan_post_messages=planning_templates['update_plan_post_messages']
                    ),
                    managed_agent=ManagedAgentPromptTemplate(
                        task="Task for {{name}}: {{task}}",
                        report="Report from {{name}}: {{final_answer}}"
                    ),
                    final_answer=FinalAnswerPromptTemplate(
                        pre_messages="Please provide a final answer based on the above analysis:",
                        post_messages="Task: {{task}}"
                    )
                )
            else:
                # Update existing prompt_templates with planning templates
                if 'planning' not in kwargs['prompt_templates']:
                    kwargs['prompt_templates']['planning'] = PlanningPromptTemplate(
                        initial_plan=planning_templates['initial_plan'],
                        update_plan_pre_messages=planning_templates['update_plan_pre_messages'],
                        update_plan_post_messages=planning_templates['update_plan_post_messages']
                    )
        # When planning is disabled, don't create any prompt_templates
        # Individual agents will create them after super().__init__() as before
        
        # Initialize CodeAgent with logged model, markdown code blocks, and planning support
        # Individual agents will add their specific tools and instructions via system_prompt kwarg
        super().__init__(
            model=logged_model,
            code_block_tags="markdown",  # Use markdown format for better Gemini compatibility
            planning_interval=planning_interval,  # Enable planning if specified
            **kwargs
        )
        # smolagents sets agent_name to the class name ("WriteupAgent") in its constructor. Every step backup then
        # carried the class name, and the control panel, which looks for "writeup_agent", counted 0 steps for every
        # agent (fifteenth run: Experiments and Resources shown as not done while the paper was being written).
        self.agent_name = agent_name

    def _step_stream(self, memory_step):
        # final-answer checks run before the step is added to memory; they find it here
        self._current_step = memory_step
        yield from super()._step_stream(memory_step)

    def before_delegation(self, task: str, kwargs: dict):
        """Hook, run in code before the model sees a delegated task. Returns (task, refusal).

        A refusal (a string) goes back to the manager at once, without a model call: an agent whose inputs do
        not exist cannot produce them by trying (twelfth run: 34 writeup steps in an empty workspace).
        """
        return task, None

    def after_delegation(self, report: str) -> str:
        """Hook, run in code on the report that goes back to the manager; may attach facts read from disk."""
        return report

    def managed_report(self, text: str) -> str:
        """`text` in the shape of a managed agent's report, for answers given without running the model."""
        name = getattr(self, "name", None) or self.agent_name
        return f"Here is the final answer from your managed agent '{name}':\n{text}"

    def __call__(self, task: str, **kwargs):
        """Called when the manager delegates. The manager's wording may drop settings, so add the user's own text."""
        if self.receives_user_task:
            task = attach_user_task(task, self.workspace_dir)
        task, refusal = self.before_delegation(task, kwargs)
        if refusal:
            print(f"⏭️  {self.agent_name} not started: {refusal.splitlines()[0]}")
            return self.managed_report(refusal)
        return self.after_delegation(super().__call__(task, **kwargs))

    def create_python_executor(self):
        """
        Override to use WorkspacePythonExecutor that runs code in workspace directory.
        
        This ensures all agent-generated Python code executes in the workspace
        directory context, solving working directory confusion issues.
        """
        if hasattr(self, 'workspace_dir') and self.workspace_dir:
            # smolagents >= 1.20 refuses authorized imports that are not installed. Drop missing
            # optional packages with a warning instead of failing agent construction.
            import importlib.util
            missing = [m for m in self.additional_authorized_imports
                       if m != "*" and importlib.util.find_spec(m.split(".")[0]) is None]
            if missing:
                self.logger.log(f"[{self.name}] skipping authorized imports not installed: {', '.join(missing)}", level=1)
                self.additional_authorized_imports = [m for m in self.additional_authorized_imports if m not in missing]
            if os.environ.get("FREEPHDLABOR_EXECUTOR", "local").lower() == "docker":
                from ..interpreters.docker_workspace_executor import make_docker_workspace_executor, remote_unsafe_tools
                # smolagents runs *tools* inside a remote kernel too, so every tool must be
                # re-creatable there. Ours are host-side (working_dir, LaTeX, subprocesses):
                # fall back to the local executor instead of failing at the first run() call.
                reasons = {}
                if getattr(self, "managed_agents", None):
                    reasons["<managed agents>"] = "remote executors cannot call managed agents"
                reasons.update(remote_unsafe_tools(getattr(self, "tools", {}) or {}))
                if reasons:
                    shown = "; ".join(f"{k}: {v}" for k, v in list(reasons.items())[:3])
                    self.logger.log(
                        f"[{self.name}] docker executor requested but {len(reasons)} tool(s) are not remote-safe "
                        f"({shown}); using the local workspace executor", level=1)
                else:
                    return make_docker_workspace_executor(
                        workspace_dir=self.workspace_dir,
                        additional_authorized_imports=self.additional_authorized_imports,
                        logger=self.logger,
                    )
            return WorkspacePythonExecutor(
                workspace_dir=self.workspace_dir,
                additional_authorized_imports=self.additional_authorized_imports
            )
        else:
            # Fallback to default behavior if no workspace configured
            return super().create_python_executor()

    def save_memory(self):
        """
        Save the agent's memory to a JSONL file in the agent's workspace directory.
        Uses high-level memory API (get_full_steps) to retrieve memory state as dictionaries.
        Each memory step is saved as one JSON object per line.
        """
        if not self.workspace_dir:
            return  # No workspace configured; nothing to do
        
        # Define the memory file path: <workspace_dir>/<agent_name>/<agent_name>_memory.jsonl
        memory_path = os.path.join(self.workspace_dir, self.back_up_agent_name, f"{self.back_up_agent_name}_memory.jsonl")
        
        try:
            # Import make_json_serializable from smolagents
            from smolagents.utils import make_json_serializable
            
            with open(memory_path, 'w') as f:
                # Save system prompt if available (system_prompt is a SystemPromptStep object)
                if hasattr(self.memory, 'system_prompt') and self.memory.system_prompt is not None:
                    system_prompt_data = {
                        "type": "system_prompt",
                        "content": self.memory.system_prompt.system_prompt  # Access the string attribute
                    }
                    json.dump(system_prompt_data, f)
                    f.write("\n")
                
                # Get all steps as dictionaries using the high-level API
                # get_full_steps() returns [step.dict() for step in self.steps]
                full_steps = self.memory.get_full_steps()
                
                for step_data in full_steps:
                    # Remove image data which can't be serialized
                    if "observations_images" in step_data:
                        step_data["observations_images"] = None
                    if "task_images" in step_data:
                        step_data["task_images"] = None
                    
                    # Apply make_json_serializable to ensure everything is JSON-safe
                    # This handles any remaining ChatMessage or other objects
                    serializable_data = make_json_serializable(step_data)
                    
                    # Write the step_data as JSON
                    json.dump(serializable_data, f)
                    f.write("\n")
                    
        except Exception as e:
            print(f"Failed to save memory!!! {e}")
            import traceback
            traceback.print_exc()


    def resume_memory(self):
        """
        Load (resume) the agent's memory from a JSONL file in the agent's workspace.
        Reconstructs the memory using the saved steps.
        If no file is found, nothing happens.
        """
        if not self.workspace_dir:
            return  # No workspace configured; cannot load memory
        
        memory_path = os.path.join(self.workspace_dir, self.back_up_agent_name, f"{self.back_up_agent_name}_memory.jsonl")
        if not os.path.isfile(memory_path):
            return  # Memory file doesn't exist; skip loading
        
        try:
            # Import necessary classes
            try:
                from smolagents.memory import (
                    AgentMemory, SystemPromptStep, TaskStep, 
                    ActionStep, PlanningStep, FinalAnswerStep
                )
            except ImportError:
                from smolagents import AgentMemory
                from smolagents.memory import ActionStep, PlanningStep, TaskStep
                try:
                    from smolagents.memory import FinalAnswerStep
                except ImportError:
                    FinalAnswerStep = None
            
            try:
                from smolagents.models import ChatMessage
            except ImportError:
                # Define a minimal ChatMessage if not available
                class ChatMessage:
                    def __init__(self, role, content):
                        self.role = role
                        self.content = content
                    
                    @classmethod
                    def from_dict(cls, d):
                        return cls(d.get("role", ""), d.get("content", ""))
            
            # Read all lines from the memory file
            with open(memory_path, 'r') as f:
                lines = f.read().splitlines()
            
            if not lines:
                return  # Empty file, nothing to load
            
            # Parse entries and reconstruct memory
            system_prompt_str = None
            steps_to_load = []
            
            for line in lines:
                entry = json.loads(line)
                
                # Check if this is the system prompt
                if entry.get("type") == "system_prompt":
                    system_prompt_str = entry.get("content")
                    continue
                
                # Otherwise, it's a step - reconstruct ChatMessage objects if present
                # The .dict() method serializes messages properly, so we need to reconstruct them
                if "model_input_messages" in entry and entry["model_input_messages"]:
                    msgs = []
                    for msg in entry["model_input_messages"]:
                        if isinstance(msg, dict):
                            # Reconstruct ChatMessage from dict
                            msgs.append(ChatMessage(
                                role=msg.get("role", ""),
                                content=msg.get("content", "")
                            ))
                        else:
                            msgs.append(msg)
                    entry["model_input_messages"] = msgs
                
                if "model_output_message" in entry and entry["model_output_message"] is not None:
                    msg = entry["model_output_message"]
                    if isinstance(msg, dict):
                        entry["model_output_message"] = ChatMessage(
                            role=msg.get("role", ""),
                            content=msg.get("content", "")
                        )
                
                # Reconstruct ToolCall objects if present
                if "tool_calls" in entry and entry["tool_calls"]:
                    from smolagents.memory import ToolCall
                    tool_calls = []
                    for tc in entry["tool_calls"]:
                        if isinstance(tc, dict) and "function" in tc:
                            # Reconstruct from the dict format
                            func = tc["function"]
                            tool_calls.append(ToolCall(
                                name=func.get("name", ""),
                                arguments=func.get("arguments", {}),
                                id=tc.get("id", "")
                            ))
                        else:
                            tool_calls.append(tc)
                    entry["tool_calls"] = tool_calls
                
                # Leave Timing, TokenUsage, and AgentError as dicts
                # They don't need to be reconstructed as objects for the memory to work
                # The step classes can handle them as dicts or will reconstruct them internally
                
                # Determine step type and instantiate
                step_obj = None
                try:
                    if "task" in entry:
                        step_obj = TaskStep(**entry)
                    elif "plan" in entry:
                        step_obj = PlanningStep(**entry)
                    elif "step_number" in entry:
                        step_obj = ActionStep(**entry)
                    elif "output" in entry and FinalAnswerStep is not None:
                        step_obj = FinalAnswerStep(**entry)
                except Exception as e:
                    print(f"Failed to reconstruct step: {e}")
                    continue
                
                if step_obj is not None:
                    steps_to_load.append(step_obj)
            
            # Get current system prompt as fallback
            current_system_prompt = None
            if hasattr(self.memory, 'system_prompt') and self.memory.system_prompt is not None:
                current_system_prompt = self.memory.system_prompt.system_prompt
            
            # Create new memory with loaded system prompt (AgentMemory takes a string)
            new_memory = AgentMemory(
                system_prompt=system_prompt_str if system_prompt_str is not None else current_system_prompt
            )
            
            # Add all loaded steps to the new memory
            new_memory.steps = steps_to_load
            
            # Replace the agent's current memory with the reconstructed memory
            self.memory = new_memory
        except Exception as e:
            print(f"Memory load failed!!! {e}")
            import traceback
            traceback.print_exc()