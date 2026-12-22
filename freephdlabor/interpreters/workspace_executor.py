"""
Workspace-aware Python executor for agent code execution.

This module provides a custom Python executor that runs code in a specified
workspace directory while maintaining full compatibility with smolagents.
"""

import ast
import os
import logging
from typing import Any, Optional, Dict, List, Tuple
from smolagents import LocalPythonExecutor, Tool

_UNSET = object()


def default_execution_timeout() -> Optional[int]:
    """Per-code-block time limit for agent interpreters: None (no limit) unless FREEPHDLABOR_EXEC_TIMEOUT is set."""
    raw = os.environ.get("FREEPHDLABOR_EXEC_TIMEOUT", "").strip()
    if not raw:
        return None
    try:
        value = int(float(raw))
    except ValueError:
        logging.warning("FREEPHDLABOR_EXEC_TIMEOUT=%r is not a number; running without a time limit", raw)
        return None
    return value if value > 0 else None


def drop_tool_imports(code: str, tool_names) -> Tuple[str, List[str]]:
    """Replace `import` statements of the agent's own tools by a printed note. Returns (code, tool names).

    Tools are functions that already exist in the agent's Python; they are not modules. Fourteenth run: the
    code model began with `from IdeaStandardizationTool import IdeaStandardizationTool`, the import was refused,
    and it concluded that "import restrictions on specialized tools" made the experiment impossible. It never
    called RunExperimentTool, tried `from final_answer import final_answer` and reported an "analysis" after
    eight steps. An import of a tool now does nothing, and the note tells the model to call the tool directly.

    Only statements that name a tool are touched: `import json` and `from os import path` stay as they are; in
    `import json, RunExperimentTool` the tool is taken out and `import json` stays.
    """
    tool_names = set(tool_names or ())
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code, []                       # the interpreter reports the syntax error itself
    edits = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in tool_names:
            tools, kept = [alias.name for alias in node.names if alias.name != "*"] or [node.module], []
        else:
            names = [(alias, (alias.name.split(".")[0] if isinstance(node, ast.Import) else alias.name))
                     for alias in node.names]
            tools = [name for _, name in names if name in tool_names]
            kept = [alias for alias, name in names if name not in tool_names]
        if not tools:
            continue
        note = "print(" + repr(
            "NOTE: " + ", ".join(tools) + (" is a tool" if len(tools) == 1 else " are tools")
            + " that already exist as Python functions here. Tools are never imported; the import line was "
            "ignored. Call the tool directly, for example: result = " + tools[0] + "(...)"
        ) + ")"
        if kept:
            node.names = kept
            note = ast.unparse(node) + "; " + note
        edits.append((node.lineno, node.col_offset, node.end_lineno, node.end_col_offset, note, tools))
    if not edits:
        return code, []
    found = []
    for edit in sorted(edits):
        found.extend(name for name in edit[5] if name not in found)
    lines = code.split("\n")
    for lineno, col, end_lineno, end_col, note, _ in sorted(edits, reverse=True):
        # ast counts columns in UTF-8 bytes
        first = lines[lineno - 1].encode("utf-8")[:col].decode("utf-8")
        last = lines[end_lineno - 1].encode("utf-8")[end_col:].decode("utf-8")
        lines[lineno - 1:end_lineno] = [first + note + last]
    return "\n".join(lines), found


class WorkspacePythonExecutor(LocalPythonExecutor):
    """
    A Python executor that runs code in a workspace directory context.
    
    This executor wraps LocalPythonExecutor to ensure all agent-generated code
    runs in the workspace directory, while maintaining complete compatibility
    with the base executor's behavior.
    
    Args:
        workspace_dir: Directory where code should be executed
        additional_authorized_imports: List of additional imports to allow
        max_print_outputs_length: Maximum length of print outputs
        additional_functions: Additional Python functions to make available
        timeout_seconds: Wall-clock limit for one code block. smolagents defaults to 30 s, which is
            far too short here: a code block that calls a managed agent (`ideation_agent(task=...)`)
            or RunExperimentTool legitimately runs for minutes to hours, and on timeout smolagents
            leaves the block running in a background thread while the agent retries, so the same
            delegation ends up running several times at once. Default: no limit
            (`FREEPHDLABOR_EXEC_TIMEOUT=<seconds>` sets one).
    """
    
    def __init__(
        self,
        workspace_dir: str,
        additional_authorized_imports: Optional[List[str]] = None,
        max_print_outputs_length: Optional[int] = None,
        additional_functions: Optional[Dict[str, Any]] = None,
        timeout_seconds: Optional[int] = _UNSET,
    ):
        """Initialize the workspace executor with a specific directory."""
        # Store workspace directory as absolute path
        self.workspace_dir = os.path.abspath(workspace_dir)
        
        # Ensure workspace directory exists
        os.makedirs(self.workspace_dir, exist_ok=True)
        
        # Initialize parent with all the same parameters
        # Ensure additional_authorized_imports is always a list
        if additional_authorized_imports is None:
            additional_authorized_imports = []
        # smolagents >= 1.20 refuses authorized imports that are not installed. Optional scientific
        # packages may be absent on a dev machine: drop them with a warning instead of failing.
        import importlib.util

        missing = [m for m in additional_authorized_imports if m != "*" and importlib.util.find_spec(m.split(".")[0]) is None]
        if missing:
            logging.warning("WorkspacePythonExecutor: skipping authorized imports that are not installed: %s", ", ".join(missing))
            additional_authorized_imports = [m for m in additional_authorized_imports if m not in missing]

        if timeout_seconds is _UNSET:
            timeout_seconds = default_execution_timeout()
        super().__init__(
            additional_authorized_imports=additional_authorized_imports,
            max_print_outputs_length=max_print_outputs_length,
            additional_functions=additional_functions,
            timeout_seconds=timeout_seconds,
        )
        
        # Log the setup for debugging
        logging.debug(f"WorkspacePythonExecutor initialized with workspace: {self.workspace_dir}")
        
    def __call__(self, code_action: str) -> Tuple[Any, str, bool]:
        """
        Execute Python code in the workspace directory context.
        
        Args:
            code_action: Python code to execute
            
        Returns:
            Tuple of (result, output, is_final_answer)
            - result: The execution result
            - output: Captured print outputs
            - is_final_answer: Whether this is a final answer
        """
        # Save current directory
        original_dir = os.getcwd()
        
        try:
            # Change to workspace directory
            os.chdir(self.workspace_dir)
            
            # A tool is a function that is already there; importing it must not fail the step
            code_action, imported_tools = drop_tool_imports(code_action, getattr(self, "agent_tool_names", ()))
            if imported_tools:
                print(f"ℹ️  Ignored import of tool(s) {', '.join(imported_tools)}; the code runs without it")

            # Execute code using parent's implementation
            result = super().__call__(code_action)
            
            return result
            
        except Exception as e:
            # Enhanced error reporting: ensure critical import errors are visible to agent
            error_msg = str(e)
            if "Forbidden access to module" in error_msg or "InterpreterError" in str(type(e)):
                # For import/security errors, make sure they're reported clearly
                enhanced_error = f"CRITICAL EXECUTION ERROR: {error_msg}\nCode that failed: {code_action[:200]}..."
                logging.error(enhanced_error)
                print(f"🚨 {enhanced_error}")  # Also print to stdout for agent visibility
            
            # Re-raise the exception to maintain normal error handling flow
            raise
            
        finally:
            # Always restore original directory
            os.chdir(original_dir)
            
    def send_variables(self, variables: Dict[str, Any]) -> None:
        """
        Update state with variables (delegated to parent).
        
        Args:
            variables: Dictionary of variables to add to state
        """
        super().send_variables(variables)
        
    def send_tools(self, tools: Dict[str, Tool]) -> None:
        """
        Register tools (delegated to parent).
        
        Args:
            tools: Dictionary of tools to register
        """
        self.agent_tool_names = set(tools)   # the agent's tools and managed agents, without Python built-ins
        super().send_tools(tools)
        
    def __getattr__(self, name: str) -> Any:
        """
        Delegate any missing attributes to the parent class.
        
        This ensures complete compatibility with LocalPythonExecutor
        even if new methods or properties are added in future versions.
        """
        return getattr(super(), name)
        
    def __repr__(self) -> str:
        """String representation of the executor."""
        return f"WorkspacePythonExecutor(workspace_dir='{self.workspace_dir}')"