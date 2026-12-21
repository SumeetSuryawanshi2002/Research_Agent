"""
Tool for linking the experiment results folder into the paper workspace.
"""

import json
import os
from typing import Optional

from smolagents import Tool

from ....paper_workspace import INVENTORY_FILE, PAPER_WORKSPACE, link_experiment, prepare_paper_workspace


class ExperimentLinkerTool(Tool):
    name = "experiment_linker_tool"
    description = """
    Make the finished experiment available at paper_workspace/experiment_data/ and (re)write the file inventory
    paper_workspace/structure_analysis.txt.

    Call it with NO arguments: it finds the newest experiment with results in this workspace by itself. A
    source_path is only needed to choose a different experiment folder; a path that does not exist is ignored.
    Calling it again is harmless: a broken link is repaired, a correct one is kept.
    """

    inputs = {
        "source_path": {
            "type": "string",
            "description": "Optional. Folder of another experiment to link (experiment_runs/<id>/experiments/<name>).",
            "nullable": True
        },
        "target_name": {
            "type": "string",
            "description": "Name of the link inside paper_workspace (default 'experiment_data')",
            "nullable": True
        }
    }

    output_type = "string"

    def __init__(self, working_dir: str = None):
        """Initialize ExperimentLinkerTool with workspace directory."""
        super().__init__()
        self.working_dir = os.path.abspath(working_dir) if working_dir else None

    def forward(self, source_path: Optional[str] = None, target_name: Optional[str] = None) -> str:
        """Link the experiment folder; returns a JSON report with `success`, `source`, `target`."""
        if not self.working_dir:
            return json.dumps({"success": False, "error": "No working directory configured"})
        try:
            if target_name and target_name != "experiment_data":
                return json.dumps(link_experiment(self.working_dir, source_path, target_name))
            state = prepare_paper_workspace(self.working_dir, [source_path] if source_path else [])
            if not state["ready"]:
                return json.dumps({"success": False, "error": state["error"]})
            return json.dumps({
                "success": True,
                "operation": state["operation"],
                "source": state["experiment_dir"],
                "target": state["link"],
                "inventory": f"{PAPER_WORKSPACE}/{INVENTORY_FILE}",
                "next_step": f"Read {PAPER_WORKSPACE}/{INVENTORY_FILE} with see_file; it lists every file and the results.",
            })
        except Exception as e:
            return json.dumps({"success": False, "error": f"Unexpected error: {e}"})
