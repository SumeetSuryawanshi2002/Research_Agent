"""
The user's own words, kept in the workspace so that they do not depend on a model copying them.

The manager is told to copy dataset, conditions, seeds and stages into every delegation, but in the tenth V100 run
it passed on only the first sentence of the task. The launcher records the task here; the ideation and
experimentation agents get it attached to every delegation, and RunExperimentTool hands it to the code writer.
"""

import json
import os
import re
from typing import List, Optional

USER_TASK_FILE = ".user_task.json"  # a JSON list: the original task, then the task text of each resume

_END_STAGE = re.compile(r"\bend_stage\b[`'\"]?\s*(?:=|:|is|to|of)?\s*[`'\"]?([1-4])\b", re.IGNORECASE)


def load_user_tasks(workspace_dir: Optional[str]) -> List[str]:
    """Every instruction recorded for this workspace, oldest first; [] when there is none."""
    if not workspace_dir:
        return []
    try:
        with open(os.path.join(workspace_dir, USER_TASK_FILE), "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return []
    return [t for t in data if isinstance(t, str) and t.strip()] if isinstance(data, list) else []


def record_user_task(workspace_dir: str, task: Optional[str], resume: bool = False) -> None:
    """Save the user's task. A resumed run keeps the original task and adds the new instruction after it."""
    task = (task or "").strip()
    if not task:
        return
    tasks = load_user_tasks(workspace_dir) if resume else []
    if task not in tasks:
        tasks.append(task)
    with open(os.path.join(workspace_dir, USER_TASK_FILE), "w", encoding="utf-8") as fh:
        json.dump(tasks, fh, indent=1, ensure_ascii=False)


def user_task_text(workspace_dir: Optional[str]) -> str:
    tasks = load_user_tasks(workspace_dir)
    if not tasks:
        return ""
    later = "".join(f"\n\nLater instruction from the user:\n{t}" for t in tasks[1:])
    return tasks[0] + later


def attach_user_task(task: str, workspace_dir: Optional[str]) -> str:
    """The manager's delegation followed by the user's original request, word for word."""
    original = user_task_text(workspace_dir)
    if not original or original in task:
        return task
    return (
        f"{task}\n\n"
        "## ORIGINAL REQUEST FROM THE USER (attached automatically, word for word)\n"
        f"{original}\n"
        "## END OF ORIGINAL REQUEST\n"
        "Every dataset, model, condition, epoch count, seed, metric and tool setting named in the original request is "
        "fixed. Where the task above leaves one out or differs, follow the original request, and pass these settings "
        "on in full to your tools. Do only your own part of the request; other agents do the rest."
    )


def fixed_settings_block(workspace_dir: Optional[str], already_in: str = "") -> str:
    """The user's request as a block for a prompt that designs the experiment; "" when none is recorded.

    Sixteenth run: the user fixed the model (a ResNet-18-style CNN), the smoothing values and 10 epochs. The
    ideation agent passed GenerateIdeaTool the topic only, and the idea it returned had a three-layer CNN, other
    smoothing values and 100 epochs with early stopping; the experiment then trained that network. The tools
    that write the idea now read the request themselves.
    """
    request = user_task_text(workspace_dir)
    if not request or request in (already_in or ""):
        return ""
    return (
        "\n\nTHE USER'S OWN REQUEST (word for word):\n\'\'\'\n" + request + "\n\'\'\'\n"
        "Every dataset, model, condition, value, epoch count, seed and metric named in this request is FIXED. The "
        "idea must state each of them exactly as the request does, and must not add, drop or change one (no other "
        "architecture, no other values, no early stopping or extra epochs that the request does not name). If the "
        "request already fixes the experiment, the idea IS that experiment: describe it. Where anything else in "
        "this prompt differs from the request, the request is right.\n"
    )


def user_end_stage(workspace_dir: Optional[str]) -> Optional[int]:
    """The end_stage the user asked for. The latest instruction wins; contradictory values in one text are ignored."""
    for text in reversed(load_user_tasks(workspace_dir)):
        values = {int(v) for v in _END_STAGE.findall(text)}
        if values:
            return values.pop() if len(values) == 1 else None
    return None
