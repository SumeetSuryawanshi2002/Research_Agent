"""
Loop guard: a smolagents step callback that ends an agent run which is no longer making progress.

Why: in the sixth V100 run (2026-12-09, topic "what causes pneumonia") the WriteupAgent ran 142 steps without a
final answer. Twenty-five of them were the identical two lines
``missing_citations = verification_result["content_quality"]["missing_citations"]`` failing with the same
TypeError (the tool result is a JSON string), and another forty alternated compile -> "fix" -> compile with a
replacement that never matched. Prompt rules against repeating a failing call were ignored by qwen3:32b, so the
guard enforces them in code.

Detection, per agent, on every finished ActionStep:
* the same (normalised) code block has failed ``max_identical_failures`` times in a row, or
* the same code block has run ``max_repeats`` times within the last ``window`` steps whatever the outcome
  (compile -> fix -> compile loops: the compile call is identical each time).

Reaction: append a visible verdict to the step's observations so the model's own summary mentions it, then move
the agent's step counter to its last step. smolagents' run loop is ``while step_number <= max_steps``; it then
calls ``provide_final_answer``, which writes a final answer from memory and returns it to the manager as a normal
managed-agent result (with ``AgentMaxStepsError`` recorded on the step). The manager therefore gets an honest
report instead of a hung specialist.

A small table of error -> hint is also applied on the FIRST occurrence of a known dead end, so the model has a
chance to recover before the guard fires.
"""

from __future__ import annotations

import re
from collections import deque
from typing import Deque, Optional, Tuple

# (substring of the error text, hint appended to the observation)
KNOWN_DEAD_ENDS: Tuple[Tuple[str, str], ...] = (
    (
        "string indices must be integers",
        "HINT: tool results are JSON *strings*. Parse first: `data = json.loads(result)` then index `data[...]`.",
    ),
    (
        "has no attribute 'get'",
        "HINT: that value is a string, not a dict. If it is JSON, call `json.loads()` on it (twice if the first "
        "call returns a string).",
    ),
    (
        "Not a directory",
        "HINT: a FILE exists where a directory is expected. Do not retry the same path; use a different "
        "directory name or write files at the workspace root.",
    ),
    (
        "File exists",
        "HINT: the path already exists as a file. Use another output_dir (e.g. '.') instead of retrying.",
    ),
)

_STEP_COMMENT = re.compile(r"^\s*#.*$", re.MULTILINE)
_WS = re.compile(r"\s+")


def normalise_code(code: Optional[str]) -> str:
    """Strip comments ("# Step 46: ...") and whitespace so re-numbered copies of a block compare equal."""
    if not code:
        return ""
    code = _STEP_COMMENT.sub("", code)
    return _WS.sub(" ", code).strip()


class LoopGuardCallback:
    """Register as a smolagents step callback (signature ``(memory_step, agent=...)``)."""

    def __init__(self, max_identical_failures: int = 3, max_repeats: int = 4, window: int = 10):
        self.max_identical_failures = max_identical_failures
        self.max_repeats = max_repeats
        self.window = window
        self._history: Deque[Tuple[str, bool]] = deque(maxlen=window)
        self._consecutive_failures = 0
        self._last_failed_code: Optional[str] = None
        self.tripped: Optional[str] = None  # reason, once the guard has fired

    # ---- detection -------------------------------------------------------------------------------------------
    def observe(self, code: Optional[str], failed: bool) -> Optional[str]:
        """Record one finished step; return the reason string if the run should stop, else None."""
        key = normalise_code(code)
        if not key:
            return None
        self._history.append((key, failed))

        if failed and key == self._last_failed_code:
            self._consecutive_failures += 1
        else:
            self._consecutive_failures = 1 if failed else 0
        self._last_failed_code = key if failed else None

        if self._consecutive_failures >= self.max_identical_failures:
            return (f"the same code block failed {self._consecutive_failures} times in a row with the same "
                    f"error")
        repeats = sum(1 for k, _ in self._history if k == key)
        if repeats >= self.max_repeats:
            return f"the same code block ran {repeats} times within the last {len(self._history)} steps"
        return None

    def hint_for(self, error_text: str) -> Optional[str]:
        for needle, hint in KNOWN_DEAD_ENDS:
            if needle in error_text:
                return hint
        return None

    # ---- smolagents hook -------------------------------------------------------------------------------------
    def __call__(self, memory_step, agent=None, **kwargs):
        code = getattr(memory_step, "code_action", None)
        if code is None:  # PlanningStep / FinalAnswerStep
            return
        error = getattr(memory_step, "error", None)
        failed = error is not None
        if failed:
            hint = self.hint_for(str(error))
            if hint:
                memory_step.observations = ((memory_step.observations or "") + "\n" + hint).strip()

        reason = self.observe(code, failed)
        if reason is None or self.tripped or agent is None:
            return
        self.tripped = reason
        name = getattr(agent, "agent_name", None) or getattr(agent, "name", None) or type(agent).__name__
        verdict = (f"LOOP GUARD: {reason}. This run is being ended now. Write the final answer: state honestly "
                   f"what was produced (with file paths), what failed and the exact error. Do not retry.")
        memory_step.observations = ((memory_step.observations or "") + "\n\n" + verdict).strip()
        print(f"🛑 Loop guard stopped {name}: {reason}")
        # Jump to the last step: the run loop increments once more, exits, and provide_final_answer() runs.
        max_steps = getattr(agent, "max_steps", None)
        if isinstance(max_steps, int):
            agent.step_number = max(getattr(agent, "step_number", 0), max_steps)
