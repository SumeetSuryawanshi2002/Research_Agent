"""
Where a research run stands, read from the workspace by code.

Sixteen runs on the V100 node, and none reached the end of the pipeline. The stages themselves were repaired one
after another; what stayed open was the end of the chain. The manager decides, from the text of a report, whether
to call the next agent or to stop, and it stopped: after a paper that compiled but carried a defect (sixteenth
run), after an experiment that had not run, after a write-up that had not started.

What a stage has produced is a fact on disk. This module reads those facts:

* `run_state(workspace)`: which deliverables exist, and which stage is next;
* `workspace_state_block(workspace)`: the same as text, put in front of the manager's task when a run is resumed
  or started on a workspace that already has files;
* `unfinished_stage(workspace, called)`: the stage whose input exists and which has not had its chance in this
  run; the manager's final answer is refused for it (ManagerAgent.pipeline_is_finished), and code runs it if the
  manager's run ends without that check (ManagerAgent.finish_pipeline_by_code);
* `review_scores` / `review_problem`: what a review must contain, and the scores in it.

AI-Scientist and Denario fix the order of the stages in code for the same reason; here the manager keeps the
order, and code checks it at the one point where a wrong decision ends the run.
"""

import os
import re
from typing import Iterable, List, Optional

from .paper_workspace import (
    BIBLIOGRAPHY_FILE,
    PAPER_WORKSPACE,
    bibliography_entries,
    experiment_dirs,
    find_paper,
)

IDEA_FILE = "working_idea.json"
REVIEW_FILE = "reviewer_agent/review_report.md"
PROOFREADING_FILE = "proofreading_agent/proofreading_report.md"
MIN_REVIEW_CHARS = 600   # a review shorter than this is a note about a review

# (agent, what it produces), in the order of the pipeline
STAGES = (
    ("ideation_agent", "the research idea (working_idea.json)"),
    ("experimentation_agent", "the experiment results"),
    ("resource_preparation_agent", "the bibliography (paper_workspace/references.bib)"),
    ("writeup_agent", "the compiled paper (paper_workspace/final_paper.pdf)"),
    ("reviewer_agent", f"the review ({REVIEW_FILE})"),
    ("proofreading_agent", f"the proofreading report ({PROOFREADING_FILE})"),
)
STAGE_AGENTS = tuple(agent for agent, _ in STAGES)


# ---- the review ------------------------------------------------------------------------------------------------------

_SCORE_NAMES = ("soundness", "presentation", "contribution", "overall", "confidence")
_SCORE_LIMITS = {"soundness": 4, "presentation": 4, "contribution": 4, "overall": 10, "confidence": 5}


def review_scores(text: str) -> dict:
    """The scores a review states, e.g. {"overall": 4, "soundness": 2}. A score that is not stated is absent.

    Reads "Overall: 4", "Overall: 4.", "**Overall score**: 4/10", "8. Overall (1-10): 4", "'Overall': 4",
    "overall score of 4" and a heading "Overall" with the number alone on the next line ("4" or "4/10"; a
    sentence that begins with a number, "4 runs are too few", is not a score). A number with decimals ("4.5")
    is not a score: the form asks for a whole number.
    """
    scores = {}
    for name in _SCORE_NAMES:
        head = (r"(?i)\b%s\b(?:[ \t]+(?:score|rating|recommendation))?[\"'*_` \t]*(?:\([^)\n]*\))?[\"'*_` \t]*"
                % name)
        patterns = (
            head + r"(?:[:=]|\bof\b|\bis\b)[\"'*_` \t]*(\d{1,2})(?!\d|\.\d)",
            head + r"[:#]*[ \t]*\n\s*[\"'*_`]*(\d{1,2})(?!\d|\.\d)"
                   r"(?:[ \t]*(?:/|out[ \t]+of|of)[ \t]*\d{1,2})?[\"'*_`.,;:)\] \t]*(?=\n|$)",
        )
        for pattern in patterns:
            for match in re.finditer(pattern, text or ""):
                value = int(match.group(1))
                if 1 <= value <= _SCORE_LIMITS[name]:
                    scores[name] = value
                    break
            if name in scores:
                break
    return scores


def review_text(answer) -> str:
    """A reviewer's final answer as text (a dict, as some models return, becomes "key: value" lines)."""
    if answer is None:
        return ""
    if isinstance(answer, dict):
        return "\n\n".join(f"{key}: {value}" for key, value in answer.items())
    return str(answer)


def review_problem(text: str) -> Optional[str]:
    """None when `text` is a review; otherwise what is missing, as a sentence for the reviewer."""
    text = (text or "").strip()
    if len(text) < MIN_REVIEW_CHARS:
        return (
            f"Your final answer has {len(text)} characters. It must be the review itself, with every heading of "
            "the review form, not a note that a review was written or saved."
        )
    if "overall" not in review_scores(text):
        return 'The review has no overall score. Add the line "Overall: <a whole number from 1 to 10>".'
    return None


# ---- the workspace ---------------------------------------------------------------------------------------------------

def _file(workspace: str, relative: str, min_size: int = 1) -> Optional[str]:
    path = os.path.join(workspace, relative)
    return relative if os.path.isfile(path) and os.path.getsize(path) >= min_size else None


def _read(workspace: str, relative: str) -> str:
    try:
        with open(os.path.join(workspace, relative), "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return ""


def run_state(workspace: str) -> dict:
    """What the workspace holds. Keys: idea, experiment, bibliography_entries, paper_tex, paper_pdf, review,
    review_score, proofreading (a path, a number, or None), `done` (agent -> bool) and `next` (the agent of the
    first stage after the last finished one; None when the pipeline is complete)."""
    workspace = os.path.abspath(workspace)
    experiments = experiment_dirs(workspace)
    paper = find_paper(workspace)
    entries = bibliography_entries(workspace)
    review = _file(workspace, REVIEW_FILE, 50)
    state = {
        "idea": _file(workspace, IDEA_FILE, 3),
        "experiment": os.path.relpath(experiments[0], workspace).replace(os.sep, "/") if experiments else None,
        "bibliography_entries": entries,
        "paper_tex": paper.get("tex"),
        "paper_pdf": paper.get("pdf"),
        "review": review,
        "review_score": review_scores(_read(workspace, REVIEW_FILE)).get("overall") if review else None,
        "proofreading": _file(workspace, PROOFREADING_FILE),
    }
    done = {
        "ideation_agent": bool(state["idea"]),
        "experimentation_agent": bool(state["experiment"]),
        "resource_preparation_agent": bool(state["experiment"]) and entries > 0,
        "writeup_agent": bool(state["paper_pdf"]),
        "reviewer_agent": bool(state["paper_pdf"]) and bool(review),
        "proofreading_agent": bool(state["paper_pdf"]) and bool(state["proofreading"]),
    }
    last = max((index for index, agent in enumerate(STAGE_AGENTS) if done[agent]), default=-1)
    state["done"] = done
    state["next"] = STAGE_AGENTS[last + 1] if last + 1 < len(STAGE_AGENTS) else None
    if state["paper_pdf"]:
        # A compiled paper is reviewed, then proofread. A proofreading report without a review (the reviewer
        # stopped with an error and the run went on) must not read as "every stage is finished".
        state["next"] = next((agent for agent in ("reviewer_agent", "proofreading_agent") if not done[agent]), None)
    return state


def has_progress(workspace: str) -> bool:
    """True when the workspace already holds a deliverable of an earlier run."""
    return any(run_state(workspace)["done"].values())


def workspace_state_block(workspace: str) -> str:
    """The state of the workspace as text for the manager, ending with the stage to start with."""
    state = run_state(workspace)
    entries = state["bibliography_entries"]

    def line(label: str, value: Optional[str], missing: str = "not there") -> str:
        return f"- {label}: {value if value else missing}"

    lines = ["## WORKSPACE STATE (read from disk by code before you started; believe it over any summary)"]
    lines.append(line("Research idea", state["idea"]))
    lines.append(line("Experiment with results", state["experiment"], "none"))
    lines.append(line("Bibliography", f"{PAPER_WORKSPACE}/{BIBLIOGRAPHY_FILE}, {entries} entries" if entries > 0 else None))
    lines.append(line("Paper, LaTeX source", state["paper_tex"]))
    lines.append(line("Paper, compiled PDF", state["paper_pdf"]))
    score = f" (overall score {state['review_score']} of 10)" if state["review_score"] else ""
    lines.append(line("Review", f"{state['review']}{score}" if state["review"] else None, "not written"))
    lines.append(line("Proofreading report", state["proofreading"], "not written"))
    if state["next"] is None:
        lines.append(
            "- NEXT STAGE: none. Every stage of the pipeline has produced its output. Unless the user's "
            "instruction for this run asks for something specific, read the review and the proofreading report "
            "with see_file and give your final answer."
        )
    else:
        finished = [agent for agent in STAGE_AGENTS if state["done"][agent]]
        lines.append(
            f"- NEXT STAGE: {state['next']}. "
            + (f"The stages before it are finished ({', '.join(finished)}): do not run them again, their "
               "results are on disk. " if finished else "")
            + f"Your first action is to call {state['next']}, unless the user's instruction for this run asks "
              "for something else."
        )
    return "\n".join(lines)


# ---- the manager's closing check -------------------------------------------------------------------------------------

def unfinished_stage(workspace: str, called: Iterable[str], stopped: Optional[dict] = None) -> Optional[dict]:
    """The stage that should run before the project ends: its input is on disk, its output is not, and its agent
    has not had its chance in this run. None when there is no such stage.

    `called`: the agents that have had their chance (called and answered, or called as often as allowed).
    `stopped`: {agent: error text} for agents not in `called` whose call ended with an error instead of an
    answer; used for the wording of the reason.

    Only the stages after the experiment are checked. They take minutes, their input is a file, and leaving one
    out loses a deliverable the user asked for. Whether to start an experiment (hours) stays the manager's
    decision. A stage whose agent was called and answered has had its chance: if it failed, the manager may say
    so and end. A call that ended with an error (a model call that timed out) is not that chance.
    """
    state = run_state(workspace)
    called = set(called)
    stopped = dict(stopped or {})
    done = state["done"]

    def why(agent: str) -> str:
        if agent in stopped:
            error = " ".join(str(stopped[agent] or "").split())[:200]
            return (f"{agent} was called in this run and stopped with an error before it gave an answer"
                    + (f" ({error})" if error else ""))
        return f"{agent} has not run in this run"

    if not state["experiment"]:
        return None
    if state["paper_pdf"]:
        if not done["reviewer_agent"] and "reviewer_agent" not in called:
            return {
                "agent": "reviewer_agent",
                "reason": f"{state['paper_pdf']} exists and has not been reviewed: {REVIEW_FILE} does not exist "
                          f"and {why('reviewer_agent')}",
                "task": "Review the paper paper_workspace/final_paper.pdf.",
            }
        if not done["proofreading_agent"] and "proofreading_agent" not in called:
            return {
                "agent": "proofreading_agent",
                "reason": f"{state['paper_pdf']} has not been proofread: {PROOFREADING_FILE} does not exist and "
                          f"{why('proofreading_agent')}",
                "task": "Proofread the paper paper_workspace/final_paper.tex and compile it.",
            }
        return None
    if not done["resource_preparation_agent"] and "resource_preparation_agent" not in called \
            and "writeup_agent" not in called and "writeup_agent" not in stopped:
        return {
            "agent": "resource_preparation_agent",
            "reason": f"the experiment {state['experiment']} has results, and no bibliography and no paper exist; "
                      f"{why('resource_preparation_agent')}",
            "task": "Prepare the paper workspace for the experiment that just finished and build the bibliography.",
        }
    if "writeup_agent" not in called:
        return {
            "agent": "writeup_agent",
            "reason": f"the experiment {state['experiment']} has results and no compiled paper exists; "
                      f"{why('writeup_agent')}",
            "task": "Write the paper for the finished experiment and compile it to PDF.",
        }
    return None


# ---- continuing an earlier run ---------------------------------------------------------------------------------------

RESUME_MARKER = "[RESEARCH PROJECT, CONTINUED]"
DEFAULT_RESUME_INSTRUCTION = (
    "Continue the project from the stage named in the WORKSPACE STATE block and finish the pipeline."
)


def resume_task(workspace: str, instruction: Optional[str], original: Optional[str]) -> str:
    """The manager's task for a run that continues in an existing workspace.

    Every agent starts a resumed run with an empty memory, so what was done before has to be in the task. It
    used to be one sentence ("meticulously analyze the existing files"); the manager then explored the folder
    and decided by itself where to continue. The state is read from disk here, and the task names the next stage.
    """
    parts = [
        f"{RESUME_MARKER} This workspace holds an earlier run of a research project. Continue it by delegating "
        "to your specialist agents (ideation -> experimentation -> resource preparation -> writeup -> review -> "
        "proofreading). Do not answer the topic yourself and do not repeat a finished stage.",
        workspace_state_block(workspace),
        "## INSTRUCTION FOR THIS RUN (from the user)\n" + ((instruction or "").strip() or DEFAULT_RESUME_INSTRUCTION),
    ]
    if original and original.strip() and original.strip() != (instruction or "").strip():
        parts.append("## ORIGINAL REQUEST OF THE PROJECT (recorded when it started)\n" + original.strip())
    return "\n\n".join(parts)
