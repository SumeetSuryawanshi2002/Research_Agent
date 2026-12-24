"""
ReviewerAgent: peer review of the compiled paper.

What the agent needs is put into its task by code: the text of the PDF, the output the experiment printed, and
the defects code can see. The agent writes the review as its final answer; code checks that it is a review,
saves it to reviewer_agent/review_report.md and tells the manager the score and the next step.
"""

import os
import time
from typing import Optional

from .base_research_agent import BaseResearchAgent
from ..prompts.reviewer_instructions import get_reviewer_system_prompt
from ..toolkits.general_tools.file_editing.file_editing_tools import (
    ListDir, SearchKeyword, SeeFile, restore_latex_backslashes)


# smolagents wraps a delegated task in a text that demands a three-part answer ("### 1. Task outcome (short
# version) ... ### 2. Task outcome (extremely detailed version) ..."). A review has a form of its own, and a
# model that is asked for both writes neither. This wrapper asks for the review.
REVIEW_TASK_TEMPLATE = (
    "You are the agent '{{name}}'. Your manager gave you this task.\n---\nTask:\n{{task}}\n---\n"
    "Your final answer is the review itself, in the review form of your instructions: every heading, then the "
    "score lines. Call final_answer with the complete review as its text; what you do not pass to final_answer "
    "is lost. Do not answer with a description of what you did."
)


class ReviewerAgent(BaseResearchAgent):
    """Reviews paper_workspace/final_paper.pdf. Managed by ManagerAgent."""

    # Final answers that are not a review are refused this often in one delegation, then accepted as they are.
    MAX_ANSWER_REFUSALS = 2
    PAPER_TEXT_CHARS = 24_000   # about 6,500 tokens: an eight-page paper in full
    OUTPUT_CHARS = 5_000
    REQUEST_CHARS = 4_000

    def __init__(self, model, workspace_dir: Optional[str] = None, **kwargs):
        if workspace_dir:
            workspace_dir = os.path.abspath(workspace_dir)
            self.agent_folder = os.path.join(workspace_dir, "reviewer_agent")

        # Read-only tools. There is no vision-model tool: the paper's text is in the task, and a model pass over
        # every figure of the PDF costs minutes and fills the context (sixteenth run, write-up stage). There
        # are no tools that write: the review is the final answer, saved by code, and a reviewer does not edit
        # the paper.
        tools = [
            SeeFile(working_dir=workspace_dir),
            ListDir(working_dir=workspace_dir),
            SearchKeyword(working_dir=workspace_dir),
        ]

        system_prompt = get_reviewer_system_prompt(tools=tools, managed_agents=None)

        def review_is_complete(final_answer, memory, agent=None):
            """The final answer must be the review. Bounded: an agent that cannot write one must not loop."""
            from ..run_state import review_problem, review_text
            text = review_text(final_answer)
            problem = review_problem(text)
            if problem is None:
                self._review = text
                return True
            self._answer_refusals += 1
            if self._answer_refusals > self.MAX_ANSWER_REFUSALS:
                return True
            raise ValueError(
                f"{problem}\n\nThis was refusal {self._answer_refusals} of {self.MAX_ANSWER_REFUSALS}. Call "
                "final_answer again, alone in its code block, with the complete review as its text (every heading "
                "of the review form, then the score lines). After the last refusal the answer is accepted as it "
                "is and reported to the manager as an incomplete review."
            )

        self._answer_refusals = 0
        self._review = None
        self._started = time.time()

        super().__init__(
            model=model,
            agent_name="reviewer_agent",
            workspace_dir=workspace_dir,
            tools=tools,
            final_answer_checks=[review_is_complete],
            **kwargs
        )

        self.prompt_templates["system_prompt"] = system_prompt
        self.prompt_templates["managed_agent"] = dict(self.prompt_templates.get("managed_agent") or {},
                                                      task=REVIEW_TASK_TEMPLATE)
        self.resume_memory()

    # ---- before: is there a paper, and what is in it -------------------------------------------------------------

    def before_delegation(self, task: str, kwargs: dict):
        """There must be a paper to review; without one the manager is told at once."""
        self._answer_refusals = 0
        self._review = None
        self._started = time.time()
        if not self.workspace_dir:
            return task, None
        from ..paper_workspace import NOT_STARTED, find_paper
        paper = find_paper(self.workspace_dir)
        if "pdf" not in paper:
            return task, (
                f"{NOT_STARTED}: there is no compiled paper to review. final_paper.pdf does not exist in "
                "paper_workspace/ or the workspace root (a PDF is there only after a compilation that succeeds), "
                f"and final_paper.tex {'exists' if 'tex' in paper else 'does not exist either'}. Nothing was "
                "reviewed. Do not call this agent again before writeup_agent reports PAPER READY; if the writeup "
                "failed, say so in your final answer."
            )
        task += "\n\n## PAPER FILES (found on disk before you started)\n" + "\n".join(
            f"- {kind}: {location}" for kind, location in sorted(paper.items())
        )
        try:
            task += "\n\n" + self.review_material(paper)
        except Exception as e:  # noqa: BLE001 - the review must not fail because the material could not be read
            task += (f"\n\n## PAPER TEXT\nThe paper could not be read by code ({e}). Read the LaTeX sources in "
                     "paper_workspace/ with see_file, one file per code block, then write the review.")
        return task, None

    def review_material(self, paper: dict) -> str:
        """The paper, the experiment's output and the defects code found, as text for the reviewer."""
        from ..paper_workspace import paper_defects, paper_facts, paper_figures, pdf_text
        workspace = self.workspace_dir
        parts = []
        text = pdf_text(os.path.join(workspace, paper["pdf"]), self.PAPER_TEXT_CHARS)
        if text.strip():
            parts.append("## PAPER TEXT (read from the PDF by code; this is the paper you review)\n" + text)
        else:
            folder = os.path.dirname(os.path.join(workspace, paper.get("tex", paper["pdf"])))
            sources = sorted(name for name in os.listdir(folder) if name.endswith(".tex"))
            parts.append(
                "## PAPER TEXT\nThe text of the PDF could not be read by code. Read the LaTeX sources with "
                "see_file, one file per code block: "
                + ", ".join(os.path.relpath(os.path.join(folder, name), workspace).replace(os.sep, "/")
                            for name in sources)
            )
        facts = paper_facts(workspace)
        if facts and (facts.get("script_output") or "").strip():
            parts.append(
                "## WHAT THE EXPERIMENT PRINTED (output of the script that produced the results; every result "
                "number in the paper must be found here)\n" + facts["script_output"].strip()[-self.OUTPUT_CHARS:]
            )
        figures = paper_figures(facts)
        if figures:
            lines = ["## FIGURES IN THE PAPER (plots written by the experiment script)"]
            for figure in figures:
                described = " ".join((figure.get("analysis") or "").split())[:300]
                lines.append(f"- {figure['name']}" + (
                    f": described by a vision model during the experiment (may be wrong) as: {described}"
                    if described else ""))
            parts.append("\n".join(lines))
        # The reviewer judges whether the paper answers what was asked. (Not through `receives_user_task`: that
        # adds an order to follow the request's settings, which is meant for the agents that build the experiment.)
        from ..user_task import user_task_text
        request = user_task_text(workspace).strip()
        if request:
            parts.append("## WHAT THE USER ASKED FOR (the request this project started with, word for word)\n"
                         + request[:self.REQUEST_CHARS])
        defects = paper_defects(workspace)
        parts.append(
            "## DEFECTS FOUND BY CODE IN THE PAPER\n" + (
                "\n".join(f"- {defect}" for defect in defects) if defects else
                "- none found (code looks for '??' and '[?]' marks, for numbers the experiment did not print, and "
                "for 'from A to B' sentences whose numbers go the other way; it does not judge the science)")
        )
        return "\n\n".join(parts)

    # ---- after: the review is saved by code ----------------------------------------------------------------------

    def after_delegation(self, report: str) -> str:
        if not self.workspace_dir:
            return report
        from ..run_state import MIN_REVIEW_CHARS, REVIEW_FILE, review_scores, review_text
        text = self._review or ""
        if not text:
            # the step limit was reached, or the bounded check let an incomplete answer through
            candidate = review_text(self.last_answer).strip()
            if len(candidate) >= MIN_REVIEW_CHARS:
                text = candidate
        lines = ["## REVIEW STATUS (written by code, not by the agent)"]
        from ..run_state import PROOFREADING_FILE
        proofread = os.path.isfile(os.path.join(self.workspace_dir, PROOFREADING_FILE))
        after_the_review = (
            "- Next: give your final answer now: the paper is reviewed and proofread. The score is a result to "
            "report." if proofread else
            "- Next: call proofreading_agent ONCE, then give your final answer. The score is a result to "
            "report. Do not send the paper back to writeup_agent, experimentation_agent or ideation_agent "
            "because of it."
        )
        if text:
            # A review quotes the paper's LaTeX. "\ref{fig:x}" typed in a string that is not a raw string
            # arrives as a carriage return and "ef{fig:x}"; it is saved as the command that was meant.
            text = restore_latex_backslashes(text)
            path = os.path.join(self.workspace_dir, REVIEW_FILE)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("# Review of final_paper.pdf\n\n"
                         f"(Written by reviewer_agent, {time.strftime('%Y-%m-%d %H:%M')}; saved by code.)\n\n"
                         + text.strip() + "\n")
            scores = review_scores(text)
            lines.append(f"- Review saved: {REVIEW_FILE} ({len(text.strip()):,} characters)")
            lines.append(f"- Overall score: {scores['overall']} of 10" if "overall" in scores else
                         "- Overall score: not stated in the review")
            others = [f"{name} {scores[name]}" for name in ("soundness", "presentation", "contribution", "confidence")
                      if name in scores]
            if others:
                lines.append("- Other scores: " + ", ".join(others))
            lines.append(after_the_review)
        else:
            said = " ".join(review_text(self.last_answer).split())[:200]
            why = ("The agent stopped with an error before it answered." if self.last_error else
                   f"The agent's answer was not a review: \"{said}\"")
            earlier = ""
            try:
                with open(os.path.join(self.workspace_dir, REVIEW_FILE), "r", encoding="utf-8", errors="replace") as fh:
                    earlier = fh.read()
            except OSError:
                pass
            if len(earlier.strip()) >= 50:
                # an earlier call wrote a review and this one did not: the review on disk is the review
                score = review_scores(earlier).get("overall")
                lines.append(f"- Review: this call wrote none. {why} The review saved earlier is kept: {REVIEW_FILE}"
                             + (f" (overall score {score} of 10)." if score else "."))
                lines.append(after_the_review)
                return f"{report}\n\n" + "\n".join(lines)
            lines.append("- Review: NOT written. " + why)
            # the paper may have been proofread already (the reviewer stopped with an error, the run went on)
            then = ("give your final answer and say in it that the paper could not be reviewed" if proofread else
                    "go on to proofreading_agent")
            if self.runs < 2:
                lines.append(
                    "- Next: call reviewer_agent ONCE more with the task \"Review the paper "
                    "paper_workspace/final_paper.pdf. Your final answer must be the complete review.\" If that "
                    f"fails too, {then}."
                )
            elif proofread:
                lines.append("- Next: do not call reviewer_agent again. Give your final answer and say in it that "
                             "the paper could not be reviewed.")
            else:
                lines.append(
                    "- Next: do not call reviewer_agent again. Go on to proofreading_agent, and say in your final "
                    "answer that the paper could not be reviewed."
                )
        return f"{report}\n\n" + "\n".join(lines)
