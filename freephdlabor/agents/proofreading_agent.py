"""
ProofreadingAgent: small corrections to the compiled paper, with the compiled version kept safe by code.

The agent reads the section files and corrects language and LaTeX slips. Everything that decides whether a paper
exists afterwards is done by code: the paper is copied before the first edit, compiled after the last one if the
agent did not do so, and put back as it was if the edited version does not compile or has lost text.
"""

import filecmp
import hashlib
import os
import shutil
import time
from typing import Optional

from .base_research_agent import BaseResearchAgent
from ..prompts.proofreading_instructions import get_proofreading_system_prompt
from ..toolkits.general_tools.file_editing.file_editing_tools import (
    ListDir, ReplaceText, SearchKeyword, SeeFile, restore_latex_backslashes)
from ..toolkits.writeup.latex_compiler_tool import LaTeXCompilerTool


class ProofreadingAgent(BaseResearchAgent):
    """Proofreads paper_workspace/*.tex. Managed by ManagerAgent."""

    # The paper as it was before the first edit (sources, PDF, log), next to the paper.
    BEFORE_DIR = ".before_proofreading"
    # A proofreader changes words. A file that lost more than this share of its words, and at least this many,
    # was damaged: an edit that replaces a paragraph by a phrase still compiles.
    LOST_SHARE = 0.2
    LOST_WORDS = 40

    def __init__(self, model, workspace_dir: Optional[str] = None, **kwargs):
        if workspace_dir:
            workspace_dir = os.path.abspath(workspace_dir)
            self.agent_folder = os.path.join(workspace_dir, "proofreading_agent")

        from ..toolkits.model_utils import get_raw_model
        raw_model = get_raw_model(model)

        # No vision-model tool: the marks a proofreader looks for in the PDF ("??", "[?]") are found by code in
        # the PDF's text and listed in the task. A model pass over the PDF costs minutes and fills the context.
        # Edits are made with replace_text (the wrong piece, the corrected piece), not with modify_file (a range
        # of line numbers): see_file shows no line numbers, and a miscounted range overwrites the neighbouring
        # paragraph with text that still compiles.
        tools = [
            LaTeXCompilerTool(working_dir=workspace_dir, model=raw_model),
            SeeFile(working_dir=workspace_dir),
            ReplaceText(working_dir=workspace_dir),
            SearchKeyword(working_dir=workspace_dir),
            ListDir(working_dir=workspace_dir),
        ]
        self._compile_tool = tools[0]
        self._before = {}
        self._words_before = {}
        self._code_repairs = []
        self._started = time.time()

        system_prompt = get_proofreading_system_prompt(tools=tools, managed_agents=None)

        super().__init__(
            model=model,
            agent_name="proofreading_agent",
            workspace_dir=workspace_dir,
            tools=tools,
            **kwargs
        )

        self.prompt_templates["system_prompt"] = system_prompt
        self.resume_memory()

    # ---- the paper's files -------------------------------------------------------------------------------------

    def _paper_dir(self, paper: dict) -> str:
        return os.path.dirname(os.path.join(self.workspace_dir, paper["tex"]))

    def _sources(self, paper: dict) -> dict:
        """{file name: hash of its content} for the LaTeX files of the paper."""
        folder, hashes = self._paper_dir(paper), {}
        for name in sorted(os.listdir(folder)):
            if name.endswith(".tex"):
                try:
                    with open(os.path.join(folder, name), "rb") as fh:
                        hashes[name] = hashlib.sha1(fh.read()).hexdigest()
                except OSError:
                    pass
        return hashes

    def _reading_order(self, paper: dict) -> list:
        """The section files in the order the main document includes them, then any other .tex file."""
        import re
        folder = self._paper_dir(paper)
        try:
            with open(os.path.join(self.workspace_dir, paper["tex"]), "r", encoding="utf-8", errors="replace") as fh:
                included = re.findall(r"\\(?:input|include)\{([^}]+)\}", fh.read())
        except OSError:
            included = []
        names = [name if name.endswith(".tex") else name + ".tex" for name in included]
        names = [name for name in dict.fromkeys(names) if os.path.isfile(os.path.join(folder, name))]
        return names

    def _word_counts(self, paper: dict) -> dict:
        """{file name: number of words} for the LaTeX files of the paper."""
        folder, counts = self._paper_dir(paper), {}
        for name in sorted(os.listdir(folder)):
            if name.endswith(".tex"):
                try:
                    with open(os.path.join(folder, name), "r", encoding="utf-8", errors="replace") as fh:
                        counts[name] = len(fh.read().split())
                except OSError:
                    pass
        return counts

    def _kept_version_is_this_pdf(self, paper: dict) -> bool:
        """True when .last_compiled holds the very PDF that is on disk: its sources are then the ones that
        compiled to this PDF."""
        from ..paper_workspace import LAST_COMPILED_DIR
        current = os.path.join(self.workspace_dir, paper["pdf"])
        kept = os.path.join(self._paper_dir(paper), LAST_COMPILED_DIR, os.path.basename(current))
        try:
            return os.path.isfile(kept) and filecmp.cmp(kept, current, shallow=False)
        except OSError:
            return False

    def _keep_before(self, paper: dict) -> None:
        """Copy the kept compiled version to BEFORE_DIR: what the paper was before the agent's first edit."""
        from ..paper_workspace import LAST_COMPILED_DIR
        folder = self._paper_dir(paper)
        source, target = os.path.join(folder, LAST_COMPILED_DIR), os.path.join(folder, self.BEFORE_DIR)
        shutil.rmtree(target, ignore_errors=True)
        if os.path.isdir(source):
            shutil.copytree(source, target)

    def _text_lost(self, paper: dict) -> list:
        """Files that lost a large part of their words since the agent started: ["results.tex: 412 -> 37 words"]."""
        now = self._word_counts(paper)
        lost = []
        for name, before in self._words_before.items():
            after = now.get(name, 0)
            if before - after >= max(self.LOST_WORDS, self.LOST_SHARE * before):
                lost.append(f"{name}: {before} -> {after} words")
        return lost

    def _put_back_before(self, paper: dict) -> bool:
        """Put the paper back as it was before the first edit. False when that copy does not exist."""
        from ..paper_workspace import keep_compiled_version
        folder = self._paper_dir(paper)
        kept = os.path.join(folder, self.BEFORE_DIR)
        main = os.path.basename(paper["tex"])
        if not os.path.isfile(os.path.join(kept, main)) or not os.path.isfile(
                os.path.join(kept, os.path.splitext(main)[0] + ".pdf")):
            return False
        for name in os.listdir(kept):
            shutil.copy2(os.path.join(kept, name), os.path.join(folder, name))
        keep_compiled_version(os.path.join(folder, main))   # the kept version is this one again
        return True

    # ---- before -------------------------------------------------------------------------------------------------

    def before_delegation(self, task: str, kwargs: dict):
        """There must be a paper to proofread; without one the manager is told at once."""
        self._compile_tool.last_result = None
        self._compile_tool.last_paper_result = None
        self._before = {}
        self._words_before = {}
        self._code_repairs = []
        self._started = time.time()
        if not self.workspace_dir:
            return task, None
        from ..paper_workspace import NOT_STARTED, find_paper, keep_compiled_version, pdf_question_marks
        paper = find_paper(self.workspace_dir)
        if "tex" not in paper or "pdf" not in paper:
            return task, (
                f"{NOT_STARTED}: there is no compiled paper to proofread. final_paper.tex "
                f"{'exists' if 'tex' in paper else 'does not exist'} and final_paper.pdf does not exist (a PDF is "
                "there only after a compilation that succeeds). Nothing was changed. Do not call this agent "
                "again before writeup_agent reports PAPER READY; if the writeup failed, say so in your final answer."
            )
        task += "\n\n## PAPER FILES (found on disk before you started)\n" + "\n".join(
            f"- {kind}: {location}" for kind, location in sorted(paper.items())
        )
        try:
            # What comes back if the edits do not compile is the last version that compiled. The compiler
            # tool keeps it after every successful compilation. The files as they are now may not be that
            # version (the writeup agent can edit a section after its last compilation): copying them here
            # would pair sources that never compiled with the PDF. A copy is made only when there is none, or
            # when the PDF on disk is another one than the kept one.
            if not self._kept_version_is_this_pdf(paper):
                keep_compiled_version(os.path.join(self.workspace_dir, paper["tex"]))
            pdf_path = os.path.join(self.workspace_dir, paper["pdf"])
            marks = pdf_question_marks(pdf_path)
            if marks:
                # A reference or citation without a target needs no model: the compiler tool repairs it.
                self._code_repairs = self._repair_marks_by_code(paper)
                marks = pdf_question_marks(pdf_path)
            self._before = self._sources(paper)
            self._words_before = self._word_counts(paper)
            self._keep_before(paper)
            folder = os.path.relpath(self._paper_dir(paper), self.workspace_dir).replace(os.sep, "/")
            sections = self._reading_order(paper)
            if sections:
                task += "\n\n## LATEX FILES TO PROOFREAD (in reading order)\n" + "\n".join(
                    f"- {folder}/{name}" for name in sections)
            if self._code_repairs:
                task += ("\n\n## ALREADY REPAIRED BY CODE (the paper was compiled again before you started)\n"
                         + "\n".join(f"- {fix}" for fix in self._code_repairs[:10]))
            task += "\n\n## MARKS IN THE PDF (found by code in the PDF's text)\n" + (
                "\n".join(f"- {m['mark']} on page {m['page']}: \"...{m['context']}...\"" for m in marks[:8])
                if marks else
                "- none: no reference or citation is printed as '??' or '[?]'" if marks is not None else
                "- the PDF's text could not be read by code"
            )
            task += (
                "\n\nThe paper as it is now is kept by code. If your edits do not compile, or remove a large part "
                "of a file's text, it is put back and your corrections are lost: make few, small edits with "
                "replace_text."
            )
        except Exception as e:  # noqa: BLE001 - the listing is a help, not a precondition
            task += f"\n\n(The list of files could not be prepared by code: {e}. Use list_dir on paper_workspace.)"
        return task, None

    def _repair_marks_by_code(self, paper: dict) -> list:
        """Compile once by code: the compiler tool repairs references and citations without a target.

        Returns what it repaired. If that compilation fails, the paper is put back as it was.
        """
        import json
        from ..paper_workspace import find_paper, restore_compiled_version
        try:
            result = json.loads(self._compile_tool.forward(paper["tex"]))
        except Exception:  # noqa: BLE001
            result = {}
        if not result.get("success") or "pdf" not in find_paper(self.workspace_dir):
            restore_compiled_version(self.workspace_dir)
            return []
        return [str(fix) for fix in result.get("fixes_applied") or [] if "\\ref" in str(fix) or "\\cite" in str(fix)]

    # ---- after: code decides whether the edited paper stays -------------------------------------------------------

    def after_delegation(self, report: str) -> str:
        if not self.workspace_dir:
            return report
        from ..paper_workspace import find_paper, paper_defects, restore_compiled_version
        from ..run_state import PROOFREADING_FILE
        lines = ["## PROOFREADING STATUS (written by code, not by the agent)"]
        paper = find_paper(self.workspace_dir)
        restored, compiled_by_code, lost = [], None, []
        agent_edited = bool(self._before) and "tex" in paper and self._sources(paper) != self._before
        if "tex" in paper:
            try:
                lost = self._text_lost(paper)
                if lost and not self._put_back_before(paper):
                    lost = []          # nothing to put back: go on with what is there
                elif lost:
                    paper = find_paper(self.workspace_dir)
            except OSError:
                lost = []
            edited = self._sources(paper) != self._kept_sources(paper)
            if "pdf" in paper and edited:
                # edited and not compiled since (or the agent stopped half-way): code compiles
                import json
                try:
                    compiled_by_code = bool(json.loads(self._compile_tool.forward(paper["tex"])).get("success"))
                except Exception:  # noqa: BLE001
                    compiled_by_code = False
                paper = find_paper(self.workspace_dir)
            if "pdf" not in paper:
                restored = restore_compiled_version(self.workspace_dir)
                paper = find_paper(self.workspace_dir)
        changed = sorted(name for name, digest in (self._sources(paper) if "tex" in paper else {}).items()
                         if self._before.get(name) != digest) if self._before else []
        if self._code_repairs:
            lines.append("- Repaired by code before proofreading: " + "; ".join(self._code_repairs[:6])[:700])
        if "pdf" not in paper:
            lines.append(
                "- The edited paper did NOT compile and no kept version could be put back: there is no "
                "final_paper.pdf now. Say so in your final answer."
            )
        elif lost:
            lines.append(
                "- The edits removed text from the paper (" + "; ".join(lost[:4]) + "). The version from before "
                "proofreading was put back by code (sources and PDF); the corrections are not in the paper."
            )
        elif restored and agent_edited and changed:
            # What is put back is the last version that compiled. After a correction that compiled and a later
            # one that did not, that version holds the first correction: "the corrections are not in the paper"
            # was false then.
            lines.append(
                "- The last edit did NOT compile. The last version that compiled was put back by code (sources "
                "and PDF). It holds the corrections made before that edit, in: " + ", ".join(changed)
                + ". The later corrections are not in the paper."
            )
        elif restored:
            lines.append(
                "- The edited paper did NOT compile. The version from before proofreading was put back by code "
                "(sources and PDF); the corrections are not in the paper."
                if agent_edited else
                "- The LaTeX sources did not compile as they were found (they had been changed after the last "
                "successful compilation, before proofreading). The last version that compiled was put back by "
                "code (sources and PDF)."
            )
        elif changed:
            lines.append("- Files corrected: " + ", ".join(changed))
            lines.append("- Compilation of the corrected paper: SUCCEEDED"
                         + (" (compiled by code after the agent's last edit)" if compiled_by_code else ""))
        else:
            lines.append("- No file was changed by the agent." + (
                "" if self._code_repairs else " The paper is as it was before proofreading."))
        lines.append(f"- Paper: {paper.get('pdf', 'final_paper.pdf does not exist')}")
        try:
            defects = paper_defects(self.workspace_dir) if "pdf" in paper else []
        except Exception:  # noqa: BLE001
            defects = []
        lines.append("- Defects code still finds in the paper: " + ("; ".join(defects)[:900] if defects else "none"))
        # An agent that stopped with an error is called once more (BaseResearchAgent): the report file, which
        # marks this stage as finished, is then written by the second call.
        again = bool(self.last_error) and self.runs < self.MAX_CALLS_AFTER_AN_ERROR
        from ..run_state import REVIEW_FILE
        reviewed = os.path.isfile(os.path.join(self.workspace_dir, REVIEW_FILE))
        if again:
            lines.append("- Next: call proofreading_agent ONCE more with the same task.")
        elif reviewed or "pdf" not in paper:
            lines.append("- Next: give your final answer now. Do not call another agent for the paper.")
        else:
            lines.append(
                f"- Next: this paper has no review ({REVIEW_FILE} does not exist). If reviewer_agent was called "
                "fewer than 2 times in this run, call it now; otherwise give your final answer and say that the "
                "paper was not reviewed."
            )
        status = "\n".join(lines)
        if again:
            return f"{report}\n\n{status}"
        try:
            from ..run_state import review_text
            said = restore_latex_backslashes(review_text(self.last_answer).strip()) or (
                f"(no answer: the agent stopped with an error, {self.last_error})" if self.last_error else "(no answer)")
            path = os.path.join(self.workspace_dir, PROOFREADING_FILE)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("# Proofreading report\n\n"
                         f"(Written {time.strftime('%Y-%m-%d %H:%M')}; the status block is written by code.)\n\n"
                         "## What the agent reported\n\n" + said + "\n\n" + status + "\n")
        except OSError:
            pass
        return f"{report}\n\n{status}"

    def _kept_sources(self, paper: dict) -> dict:
        """Hashes of the LaTeX files of the last version that compiled (kept by code in .last_compiled/)."""
        from ..paper_workspace import LAST_COMPILED_DIR
        folder, hashes = os.path.join(self._paper_dir(paper), LAST_COMPILED_DIR), {}
        if not os.path.isdir(folder):
            return hashes
        for name in sorted(os.listdir(folder)):
            if name.endswith(".tex"):
                try:
                    with open(os.path.join(folder, name), "rb") as fh:
                        hashes[name] = hashlib.sha1(fh.read()).hexdigest()
                except OSError:
                    pass
        return hashes
