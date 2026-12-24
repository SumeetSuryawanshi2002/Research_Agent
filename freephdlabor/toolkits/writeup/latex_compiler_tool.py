"""
LaTeX Compiler Tool - Self-contained LaTeX to PDF compilation with error handling.

This tool provides complete LaTeX compilation without calling other tools.
"""

import json
import os
import subprocess
import tempfile
import shutil
import re
import unicodedata
from pathlib import Path
from typing import List, Dict, Any, Optional
from smolagents import Tool


class LaTeXCompilerTool(Tool):
    name = "latex_compiler_tool"
    description = """
    Compile LaTeX documents to PDF with comprehensive error handling.
    
    This tool compiles LaTeX source files to PDF format with automatic error fixing.
    It handles common LaTeX compilation issues including:
    - Missing packages (automatically uses standard packages)
    - Syntax errors and formatting issues
    - Bibliography compilation
    - Multi-pass compilation for references
    - Comprehensive error reporting
    
    The tool is self-contained and does not rely on other validation tools.
    
    Input: Path to main .tex file
    Output: JSON with compilation results and PDF path
    """
    
    inputs = {
        "latex_file_path": {
            "type": "string",
            "description": "Path to the main LaTeX file to compile"
        },
        "research_context": {
            "type": "string", 
            "description": "Research context for understanding content (optional)",
            "nullable": True
        },
        "max_fix_iterations": {
            "type": "integer",
            "description": "Maximum number of auto-fix attempts (default: 3)",
            "nullable": True
        },
        "force_compile": {
            "type": "boolean",
            "description": "Force compilation even with warnings (default: False)",
            "nullable": True
        }
    }
    
    output_type = "string"
    
    def __init__(self, working_dir: Optional[str] = None, model=None):
        """Initialize LaTeX Compiler Tool."""
        super().__init__()
        # Convert to absolute path to prevent nested directory issues
        self.working_dir = os.path.abspath(working_dir) if working_dir else None
        from ..model_utils import get_raw_model
        self.model = get_raw_model(model)
        # Outcome of the latest forward() call: {"success", "file", "errors"}; None before the first one.
        self.last_result = None
        # The same for the latest call that compiled the paper itself (final_paper.tex). How the paper stands is
        # read from this one: a section file compiled by itself fails, and that says nothing about the paper.
        self.last_paper_result = None
        # Names pdflatex still reported as undefined after the latest successful compilation (they print as "?").
        self.last_undefined = []

        # Initialize citation search tool for automated resolution
        try:
            from .citation_search_tool import CitationSearchTool
            self.citation_search_tool = CitationSearchTool()
        except ImportError:
            self.citation_search_tool = None
        
    FAILED_PDF_SUFFIX = ".failed_compile.pdf"

    def forward(self, latex_file_path: str, research_context: str = "",
                max_fix_iterations: int = 3, force_compile: bool = False) -> str:
        """Compile, then record the outcome in `self.last_result` for the agent's code-written status.

        pdflatex writes a PDF even when it stops on errors. Left as final_paper.pdf, that half-made file was
        validated and would have been reviewed as "the paper" (thirteenth run). After a failed compilation it is
        moved to final_paper.failed_compile.pdf; a successful one removes that file.
        """
        result = self._compile(latex_file_path, research_context, max_fix_iterations, force_compile)
        try:
            parsed = json.loads(result)
        except ValueError:
            return result
        from ...paper_workspace import is_the_paper
        the_paper = is_the_paper(latex_file_path)
        errors = parsed.get("compilation_errors") or ([parsed["error"]] if parsed.get("error") else [])
        undefined = list(parsed.get("undefined_references") or []) + list(parsed.get("undefined_citations") or [])
        result = self._short_result(parsed, latex_file_path)
        self.last_result = {
            "success": bool(parsed.get("success")),
            "file": latex_file_path,
            "errors": [str(e)[:300] for e in errors[:3]],
        }
        if the_paper:
            self.last_paper_result = self.last_result
            self.last_undefined = undefined
        try:
            tex_path = latex_file_path
            if self.working_dir and not os.path.isabs(tex_path):
                tex_path = self._safe_path(tex_path)
            pdf_path = os.path.splitext(tex_path)[0] + ".pdf"
            failed_pdf = os.path.splitext(tex_path)[0] + self.FAILED_PDF_SUFFIX
            if parsed.get("success"):
                if os.path.exists(failed_pdf):
                    os.remove(failed_pdf)
                # A later edit may break the paper; this copy is what the agents put back then.
                from ...paper_workspace import keep_compiled_version
                keep_compiled_version(tex_path)
            elif os.path.exists(pdf_path):
                os.replace(pdf_path, failed_pdf)
                parsed["note"] = (
                    f"The PDF of this failed compilation was moved to {os.path.basename(failed_pdf)}; "
                    f"{os.path.basename(pdf_path)} exists only after a compilation that succeeds."
                )
                from ...paper_workspace import LAST_COMPILED_DIR
                if the_paper and os.path.isfile(
                        os.path.join(os.path.dirname(tex_path), LAST_COMPILED_DIR, os.path.basename(pdf_path))):
                    parsed["note"] += (
                        f" The last version that compiled is kept in {LAST_COMPILED_DIR}/ (sources and PDF). If "
                        "you cannot fix this error, say so in your final answer: that version is put back "
                        "automatically. Do not copy files from that folder yourself."
                    )
                result = json.dumps(parsed, indent=1)
        except Exception:  # e.g. the .tex file does not exist: there is no PDF to move either
            pass
        return result

    MAX_ERRORS_SHOWN = 5
    ERROR_CONTEXT_LINES = 12
    FULL_LOG_SUFFIX = ".compile_log.txt"

    def _short_result(self, parsed: dict, latex_file_path: str) -> str:
        """The result the agent reads: errors and the lines around the first one, not pdflatex's whole output.

        Thirteenth run: each failed compilation returned the complete output of pdflatex (every font and
        package file it opened), several thousand tokens per attempt, 13 attempts. That alone pushed the
        writeup agent's prompt to the limit of the model's window. The complete output goes to a file.
        """
        raw = parsed.pop("raw_latex_log", "") or ""
        log = [str(line) for line in parsed.pop("compilation_log", []) or []]
        full = "\n".join(log) + ("\n\n" + raw if raw else "")
        try:
            tex_path = latex_file_path
            if self.working_dir and not os.path.isabs(tex_path):
                tex_path = self._safe_path(tex_path)
            log_path = os.path.splitext(tex_path)[0] + self.FULL_LOG_SUFFIX
            with open(log_path, "w", encoding="utf-8") as fh:
                fh.write(full)
            parsed["full_log_file"] = os.path.relpath(log_path, self.working_dir) if self.working_dir else log_path
        except Exception:
            pass
        fixes = [str(f) for f in parsed.get("fixes_applied") or []]
        if len(fixes) > 12:
            parsed["fixes_applied"] = fixes[:12] + [f"... and {len(fixes) - 12} more (see the full log file)"]
        from ...paper_workspace import PAPER_MAIN, is_the_paper
        if not is_the_paper(latex_file_path):
            # A section compiled by itself, or a test file that includes one section: labels and citations of
            # the other files are undefined in it, and that is no defect of the paper.
            for key in ("undefined_references", "undefined_citations", "no_citation_resolved"):
                parsed.pop(key, None)
            parsed["this_file_is_not_the_paper"] = (
                f"The paper is {PAPER_MAIN}.tex, which includes the section files. A section file cannot be "
                "compiled by itself (it has no \\documentclass), and in any other file the references to labels "
                f"of the other sections are undefined. Nothing was repaired here. Compile {PAPER_MAIN}.tex to "
                "check the paper."
            )
        if parsed.get("success"):
            for key in ("undefined_references", "undefined_citations"):
                if not parsed.get(key):
                    parsed.pop(key, None)
            if not parsed.get("no_citation_resolved"):
                parsed.pop("no_citation_resolved", None)
            if parsed.get("no_citation_resolved"):
                parsed["note"] = (
                    "The PDF was made, but NO citation of the paper was resolved: every citation prints as '?'. "
                    "BibTeX produced no entries (see the lines starting with 'bibtex' in the full log file). "
                    "Do not remove the citations from the text. Look at references.bib for an entry with a "
                    "missing brace or comma; if you cannot find the cause, say so in your final answer."
                )
            elif parsed.get("undefined_references") or parsed.get("undefined_citations"):
                parsed["note"] = (
                    "The PDF was made, but the names listed as undefined have no target: a reference prints as "
                    "'??' and a citation as '?'. They could not be repaired automatically. Search the section "
                    "files for each name with search_keyword and remove that \\ref or \\cite, then compile again."
                )
            return json.dumps(parsed, indent=1)
        errors = [str(e)[:400] for e in parsed.get("compilation_errors") or []]
        parsed["compilation_errors"] = errors[: self.MAX_ERRORS_SHOWN]
        if len(errors) > self.MAX_ERRORS_SHOWN:
            parsed["more_errors"] = len(errors) - self.MAX_ERRORS_SHOWN
        lines = raw.splitlines()
        first = next((i for i, line in enumerate(lines) if line.startswith("!")), None)
        if first is not None:
            start = max(0, first - 3)
            parsed["first_error_in_log"] = "\n".join(line[:200] for line in lines[start:first + self.ERROR_CONTEXT_LINES])
            parsed["how_to_read_it"] = (
                "The line starting with '!' is the error; 'l.<number>' below it is the line of the file being "
                "read. Fix that line in the section file. Do not edit .sty, .bst or .cls files."
            )
            if self._error_is_in_the_bibliography(lines[:first]):
                parsed["how_to_read_it"] = (
                    "The line starting with '!' is the error. pdflatex was reading the .bbl file, the "
                    "bibliography that BibTeX writes from references.bib: the fault is in an entry of "
                    "references.bib, not in a section file. The words after 'l.<number>' are from that entry. "
                    "Most often it is a character LaTeX reads as a command (&, %, #, _ or ^ in a title or a "
                    "journal name): put a backslash before it in references.bib with replace_text, then "
                    "compile again. Do not edit the .bbl file."
                )
            unprintable = self._UNPRINTABLE.search("\n".join(lines[first:first + self.ERROR_CONTEXT_LINES]))
            if unprintable:
                parsed["how_to_read_it"] = (
                    f"pdflatex cannot print the character U+{unprintable.group(1).upper()} that the error shows, "
                    "and it has no plain form that code could put in its place without changing what the text "
                    "says. Find the character with search_keyword in the section files and in references.bib "
                    "and replace it there with replace_text: a symbol by its LaTeX command in a formula, "
                    "letters of another script by Latin letters. Then compile again."
                )
        return json.dumps(parsed, indent=1)

    # "(./final_paper.bbl": pdflatex opening the bibliography. "No file final_paper.bbl." opens nothing.
    _BBL_OPENED = re.compile(r"\([^()\s]*\.bbl")
    # A report about a badly filled line, with the text of the paragraph pdflatex shows below it.
    _BOX_REPORT = re.compile(r"(?m)^(?:Under|Over)full \\[hv]box[^\n]*\n(?:[^\n]+\n)*")

    @classmethod
    def _error_is_in_the_bibliography(cls, lines_before_error: List[str]) -> bool:
        """True when pdflatex had opened the .bbl file and not closed it when the error came. pdflatex prints
        "(" and the name when it opens a file and ")" when it closes it.

        The name alone does not say it: the first pass prints "No file final_paper.bbl." when there is no
        bibliography yet, and every error after that line was reported as one of references.bib. A ")" in
        the text of a paragraph that pdflatex shows with an "Underfull" report closes no file either.
        """
        text = "\n".join(lines_before_error) + "\n"
        text = re.sub(r"(?m)^(.{79})\n", r"\1", text)        # pdflatex breaks its lines after 79 characters
        text = cls._BOX_REPORT.sub("", text)
        openings = list(cls._BBL_OPENED.finditer(text))
        if not openings:
            return False
        depth = 0                      # files opened inside the .bbl; below zero, the .bbl itself was closed
        for character in text[openings[-1].end():]:
            if character == "(":
                depth += 1
            elif character == ")":
                depth -= 1
                if depth < 0:
                    return False
        return True

    def _compile(self, latex_file_path: str, research_context: str = "",
                 max_fix_iterations: int = 3, force_compile: bool = False) -> str:
        """
        Compile LaTeX document to PDF.
        
        Args:
            latex_file_path: Path to .tex file
            research_context: Research context (optional)
            max_fix_iterations: Max auto-fix attempts
            force_compile: Force compilation despite warnings
            
        Returns:
            JSON string with compilation results
        """
        try:
            # Resolve file path with duplication protection
            if self.working_dir and not os.path.isabs(latex_file_path):
                latex_file_path = self._safe_path(latex_file_path)
            
            if not os.path.exists(latex_file_path):
                return json.dumps({
                    "success": False,
                    "error": f"LaTeX file not found: {latex_file_path}",
                    "pdf_path": None
                })
            
            compilation_log = []
            fixes_applied = []
            
            # Clean common artifacts first
            cleaned, clean_log = self._clean_latex_artifacts(latex_file_path)
            if cleaned:
                fixes_applied.extend(clean_log)
                compilation_log.append(f"Applied cleaning fixes: {', '.join(clean_log)}")

            # Unicode letters (alpha, beta, en dash, curly quotes...) that pdflatex cannot typeset, and
            # \includegraphics of files that do not exist. Sixth run: 40 compile->fix->compile steps because the
            # agent replaced the text "\u03b1" instead of the character. Fixed here, across main + \input files.
            unicode_fixed, unicode_log = self._fix_unicode_and_missing_graphics(latex_file_path)
            if unicode_fixed:
                fixes_applied.extend(unicode_log)
                compilation_log.append(f"Applied text fixes: {', '.join(unicode_log)}")

            # Automated citation resolution before compilation
            citation_resolved, citation_log = self._resolve_citations_automatically(latex_file_path)
            if citation_resolved:
                fixes_applied.extend(citation_log)
                compilation_log.append(f"Applied citation resolution: {', '.join(citation_log)}")

            # The repairs below read the whole document: every label, every bibliography key. Only the paper's
            # main file gives that. For a section compiled by itself, or a test file that includes one section,
            # every reference to another section would count as missing and be replaced by words in the real
            # section file. They are made for the paper only.
            from ...paper_workspace import is_the_paper
            the_paper = is_the_paper(latex_file_path)

            # A title with "&" or "%" in references.bib stops pdflatex inside the bibliography.
            if the_paper:
                printable, bib_log = self._make_bibliography_printable(latex_file_path)
                if printable:
                    fixes_applied.extend(bib_log)
                    compilation_log.append(f"Made the bibliography printable: {', '.join(bib_log)}")

            # \ref to a label that does not exist prints as "??", \cite of a key that is not in the bibliography
            # as "?", and pdflatex reports success either way. Sixteenth run: one such mark, and the paper was
            # refused twice for it with a message that named neither the label nor the file. Repaired here.
            if the_paper:
                repaired, repair_log = self._repair_references_and_citations(latex_file_path)
                if repaired:
                    fixes_applied.extend(repair_log)
                    compilation_log.append(f"Repaired references and citations: {', '.join(repair_log)}")

            # Attempt compilation with auto-fixing
            repaired_from_log = False
            for iteration in range(max_fix_iterations + 1):
                compilation_log.append(f"\n--- Compilation Attempt {iteration + 1} ---")

                # Compile to PDF
                compile_result = self._compile_latex_to_pdf(latex_file_path)
                compilation_log.extend(compile_result['log'])

                if compile_result['success']:
                    # What pdflatex itself still calls undefined (for example a key that BibTeX rejected):
                    # removed by name, then one more compilation.
                    undefined = self._undefined_names(latex_file_path)
                    if the_paper and (undefined["references"] or undefined["citations"]) and not repaired_from_log:
                        repaired_from_log = True
                        before_repair = self._document_texts(latex_file_path)
                        repaired, repair_log = self._repair_undefined_names(latex_file_path, undefined)
                        if repaired:
                            again = self._compile_latex_to_pdf(latex_file_path)
                            compilation_log.extend(again['log'])
                            if again['success']:
                                fixes_applied.extend(repair_log)
                                compilation_log.append(
                                    f"Repaired what pdflatex reported as undefined: {', '.join(repair_log)}")
                            else:
                                # a repair must never cost the paper: undo it and compile the version that worked
                                for path, text in before_repair.items():
                                    with open(path, 'w', encoding='utf-8') as f:
                                        f.write(text)
                                compilation_log.append("The repair of undefined names did not compile; it was undone.")
                                again = self._compile_latex_to_pdf(latex_file_path)
                                compilation_log.extend(again['log'])
                                if not again['success']:
                                    compile_result = again
                                    break
                            compile_result = again
                            undefined = self._undefined_names(latex_file_path)
                    return json.dumps({
                        "success": True,
                        "pdf_path": compile_result['pdf_path'],
                        "fixes_applied": fixes_applied,
                        "undefined_references": undefined["references"],
                        "undefined_citations": undefined["citations"],
                        "no_citation_resolved": bool(undefined["citations"]) and self._no_citation_resolved(
                            latex_file_path, undefined),
                        "compilation_log": compilation_log,
                        "iterations_used": iteration + 1
                    })
                
                # If failed and we have more iterations, try to auto-fix
                if iteration < max_fix_iterations:
                    # A character pdflatex names as one it cannot print: replaced, and the paper compiled again.
                    replaced, replace_log = self._replace_unprintable_characters(latex_file_path, compile_result)
                    if replaced:
                        fixes_applied.extend(replace_log)
                        compilation_log.append(
                            f"Replaced characters pdflatex cannot print: {', '.join(replace_log)}")
                        continue
                    compilation_log.append("Attempting auto-fix...")
                    fixed = self._auto_fix_common_errors(latex_file_path, compile_result['errors'])
                    if fixed:
                        fixes_applied.append(f"iteration_{iteration + 1}_auto_fix")
                        compilation_log.append("Auto-fix applied, retrying...")
                        continue
                    else:
                        compilation_log.append("Auto-fix failed, stopping iterations")
                        break
            
            # All attempts failed
            return json.dumps({
                "success": False,
                "error": "LaTeX compilation failed after all attempts",
                "pdf_path": None,
                "compilation_errors": compile_result.get('errors', []),
                "raw_latex_log": compile_result.get('raw_latex_log', ''),
                "fixes_applied": fixes_applied,
                "compilation_log": compilation_log
            })
        
        except FileNotFoundError as e:
            # Specific handling for file not found - provide clear feedback to agent
            return json.dumps({
                "success": False,
                "error": str(e),
                "error_type": "FileNotFoundError",
                "pdf_path": None,
                "suggestion": "Please check the LaTeX file path and ensure the file exists in the workspace."
            })
            
        except PermissionError as e:
            # Specific handling for permission errors - guide agent to use correct paths
            return json.dumps({
                "success": False,
                "error": str(e),
                "error_type": "PermissionError",
                "pdf_path": None,
                "suggestion": "Use relative paths within the workspace instead of absolute paths."
            })
            
        except Exception as e:
            return json.dumps({
                "success": False,
                "error": f"LaTeX compilation failed: {str(e)}",
                "pdf_path": None
            })

    @staticmethod
    def _read_text(path: str) -> str:
        try:
            with open(path, 'r', encoding='utf-8', errors='replace') as f:
                return f.read()
        except OSError:
            return ""

    def _document_texts(self, latex_file_path: str) -> Dict[str, str]:
        """{path: text} of the main file and the files it includes."""
        return {path: self._read_text(path) for path in self._find_all_latex_files(latex_file_path)
                if os.path.exists(path)}

    def _bibliography_files(self, latex_file_path: str, texts: Dict[str, str]) -> List[str]:
        """The .bib files the document names (references.bib when it names none)."""
        main_dir = os.path.dirname(latex_file_path)
        names = [name.strip() for text in texts.values()
                 for listed in re.findall(r'\\(?:bibliography|addbibresource)\{([^}]*)\}', text)
                 for name in listed.split(',') if name.strip()]
        return [os.path.join(main_dir, name if name.endswith(".bib") else name + ".bib")
                for name in dict.fromkeys(names or ["references"])]

    def _make_bibliography_printable(self, latex_file_path: str) -> tuple[bool, List[str]]:
        """Before compiling: escape what LaTeX cannot print as it stands in the .bib files of the paper.

        BibTeX copies a title into the .bbl file as it is. "&", "%", "#" or "_" there, or a Greek letter, stops
        pdflatex in its second pass with an error on a line of a file no agent wrote.
        """
        from ...paper_workspace import sanitize_bibliography
        changed, fixes = False, []
        try:
            for bib in self._bibliography_files(latex_file_path, self._document_texts(latex_file_path)):
                try:
                    with open(bib, 'r', encoding='utf-8', newline='') as f:
                        original = f.read()
                except (OSError, UnicodeDecodeError):
                    continue
                text = original.replace("\r\n", "\n")
                counts = {ch: text.count(ch) for ch in self.UNICODE_REPLACEMENTS if ch in text}
                for ch in counts:
                    text = text.replace(ch, self.UNICODE_REPLACEMENTS[ch])
                text, bib_fixes = sanitize_bibliography(text)
                name = os.path.basename(bib)
                if counts:
                    fixes.append(f"{name}: replaced unicode " + ", ".join(f"{c}x{n}" for c, n in counts.items()))
                fixes.extend(f"{name}: {fix}" for fix in bib_fixes)
                if "\r\n" in original:
                    text = text.replace("\n", "\r\n")
                if text != original:
                    with open(bib, 'w', encoding='utf-8', newline='') as f:
                        f.write(text)
                    changed = True
        except Exception as e:  # noqa: BLE001 - a check that cannot run must not stop the compilation
            return False, [f"bibliography check error: {e}"]
        return changed, fixes

    _UNPRINTABLE = re.compile(r"Unicode char(?:acter)?[^\n(]*\(U\+([0-9A-Fa-f]{4,6})\)")
    _PLAIN_TEXT = re.compile(r"[A-Za-z0-9 .,;:!?'()/+=*-]+")
    # Symbols pdflatex may name as unprintable, each with the LaTeX command that prints it.
    _SYMBOL_COMMANDS = {
        "∈": "in", "∉": "notin", "∋": "ni", "≪": "ll", "≫": "gg", "∆": "Delta", "∇": "nabla", "∂": "partial",
        "⋅": "cdot", "∙": "cdot", "∘": "circ", "◦": "circ", "∼": "sim", "≃": "simeq", "≅": "cong", "≡": "equiv",
        "∝": "propto", "√": "surd", "∑": "sum", "∏": "prod", "∫": "int", "∀": "forall", "∃": "exists",
        "∅": "emptyset", "∩": "cap", "∪": "cup", "⊂": "subset", "⊃": "supset", "⊆": "subseteq", "⊇": "supseteq",
        "∧": "wedge", "∨": "vee", "⊕": "oplus", "⊗": "otimes", "⊙": "odot", "⊥": "perp", "∥": "parallel",
        "∗": "ast", "⋆": "star", "★": "star", "ℓ": "ell", "ℏ": "hbar", "↑": "uparrow", "↓": "downarrow",
        "↔": "leftrightarrow", "⇒": "Rightarrow", "⇐": "Leftarrow", "⇔": "Leftrightarrow", "↦": "mapsto",
        "⟶": "longrightarrow", "⟵": "longleftarrow", "≲": "lesssim", "≳": "gtrsim", "≺": "prec", "≻": "succ",
        "⊤": "top", "∖": "setminus", "∣": "mid", "∤": "nmid", "∓": "mp", "≜": "triangleq", "□": "square",
        "■": "blacksquare", "△": "triangle", "•": "bullet", "✗": "times", "✘": "times", "✔": "checkmark",
        "Ξ": "Xi", "Π": "Pi", "Υ": "Upsilon", "ϵ": "epsilon", "ϑ": "vartheta", "ϕ": "phi", "ϱ": "varrho",
        "ℝ": "mathbb{R}", "ℕ": "mathbb{N}", "ℤ": "mathbb{Z}", "ℚ": "mathbb{Q}", "ℂ": "mathbb{C}",
        "𝔼": "mathbb{E}", "ℙ": "mathbb{P}", "𝒩": "mathcal{N}", "ℒ": "mathcal{L}", "𝒟": "mathcal{D}",
        "𝒪": "mathcal{O}",
    }
    # Letters that have no accent to take away, with the letters usually written for them.
    _LETTERS_WITHOUT_AN_ACCENT = {
        "đ": "d", "Đ": "D", "ð": "d", "Ð": "D", "ł": "l", "Ł": "L", "ø": "o", "Ø": "O", "ħ": "h", "Ħ": "H",
        "ŧ": "t", "Ŧ": "T", "ı": "i", "ŋ": "n", "Ŋ": "N", "þ": "th", "Þ": "Th", "ß": "ss", "æ": "ae", "Æ": "AE",
        "œ": "oe", "Œ": "OE",
    }

    @classmethod
    def _printable_form(cls, character: str) -> Optional[str]:
        """What can stand for `character` in a paper that pdflatex compiles, or None when nothing says the same."""
        if character in cls._SYMBOL_COMMANDS:
            return "\\ensuremath{\\%s}" % cls._SYMBOL_COMMANDS[character]
        if character in cls._LETTERS_WITHOUT_AN_ACCENT:
            return cls._LETTERS_WITHOUT_AN_ACCENT[character]
        category = unicodedata.category(character)
        if category in ("Cf", "Cc", "Mn", "Mc", "Me"):     # shows nothing by itself: a zero-width space, an accent
            return ""
        if category == "Pd" or character == "\u2212":
            return "-"
        if category == "Zs":
            return " "
        plain = unicodedata.normalize("NFKC", character).replace("\u2044", "/")
        if cls._PLAIN_TEXT.fullmatch(plain):
            return plain
        letters = "".join(c for c in unicodedata.normalize("NFKD", character) if not unicodedata.combining(c))
        if letters.isascii() and letters.isalpha():
            return letters                                  # a letter with an accent pdflatex has no glyph for
        return None

    def _replace_unprintable_characters(self, latex_file_path: str, compile_result: dict) -> tuple[bool, List[str]]:
        """After a failed compilation: replace the characters pdflatex itself named as unprintable.

        "! LaTeX Error: Unicode character X (U+2010) not set up for use with LaTeX" stops the compilation for a
        hyphen that a publisher's metadata wrote as U+2010, a minus sign, a script letter in a title. The table
        of replacements above holds the common ones; for any other, pdflatex's report gives the code point.
        That character is replaced in the document's files and its .bib files by what says the same: a symbol
        by its LaTeX command, a letter with an accent pdflatex cannot set by the letter, a dash by "-", a
        ligature by its letters; a character that shows nothing (a zero-width space) is removed.

        A character that has no such form is left where it is, and the error with it. Taking it out made the
        paper compile and changed what it says without a word: "p ≪ 0.05" became "p 0.05" and a name lost a
        letter. The agent is told which character it is and replaces it.
        """
        report = "\n".join([str(compile_result.get("raw_latex_log") or "")]
                           + [str(error) for error in compile_result.get("errors") or []])
        replacements = {}
        for point in dict.fromkeys(match.group(1) for match in self._UNPRINTABLE.finditer(report)):
            try:
                character = chr(int(point, 16))
            except (ValueError, OverflowError):
                continue
            if ord(character) < 128:
                continue
            printable = self._printable_form(character)
            if printable is not None:
                replacements[character] = printable
        if not replacements:
            return False, []
        accents = any(unicodedata.combining(character) for character in replacements)
        changed, fixes = False, []
        try:
            main_dir = os.path.dirname(latex_file_path)
            paths = [path for path in self._find_all_latex_files(latex_file_path) if os.path.exists(path)]
            paths += self._bibliography_files(latex_file_path, self._document_texts(latex_file_path))
            for path in dict.fromkeys(paths):
                try:
                    with open(path, 'r', encoding='utf-8', newline='') as f:
                        original = f.read()
                except (OSError, UnicodeDecodeError):
                    continue
                # "e" followed by an accent of its own is the letter "é", which pdflatex prints
                text = unicodedata.normalize("NFC", original) if accents else original
                for character, printable in replacements.items():
                    if character in text:
                        text = text.replace(character, printable)
                        fixes.append(f"{os.path.relpath(path, main_dir)}: U+{ord(character):04X} cannot be printed "
                                     "by pdflatex; " + (f"replaced by '{printable}'" if printable
                                                        else "removed (it shows nothing by itself)"))
                if text != original:
                    with open(path, 'w', encoding='utf-8', newline='') as f:
                        f.write(text)
                    changed = True
        except Exception as e:  # noqa: BLE001 - a repair that cannot run must not hide the compilation's own error
            return False, [f"unprintable character repair error: {e}"]
        return changed, fixes

    def _bibliography_keys(self, latex_file_path: str, texts: Dict[str, str]) -> set:
        """The keys a \\cite can resolve to: entries of the .bib files the document names, and its \\bibitem keys."""
        keys = set()
        for bib in self._bibliography_files(latex_file_path, texts):
            keys.update(re.findall(r'@\w+\s*\{\s*([^,\s]+)\s*,', self._read_text(bib)))
        for text in texts.values():
            keys.update(key.strip() for key in re.findall(r'\\bibitem(?:\[[^\]]*\])?\{([^}]*)\}', text))
        return keys

    def _write_repaired(self, latex_file_path: str, texts: Dict[str, str], repair) -> tuple[bool, List[str]]:
        """Apply `repair(text) -> (text, fixes)` to every file of the document; write the ones that changed."""
        main_dir, changed, fixes = os.path.dirname(latex_file_path), False, []
        for path, text in texts.items():
            repaired, file_fixes = repair(text)
            if repaired != text:
                with open(path, 'w', encoding='utf-8') as f:
                    f.write(repaired)
                changed = True
            fixes.extend(f"{os.path.relpath(path, main_dir)}: {fix}" for fix in file_fixes)
        return changed, fixes

    def _repair_references_and_citations(self, latex_file_path: str) -> tuple[bool, List[str]]:
        """Before compiling: every \\ref gets an existing label or becomes words, every \\cite key is in the bibliography."""
        from ...paper_workspace import label_names, repair_citations, repair_references
        try:
            texts = self._document_texts(latex_file_path)
            labels = set().union(*(label_names(text) for text in texts.values())) if texts else set()
            keys = self._bibliography_keys(latex_file_path, texts)

            def repair(text):
                text, ref_fixes = repair_references(text, labels)
                text, cite_fixes = repair_citations(text, keys)
                return text, ref_fixes + cite_fixes

            return self._write_repaired(latex_file_path, texts, repair)
        except Exception as e:  # noqa: BLE001 - a repair that cannot run must not stop the compilation
            return False, [f"reference repair error: {e}"]

    def _undefined_names(self, latex_file_path: str) -> Dict[str, List[str]]:
        """What the log of the last pdflatex pass reports as undefined, by name."""
        from ...paper_workspace import undefined_in_latex_log
        return undefined_in_latex_log(self._read_text(os.path.splitext(latex_file_path)[0] + ".log"))

    def _cited_keys(self, texts: Dict[str, str]) -> set:
        """Every citation key the document prints (a macro's parameter is not a key; a \\cite in a comment is
        not printed, and pdflatex reports nothing for it: counted as cited, it read as "one citation resolved"
        when none had, and every real citation was removed)."""
        from ...paper_workspace import CITE, without_comments
        return {key.strip() for text in texts.values() for match in CITE.finditer(without_comments(text))
                for key in match.group(3).split(",")
                if key.strip() and "\\" not in match.group(3) and "#" not in match.group(3)}

    def _no_citation_resolved(self, latex_file_path: str, undefined: Dict[str, List[str]]) -> bool:
        """True when pdflatex reports every key the document cites as undefined: the bibliography produced
        nothing (BibTeX stopped at a broken entry, a style file is missing, bibtex was not found)."""
        try:
            cited = self._cited_keys(self._document_texts(latex_file_path))
        except Exception:  # noqa: BLE001
            return False
        return bool(cited) and not (cited - set(undefined["citations"]))

    def _repair_undefined_names(self, latex_file_path: str, undefined: Dict[str, List[str]]) -> tuple[bool, List[str]]:
        """After compiling: remove by name what pdflatex reported as undefined.

        Citations are removed only when at least one citation of the paper did resolve. When none did, the
        bibliography itself failed, and removing "the undefined keys" would delete every citation of the paper
        from its text; they stay, and the result says so.
        """
        from ...paper_workspace import drop_citation_keys, label_names, repair_references
        try:
            texts = self._document_texts(latex_file_path)
            labels = set().union(*(label_names(text) for text in texts.values())) if texts else set()
            labels -= set(undefined["references"])
            keep_citations = self._no_citation_resolved(latex_file_path, undefined)

            def repair(text):
                text, ref_fixes = repair_references(text, labels)
                removed = []
                if not keep_citations:
                    text, removed = drop_citation_keys(text, undefined["citations"])
                return text, ref_fixes + [
                    f"\\cite{{{key}}}: BibTeX produced no entry for this key (it would print as '?'); removed"
                    for key in dict.fromkeys(removed)]

            return self._write_repaired(latex_file_path, texts, repair)
        except Exception as e:  # noqa: BLE001
            return False, [f"reference repair error: {e}"]

    def _resolve_citations_automatically(self, latex_file_path: str) -> tuple[bool, List[str]]:
        """
        Automatically resolve [CITE:...] tokens in LaTeX file and all included files.

        This method:
        1. Processes the main LaTeX file and all \\input{} files recursively
        2. Searches for all [CITE:description] patterns in each file
        3. For each pattern, checks if relevant citation exists in references.bib
        4. If not, uses citation search tool to find and add citations
        5. Replaces [CITE:description] with proper \\cite{key} format
        6. Repeats until no [CITE:...] patterns remain

        Returns:
            (bool, List[str]): (whether changes were made, list of fixes applied)
        """
        try:
            # Find references.bib path
            references_bib_path = os.path.join(os.path.dirname(latex_file_path), 'references.bib')

            # Load existing citations from references.bib
            existing_citations = self._load_citation_keys(references_bib_path)

            # Get all LaTeX files to process (main file + all \input{} files)
            files_to_process = self._find_all_latex_files(latex_file_path)

            all_fixes_applied = []
            global_changes_made = False

            # Process each file for citation resolution
            for file_path in files_to_process:
                if not os.path.exists(file_path):
                    all_fixes_applied.append(f"skipped missing file: {file_path}")
                    continue

                file_changed, file_fixes = self._resolve_citations_in_file(
                    file_path, existing_citations, references_bib_path
                )

                if file_changed:
                    global_changes_made = True

                # Add file context to fixes
                rel_path = os.path.relpath(file_path, os.path.dirname(latex_file_path))
                for fix in file_fixes:
                    all_fixes_applied.append(f"{rel_path}: {fix}")

            return global_changes_made, all_fixes_applied

        except Exception as e:
            return False, [f"citation resolution error: {str(e)}"]

    def _find_all_latex_files(self, main_file_path: str) -> List[str]:
        """The main file and every file it includes with \\input or \\include, however deep.

        Only the files named in the main file used to be read. A label in a file that a section includes
        (results.tex includes results_table.tex) was then unknown, and a correct reference to it was replaced
        by words. LaTeX looks included files up from the folder of the main file, at every depth.
        """
        files_to_process = [main_file_path]
        main_dir = os.path.dirname(main_file_path)
        queue = [main_file_path]
        while queue and len(files_to_process) < 200:
            current = queue.pop(0)
            try:
                with open(current, 'r', encoding='utf-8', errors='replace') as f:
                    content = re.sub(r'(?m)(?<!\\)%.*$', '', f.read())
            except OSError as e:
                if current == main_file_path:
                    print(f"Warning: Error scanning for \\input{{}} files: {e}")
                continue
            for input_file in re.findall(r'\\(?:input|include)\{([^}]+)\}', content):
                input_file = input_file.strip()
                if not input_file.endswith('.tex'):
                    input_file += '.tex'
                input_file_path = input_file if os.path.isabs(input_file) else os.path.join(main_dir, input_file)
                if input_file_path not in files_to_process:
                    files_to_process.append(input_file_path)
                    queue.append(input_file_path)
        return files_to_process

    def _search_citation_with_retry(self, description: str, max_attempts: int = 5) -> Optional[Dict[str, Any]]:
        """
        Search for citation with retry logic for transient failures.

        Semantic Scholar API often returns 500 Internal Server Errors which are
        transient. This method retries with exponential backoff to handle these
        temporary failures, significantly improving citation resolution success rate.

        Args:
            description: Citation description to search for
            max_attempts: Maximum number of retry attempts (default: 5)

        Returns:
            Citation dict if found, None if all attempts fail
        """
        import time
        import json

        if not self.citation_search_tool:
            return None

        for attempt in range(max_attempts):
            try:
                search_result = self.citation_search_tool.forward(
                    search_query=description,
                    max_results=1,
                    search_source="both"
                )

                # Parse search result
                if search_result and '"success": true' in search_result.lower():
                    result_data = json.loads(search_result)
                    if result_data.get('citations'):
                        return result_data['citations'][0]

                # No results found - not a transient error, return None
                return None

            except Exception as e:
                error_str = str(e).lower()
                is_transient = (
                    '500' in error_str or
                    'internal server error' in error_str or
                    'timeout' in error_str or
                    'connection' in error_str or
                    '503' in error_str
                )

                if is_transient and attempt < max_attempts - 1:
                    # Exponential backoff: 2, 4, 8, 16, 32 seconds
                    wait_time = 2 ** (attempt + 1)
                    print(f"Warning: Citation search for '{description}' failed (attempt {attempt + 1}/{max_attempts}): {e}")
                    print(f"         Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                    continue
                else:
                    # Non-transient error or final attempt failed
                    if attempt == max_attempts - 1:
                        print(f"Warning: Citation search for '{description}' failed after {max_attempts} attempts: {e}")
                    return None

        return None

    def _resolve_citations_in_file(self, file_path: str, existing_citations: dict, references_bib_path: str) -> tuple[bool, List[str]]:
        """Resolve [CITE:...] tokens in a single file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            original_content = content
            fixes_applied = []

            # Pattern to find [CITE:description] or [cite:description] tokens (case-insensitive)
            cite_pattern = r'\[(?:CITE|cite):([^\]]+)\]'
            max_iterations = 10  # Prevent infinite loops
            iteration = 0

            while iteration < max_iterations:
                matches = list(re.finditer(cite_pattern, content))
                if not matches:
                    break  # No more [CITE:...] tokens found

                iteration += 1
                changes_made = False

                # Process each match
                for match in reversed(matches):  # Process in reverse to maintain positions
                    description = match.group(1).strip()
                    full_token = match.group(0)

                    # Try to find existing citation
                    existing_key = self._find_best_citation_match(description, existing_citations)

                    if existing_key:
                        # Use existing citation
                        replacement = f"\\cite{{{existing_key}}}"
                        content = content[:match.start()] + replacement + content[match.end():]
                        fixes_applied.append(f"resolved '{description}' to existing citation '{existing_key}'")
                        changes_made = True
                    else:
                        # Search for new citation with retry logic for transient failures
                        citation = self._search_citation_with_retry(description, max_attempts=5)

                        if citation:
                            # Successfully found citation
                            # Generate unique citation key
                            new_key = self._generate_citation_key(citation, existing_citations)

                            # Add to references.bib
                            if self._add_citation_to_bib(references_bib_path, new_key, citation):
                                existing_citations[new_key] = citation
                                replacement = f"\\cite{{{new_key}}}"
                                content = content[:match.start()] + replacement + content[match.end():]
                                fixes_applied.append(f"found and added new citation '{new_key}' for '{description}'")
                                changes_made = True
                            else:
                                # Failed to add citation to bib file, remove token
                                content = content[:match.start()] + content[match.end():]
                                fixes_applied.append(f"removed citation token '{description}' (failed to add to bib)")
                                changes_made = True
                        else:
                            # No citation found after all retries, remove token
                            content = content[:match.start()] + content[match.end():]
                            fixes_applied.append(f"removed citation token '{description}' (not found after retries)")
                            changes_made = True

                if not changes_made:
                    break  # No changes in this iteration, stop

            # Write back if changes were made
            if content != original_content:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                return True, fixes_applied

            return False, []

        except Exception as e:
            return False, [f"citation resolution error: {str(e)}"]

    def _load_citation_keys(self, bib_path: str) -> Dict[str, Dict[str, str]]:
        """Load citation keys and metadata from references.bib file."""
        if not os.path.exists(bib_path):
            return {}

        citations = {}
        try:
            with open(bib_path, 'r', encoding='utf-8') as f:
                content = f.read()

            # Split by '@' to get individual entries
            bib_entries = content.split('@')[1:]  # Skip empty first element

            for entry in bib_entries:
                if not entry.strip():
                    continue

                # Extract citation key (first identifier after the type)
                key_match = re.search(r'^\w+\{([^,\s]+)', entry)
                if key_match:
                    key = key_match.group(1)

                    # Extract title for description matching
                    title_match = re.search(r'title\s*=\s*\{([^}]*)\}', entry, re.DOTALL)
                    title = title_match.group(1).strip() if title_match else ""

                    # Clean title (remove newlines, extra spaces)
                    title = ' '.join(title.split())

                    citations[key] = {
                        'title': title,
                        'entry': entry.strip()
                    }

        except Exception as e:
            print(f"Warning: Error loading citations from {bib_path}: {e}")

        return citations

    def _find_best_citation_match(self, description: str, citations: Dict[str, Dict[str, str]]) -> Optional[str]:
        """
        Find exact citation key match only.

        No fuzzy matching - descriptive queries like 'dropout_paper' should be
        resolved via Semantic Scholar search, not keyword matching which produces
        incorrect citations (e.g., matching 'deep_learning_review' to a wildfire paper).

        Only returns a match if the description exactly matches an existing citation key.
        """
        # Exact key match only (e.g., [CITE:sanchez2011] when sanchez2011 exists)
        if description in citations:
            return description

        # No fuzzy matching - let Semantic Scholar API handle descriptive queries
        return None

    def _generate_citation_key(self, citation: Dict[str, Any], existing_citations: Dict[str, Dict[str, str]]) -> str:
        """Generate a unique citation key for a new citation."""
        # Extract author and year for key generation
        title = citation.get('title', 'Unknown')
        authors = citation.get('authors', [])
        year = citation.get('year', 'unknown')

        # Use first author's last name if available
        if authors and isinstance(authors, list) and authors:
            first_author = authors[0]
            if isinstance(first_author, str):
                author_name = first_author.split()[-1].lower()  # Get last name
            else:
                author_name = str(first_author).split()[-1].lower()
        else:
            # Use first word of title
            author_name = title.split()[0].lower() if title.split() else 'unknown'

        # Clean author name (remove non-alphanumeric)
        author_name = re.sub(r'[^a-z0-9]', '', author_name)

        # Create base key
        base_key = f"{author_name}{year}"

        # Ensure uniqueness
        key = base_key
        counter = 1
        while key in existing_citations:
            key = f"{base_key}_{counter}"
            counter += 1

        return key

    def _add_citation_to_bib(self, bib_path: str, key: str, citation: Dict[str, Any]) -> bool:
        """Add a new citation to references.bib file."""
        try:
            # Format citation as BibTeX entry
            entry_type = citation.get('entry_type', 'article')
            title = citation.get('title', 'Unknown Title')
            authors = citation.get('authors', [])
            year = citation.get('year', 'unknown')
            venue = citation.get('venue', '')
            url = citation.get('url', '')

            # Format authors
            if isinstance(authors, list):
                author_str = ' and '.join(str(author) for author in authors)
            else:
                author_str = str(authors) if authors else 'Unknown'

            # titles and names as LaTeX can print them ("&" and "%" are commands there)
            from ...paper_workspace import bib_value
            title, author_str, venue = bib_value(title), bib_value(author_str), bib_value(venue)

            # Create BibTeX entry
            bib_entry = f"""
@{entry_type}{{{key},
    title = {{{title}}},
    author = {{{author_str}}},
    year = {{{year}}}"""

            if venue:
                if entry_type.lower() == 'article':
                    bib_entry += f",\n    journal = {{{venue}}}"
                else:
                    bib_entry += f",\n    booktitle = {{{venue}}}"

            if url:
                bib_entry += f",\n    url = {{{url}}}"

            bib_entry += "\n}\n"

            # Append to references.bib
            with open(bib_path, 'a', encoding='utf-8') as f:
                f.write(bib_entry)

            return True

        except Exception as e:
            print(f"Error adding citation to bib file: {e}")
            return False

    @staticmethod
    def _find_tex_binary(name: str, env_var: str) -> Optional[str]:
        """Locate a TeX binary: env override, PATH lookup, then common TeX Live locations."""
        import glob
        import shutil

        override = os.environ.get(env_var)
        if override and os.path.isfile(override) and os.access(override, os.X_OK):
            return override
        found = shutil.which(name)
        if found:
            return found
        patterns = [
            f'/usr/bin/{name}', f'/usr/local/bin/{name}',
            f'/usr/local/texlive/*/bin/*/{name}', f'/opt/texlive/*/bin/*/{name}',
            os.path.expanduser(f'~/texlive/*/bin/*/{name}'),
            f'C:/texlive/*/bin/windows/{name}.exe', f'C:/texlive/*/bin/win32/{name}.exe',
            os.path.expandvars(f'%LOCALAPPDATA%/Programs/MiKTeX/miktex/bin/x64/{name}.exe'),
        ]
        for pattern in patterns:
            for path in sorted(glob.glob(pattern), reverse=True):
                if os.path.isfile(path) and os.access(path, os.X_OK):
                    return path
        return None

    def _find_pdflatex_path(self) -> Optional[str]:
        """Adaptively find pdflatex executable path (override with PDFLATEX_BIN)."""
        return self._find_tex_binary('pdflatex', 'PDFLATEX_BIN')

    def _find_bibtex_path(self) -> Optional[str]:
        """Adaptively find bibtex executable path (override with BIBTEX_BIN)."""
        return self._find_tex_binary('bibtex', 'BIBTEX_BIN')

    def _document_uses_bibliography(self, latex_file_path: str) -> bool:
        """Check if the LaTeX document uses bibliography commands."""
        try:
            with open(latex_file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            # Check for bibliography-related commands
            bib_patterns = [
                r'\\bibliography\s*\{',
                r'\\bibliographystyle\s*\{',
                r'\\cite\s*\{',
                r'\\citep\s*\{',
                r'\\citet\s*\{',
                r'\\nocite\s*\{'
            ]

            import re
            for pattern in bib_patterns:
                if re.search(pattern, content):
                    return True

            return False
        except Exception:
            return False

    def _compile_latex_to_pdf(self, latex_file_path: str) -> Dict[str, Any]:
        """Compile LaTeX file to PDF using proper pdflatex → bibtex → pdflatex → pdflatex sequence."""

        tex_dir = os.path.dirname(os.path.abspath(latex_file_path))
        tex_filename = os.path.basename(latex_file_path)
        tex_basename = tex_filename.replace('.tex', '')
        pdf_filename = tex_filename.replace('.tex', '.pdf')
        pdf_path = os.path.join(tex_dir, pdf_filename)

        log = []
        errors = []
        raw_latex_output = []  # Collect full pdflatex output for debugging

        try:
            # Change to directory containing tex file
            original_dir = os.getcwd()
            os.chdir(tex_dir)

            # Find executables
            pdflatex_path = self._find_pdflatex_path()
            bibtex_path = self._find_bibtex_path()

            if not pdflatex_path:
                log.append("ERROR: pdflatex not found in system")
                return {
                    "success": False,
                    "pdf_path": None,
                    "errors": ["pdflatex executable not found on system"],
                    "log": log,
                    "raw_latex_log": ""
                }

            # Set environment to include PATH and other needed variables
            env = os.environ.copy()
            pdflatex_dir = os.path.dirname(pdflatex_path)
            env['PATH'] = f"{pdflatex_dir}{os.pathsep}{env.get('PATH', '')}"
            # pdflatex breaks log lines at 79 characters, in the middle of a label name if need be
            env.setdefault('max_print_line', '1000')

            # Check if document uses bibliography
            needs_bibtex = self._document_uses_bibliography(latex_file_path)

            if needs_bibtex and not bibtex_path:
                log.append("WARNING: Document uses bibliography but bibtex not found")
                needs_bibtex = False  # Continue without bibtex if not available

            # Every compilation starts from the sources alone. The first pass reads what an earlier run left
            # behind: a .bbl with the title that stopped that run stops this one too, before BibTeX can write
            # a new one, however references.bib was corrected in between; an .aux or .out cut short by a run
            # that was killed does the same. The passes below write all of them again.
            self._remove_auxiliary_files(tex_dir, tex_basename, bibliography=needs_bibtex)

            # STEP 1: First pdflatex pass (creates .aux file)
            log.append(f"Step 1: Running first pdflatex pass on {tex_filename}")
            result1 = subprocess.run(
                [pdflatex_path, '-interaction=nonstopmode', tex_filename],
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                timeout=120,
                env=env
            )

            if result1.returncode != 0:
                log.append(f"First pdflatex pass failed with return code {result1.returncode}")
                errors.extend(self._parse_latex_errors(result1.stdout))
                errors.extend(self._parse_latex_errors(result1.stderr))
                # Capture full output for debugging
                raw_latex_output.append(f"=== First pdflatex pass stdout ===\n{result1.stdout}")
                raw_latex_output.append(f"=== First pdflatex pass stderr ===\n{result1.stderr}")
                return {
                    "success": False,
                    "pdf_path": None,
                    "errors": errors,
                    "log": log,
                    "raw_latex_log": "\n\n".join(raw_latex_output)
                }

            # STEP 2: Run bibtex if bibliography is used
            if needs_bibtex:
                log.append(f"Step 2: Running bibtex on {tex_basename}")
                result_bibtex = subprocess.run(
                    [bibtex_path, tex_basename],
                    capture_output=True,
                    text=True,
                    encoding='utf-8',
                    errors='replace',
                    timeout=60,
                    env=env
                )

                if result_bibtex.returncode != 0:
                    log.append(f"bibtex completed with warnings (return code {result_bibtex.returncode})")
                    if result_bibtex.stdout:
                        log.append(f"bibtex output: {result_bibtex.stdout}")
                    if result_bibtex.stderr:
                        log.append(f"bibtex errors: {result_bibtex.stderr}")
                else:
                    log.append("bibtex completed successfully")

                # STEP 3: Second pdflatex pass (incorporates bibliography)
                log.append(f"Step 3: Running second pdflatex pass to incorporate bibliography")
                result2 = subprocess.run(
                    [pdflatex_path, '-interaction=nonstopmode', tex_filename],
                    capture_output=True,
                    text=True,
                    encoding='utf-8',
                    errors='replace',
                    timeout=120,
                    env=env
                )

                if result2.returncode != 0:
                    log.append(f"Second pdflatex pass failed with return code {result2.returncode}")
                    errors.extend(self._parse_latex_errors(result2.stdout))
                    errors.extend(self._parse_latex_errors(result2.stderr))
                    # Capture full output for debugging
                    raw_latex_output.append(f"=== Second pdflatex pass stdout ===\n{result2.stdout}")
                    raw_latex_output.append(f"=== Second pdflatex pass stderr ===\n{result2.stderr}")
                    return {
                        "success": False,
                        "pdf_path": None,
                        "errors": errors,
                        "log": log,
                        "raw_latex_log": "\n\n".join(raw_latex_output)
                    }

                # STEP 4: Third pdflatex pass (resolves cross-references)
                log.append(f"Step 4: Running third pdflatex pass to resolve cross-references")
                result3 = subprocess.run(
                    [pdflatex_path, '-interaction=nonstopmode', tex_filename],
                    capture_output=True,
                    text=True,
                    encoding='utf-8',
                    errors='replace',
                    timeout=120,
                    env=env
                )

                if result3.returncode != 0:
                    log.append(f"Third pdflatex pass failed with return code {result3.returncode}")
                    errors.extend(self._parse_latex_errors(result3.stdout))
                    errors.extend(self._parse_latex_errors(result3.stderr))
                    # Capture full output for debugging
                    raw_latex_output.append(f"=== Third pdflatex pass stdout ===\n{result3.stdout}")
                    raw_latex_output.append(f"=== Third pdflatex pass stderr ===\n{result3.stderr}")
                    return {
                        "success": False,
                        "pdf_path": None,
                        "errors": errors,
                        "log": log,
                        "raw_latex_log": "\n\n".join(raw_latex_output)
                    }
            else:
                # Without a second pass every \ref prints as "??": the first pass only writes the labels down.
                log.append("No bibliography detected: skipping bibtex, running a second pdflatex pass for cross-references")
                result2 = subprocess.run(
                    [pdflatex_path, '-interaction=nonstopmode', tex_filename],
                    capture_output=True,
                    text=True,
                    encoding='utf-8',
                    errors='replace',
                    timeout=120,
                    env=env
                )
                if result2.returncode != 0:
                    log.append(f"Second pdflatex pass failed with return code {result2.returncode}")
                    errors.extend(self._parse_latex_errors(result2.stdout))
                    errors.extend(self._parse_latex_errors(result2.stderr))
                    raw_latex_output.append(f"=== Second pdflatex pass stdout ===\n{result2.stdout}")
                    raw_latex_output.append(f"=== Second pdflatex pass stderr ===\n{result2.stderr}")
                    return {
                        "success": False,
                        "pdf_path": None,
                        "errors": errors,
                        "log": log,
                        "raw_latex_log": "\n\n".join(raw_latex_output)
                    }

            # Check if PDF was created
            if os.path.exists(pdf_path):
                log.append(f"PDF successfully created: {pdf_path}")
                return {
                    "success": True,
                    "pdf_path": pdf_path,
                    "errors": [],
                    "log": log
                }
            else:
                log.append("PDF was not created despite successful compilation")
                return {
                    "success": False,
                    "pdf_path": None,
                    "errors": ["PDF file not generated"],
                    "log": log,
                    "raw_latex_log": "\n\n".join(raw_latex_output)
                }

        except subprocess.TimeoutExpired:
            log.append("LaTeX compilation timed out")
            return {
                "success": False,
                "pdf_path": None,
                "errors": ["Compilation timeout"],
                "log": log,
                "raw_latex_log": "\n\n".join(raw_latex_output)
            }
        except Exception as e:
            log.append(f"Compilation error: {str(e)}")
            return {
                "success": False,
                "pdf_path": None,
                "errors": [str(e)],
                "log": log,
                "raw_latex_log": "\n\n".join(raw_latex_output)
            }
        finally:
            os.chdir(original_dir)
    
    _AUXILIARY_SUFFIXES = (".aux", ".out", ".toc", ".lof", ".lot")

    def _remove_auxiliary_files(self, tex_dir: str, tex_basename: str, bibliography: bool) -> None:
        """Remove the files pdflatex and BibTeX wrote for this document in an earlier run. The .bbl goes only
        when BibTeX will run and write it again."""
        for suffix in self._AUXILIARY_SUFFIXES + ((".bbl",) if bibliography else ()):
            try:
                os.remove(os.path.join(tex_dir, tex_basename + suffix))
            except OSError:
                pass

    def _parse_latex_errors(self, output: str) -> List[str]:
        """Parse LaTeX compiler output for errors."""
        errors = []
        if not output:
            return errors
            
        lines = output.split('\n')
        for i, line in enumerate(lines):
            if line.startswith('!'):
                # This is an error line
                error_msg = line.strip()
                # Try to get the next line for more context
                if i + 1 < len(lines):
                    error_msg += " " + lines[i + 1].strip()
                errors.append(error_msg)
        
        return errors
    
    def _clean_latex_artifacts(self, latex_file_path: str) -> tuple[bool, List[str]]:
        """Clean common LaTeX artifacts and formatting issues."""
        
        try:
            with open(latex_file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            original_content = content
            fixes = []
            
            # Fix 1: Remove line numbers (e.g., "1→\section{Introduction}")
            import re
            if re.search(r'^\s*\d+→', content, re.MULTILINE):
                content = re.sub(r'^\s*\d+→', '', content, flags=re.MULTILINE)
                fixes.append("removed line numbers")
            
            # Fix 2: Fix JSON content in tex files
            if content.strip().startswith('{') and '"latex_content"' in content:
                try:
                    import json
                    json_data = json.loads(content)
                    if 'latex_content' in json_data:
                        content = json_data['latex_content']
                        fixes.append("extracted LaTeX from JSON")
                except:
                    pass
            
            # Fix 3: Common package issues - use standard packages
            if '\\usepackage[nonatbib]{neurips_2024}' in content:
                content = content.replace(
                    '\\usepackage[nonatbib]{neurips_2024}',
                    '\\usepackage[margin=1in]{geometry}\\n\\usepackage{natbib}'
                )
                fixes.append("replaced neurips_2024 with standard packages")
            
            # Fix 4: Handle ICML style package
            if '\\usepackage{icml2024}' in content or '\\usepackage[accepted]{icml2024}' in content:
                # Ensure ICML style files are in the compilation directory
                icml_files = ['icml2024.sty', 'icml2024.bst', 'algorithm.sty', 'algorithmic.sty', 'fancyhdr.sty']
                source_dir = os.path.dirname(os.path.abspath(__file__))
                compile_dir = os.path.dirname(latex_file_path)
                
                for icml_file in icml_files:
                    source_path = os.path.join(source_dir, icml_file)
                    dest_path = os.path.join(compile_dir, icml_file)
                    if os.path.exists(source_path) and not os.path.exists(dest_path):
                        import shutil
                        shutil.copy2(source_path, dest_path)
                        fixes.append(f"copied {icml_file} to compilation directory")
            
            # Write back if changes were made
            if content != original_content:
                with open(latex_file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                return True, fixes
            
            return False, []
            
        except Exception as e:
            return False, [f"cleaning error: {str(e)}"]
    
    # Characters pdflatex (T1/OT1 fonts, inputenc utf8) rejects with "Unicode character ... not set up for use".
    # Math symbols are wrapped in \ensuremath so they work in text and in math mode.
    UNICODE_REPLACEMENTS = {
        **{chr(0x3B1 + i): "\\ensuremath{\\%s}" % n for i, n in enumerate(
            ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda",
             "mu", "nu", "xi", "o", "pi", "rho", "varsigma", "sigma", "tau", "upsilon", "phi", "chi", "psi",
             "omega"]) if n != "o"},
        "Γ": "\\ensuremath{\\Gamma}", "Δ": "\\ensuremath{\\Delta}", "Θ": "\\ensuremath{\\Theta}",
        "Λ": "\\ensuremath{\\Lambda}", "Σ": "\\ensuremath{\\Sigma}", "Φ": "\\ensuremath{\\Phi}",
        "Ψ": "\\ensuremath{\\Psi}", "Ω": "\\ensuremath{\\Omega}", "µ": "\\ensuremath{\\mu}",
        "–": "--", "—": "---", "‘": "`", "’": "'", "“": "``", "”": "''", "…": "\\ldots{}",
        "×": "\\ensuremath{\\times}", "±": "\\ensuremath{\\pm}", "≤": "\\ensuremath{\\leq}",
        "≥": "\\ensuremath{\\geq}", "≈": "\\ensuremath{\\approx}", "≠": "\\ensuremath{\\neq}",
        "→": "\\ensuremath{\\rightarrow}", "←": "\\ensuremath{\\leftarrow}", "∞": "\\ensuremath{\\infty}",
        "°": "\\ensuremath{^\\circ}", "·": "\\ensuremath{\\cdot}", "\u00a0": "~", "\u2009": "\\,",
        "✓": "\\checkmark{}", "✅": "\\checkmark{}", "❌": "\\ensuremath{\\times}",
    }
    _GRAPHICS_RE = re.compile(r'^([^%\n]*?)(\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\})', re.MULTILINE)

    def _fix_unicode_and_missing_graphics(self, latex_file_path: str) -> tuple[bool, List[str]]:
        """Replace unsupported Unicode characters and comment out \\includegraphics of missing files."""
        fixes: List[str] = []
        changed = False
        main_dir = os.path.dirname(latex_file_path)
        for path in self._find_all_latex_files(latex_file_path):
            if not os.path.exists(path):
                continue
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    text = f.read()
            except Exception:
                continue
            original = text
            counts = {}
            for ch, repl in self.UNICODE_REPLACEMENTS.items():
                if ch in text:
                    counts[ch] = text.count(ch)
                    text = text.replace(ch, repl)
            rel = os.path.relpath(path, main_dir)
            if counts:
                fixes.append(f"{rel}: replaced unicode " + ", ".join(f"{c}x{n}" for c, n in counts.items()))

            def _graphic(match):
                target = match.group(3).strip()
                candidates = [target] + [target + ext for ext in (".png", ".pdf", ".jpg", ".jpeg", ".eps")]
                for cand in candidates:
                    p = cand if os.path.isabs(cand) else os.path.join(main_dir, cand)
                    if os.path.exists(p):
                        return match.group(0)
                fixes.append(f"{rel}: commented out missing figure {target}")
                return f"{match.group(1)}% MISSING FIGURE (file not found): {match.group(2)}"

            text = self._GRAPHICS_RE.sub(_graphic, text)
            if text != original:
                with open(path, 'w', encoding='utf-8') as f:
                    f.write(text)
                changed = True
        return changed, fixes

    def _auto_fix_common_errors(self, latex_file_path: str, errors: List[str]) -> bool:
        """Auto-fix common LaTeX compilation errors."""
        
        if not errors:
            return False
            
        try:
            with open(latex_file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            original_content = content
            
            # Fix common error patterns
            for error in errors:
                error_lower = error.lower()
                
                # Missing $ in math mode
                if 'missing $' in error_lower:
                    # This is complex to fix automatically, skip for now
                    continue
                
                # Undefined control sequence
                if 'undefined control sequence' in error_lower:
                    # Add common packages that might be missing
                    if '\\documentclass' in content and '\\usepackage{amsmath}' not in content:
                        content = content.replace(
                            '\\documentclass',
                            '\\documentclass'
                        ).replace(
                            '\\begin{document}',
                            '\\usepackage{amsmath}\\n\\usepackage{amssymb}\\n\\begin{document}'
                        )
                
                # File not found errors
                if 'file not found' in error_lower or 'cannot find' in error_lower:
                    # Remove problematic includes
                    if '\\input{' in content:
                        # For now, just log this - more complex fix needed
                        pass
            
            # Write back if changes made
            if content != original_content:
                with open(latex_file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                return True
            
            return False
            
        except Exception:
            return False
    
    def _safe_path(self, path: str) -> str:
        """Convert path to absolute workspace path with clear error messages for agents."""
        if not self.working_dir:
            return path
            
        abs_working_dir = os.path.abspath(self.working_dir)
        
        # Check if input path is absolute or relative
        if os.path.isabs(path):
            # Absolute path handling
            abs_path = os.path.abspath(path)
            
            # Check if within workspace
            if abs_path.startswith(abs_working_dir):
                return abs_path
            else:
                # Provide actionable error for agent
                raise PermissionError(
                    f"Access denied: The absolute path '{path}' is outside the workspace. "
                    f"Please use a relative path or an absolute path within '{abs_working_dir}'. "
                    f"Example: Use 'paper_workspace/final_paper.tex' instead of the full path."
                )
        else:
            # Relative path - join with workspace
            abs_path = os.path.abspath(os.path.join(abs_working_dir, path))
            
            # For compiler, we need to check if file exists for reading
            # Don't check for write operations (PDF output)
            if path.endswith('.tex') and not os.path.exists(abs_path):
                # Provide helpful error for agent
                parent_dir = os.path.dirname(abs_path)
                if os.path.exists(parent_dir):
                    raise FileNotFoundError(
                        f"LaTeX file not found: '{path}' does not exist in the workspace. "
                        f"The parent directory exists. Please check the filename."
                    )
                else:
                    raise FileNotFoundError(
                        f"LaTeX file not found: '{path}' does not exist in the workspace. "
                        f"The directory '{os.path.dirname(path)}' was not found."
                    )
            
            return abs_path