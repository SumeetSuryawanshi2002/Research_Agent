from smolagents.tools import Tool
import json
import os
import re
from typing import Any
import importlib.util


# LaTeX commands that begin with \t or \n. In Python code that is not a raw string, "\textbf" is a tab followed
# by "extbf" and "\noindent" a line break followed by "oindent".
#
# A real line break or tab stands before words too. A command is in these lists only when what is left of it
# without its first letter is no word a line begins with: a row of a table that begins with "mid" is not
# "\nmid", and a line that begins with "able to" is not "\table to". Both were, and the row lost its line break.
_T_COMMANDS = frozenset((
    "text textbf textit texttt textsc textrm textsf textsuperscript textsubscript textwidth textheight textcolor "
    "textbackslash textasciitilde textgreater textless textemdash textendash "
    "tableofcontents times tau theta title top toprule tiny tilde today thanks thispagestyle tfrac triangle "
    "twocolumn tag tanh textnormal textup textsl textmd to"
).split())
_N_COMMANDS = frozenset((
    "newline noindent newcommand newpage nolinebreak nopagebreak nonumber normalsize nocite newenvironment "
    "newtheorem nabla newblock neq not notin normalfont nolimits"
).split())
# Short commands of formulas whose remainder can begin a line of text ("eq 3", "op-1", "o"): restored only
# inside a formula.
_ONLY_IN_A_FORMULA = frozenset(("neq", "not", "notin", "to", "top"))
# Commands that always take an argument: restored only before "{".
_ONLY_BEFORE_A_BRACE = frozenset(("text", "tag"))
# And not when what follows reads as text all the same: "eq. (3)", "o'clock".
_NOT_AFTER_SHORT_COMMAND = {"neq": re.compile(r"\.|~|:|\s*\("), "to": re.compile(r"[A-Za-z'’-]"),
                            "not": re.compile(r"[A-Za-z'’-]")}
_FORMULA_SIGN = re.compile(r"(?<!\\)\$\$?")
_DISPLAY_NAMES = r"(?:equation|align|alignat|flalign|gather|multline|eqnarray|displaymath|math)\*?"
_DISPLAY_BEGINS = re.compile(r"\\begin\{%s\}|(?<!\\)\\\[|(?<!\\)\\\(" % _DISPLAY_NAMES)
_DISPLAY_ENDS = re.compile(r"\\end\{%s\}|(?<!\\)\\\]|(?<!\\)\\\)" % _DISPLAY_NAMES)


def _in_a_formula(text: str, position: int) -> bool:
    """True when `position` in `text` is inside a formula: after an odd number of "$" in its paragraph, or
    after the beginning of a displayed formula that has not ended."""
    paragraph = text.rfind("\n\n", 0, position) + 1
    if len(_FORMULA_SIGN.findall(text, paragraph, position)) % 2:
        return True
    begun = max((found.start() for found in _DISPLAY_BEGINS.finditer(text, 0, position)), default=-1)
    ended = max((found.start() for found in _DISPLAY_ENDS.finditer(text, 0, position)), default=-1)
    return begun > ended


def _restore(letter: str, match) -> str:
    """The text of `match` (a tab or line break and the lower-case letters after it), as a LaTeX command when
    the letters with `letter` before them name one and the place is one where that command stands."""
    word = letter + match.group(1)
    commands = _T_COMMANDS if letter == "t" else _N_COMMANDS
    refuse = _NOT_AFTER_SHORT_COMMAND.get(word)
    if word not in commands or (refuse and refuse.match(match.string, match.end())):
        return match.group(0)
    if word in _ONLY_BEFORE_A_BRACE and not match.string.startswith("{", match.end()):
        return match.group(0)
    if word in _ONLY_IN_A_FORMULA and not _in_a_formula(match.string, match.start()):
        return match.group(0)
    return "\\" + word
LATEX_SUFFIXES = (".tex", ".bib", ".sty", ".cls", ".bst")
# Files see_file does not show as text (a PDF is shown as the text code can read from it).
_BINARY_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".zip", ".gz", ".tar", ".npz", ".npy",
                    ".pt", ".pth", ".ckpt", ".bin", ".pkl", ".pickle", ".safetensors", ".h5", ".parquet", ".so",
                    ".pyc", ".docx", ".xlsx", ".pptx")


def restore_latex_backslashes(text: str) -> str:
    """Put back the backslashes Python took out of LaTeX commands in a string that was not a raw string.

    In agent code, "see Figure~\ref{fig:x}" is a carriage return followed by "ef{fig:x}": Python reads \r, \b,
    \f, \a, \v, \t and \n as control characters. Written to a .tex file, the command is gone and LaTeX prints
    "ef{fig:x}" without an error. A control character directly before a letter does not occur in LaTeX source,
    so it is turned back into the backslash and the letter. A tab or a line break does occur before a letter:
    it is turned back only when the word it would form is a LaTeX command that cannot be the text of a line
    ("\textbf", "\noindent"), and a short command of formulas ("\neq", "\to") only inside a formula.
    """
    if not text:
        return text
    for character, letter in (("\r", "r"), ("\x08", "b"), ("\x0c", "f"), ("\x07", "a"), ("\x0b", "v")):
        text = re.sub(re.escape(character) + r"(?=[A-Za-z])", lambda _m, letter=letter: "\\" + letter, text)
    text = re.sub(r"\t([a-z]+)", lambda m: _restore("t", m), text)
    text = re.sub(r"\n([a-z]+)", lambda m: _restore("n", m), text)
    return text


class ListDir(Tool):
    name = "list_dir"
    description = (
        "List files in the chosen directory. Use this to explore the directory structure. "
        "Note: only files under the allowed working directory are accessible."
    )
    inputs = {"directory": {"type": "string", "description": "The directory to check."}}
    output_type = "string"

    def __init__(self, working_dir):
        super().__init__()
        # Always store working_dir as absolute path to prevent any path resolution issues
        self.working_dir = os.path.abspath(working_dir)

    def forward(self, directory: str) -> str:
        try:
            chosen_dir = self._safe_path(directory)
        except PermissionError as e:
            return str(e)
        except FileNotFoundError as e:
            return str(e)
        if not os.path.exists(chosen_dir):
            return f"The directory {directory} does not exist. Please start checking from the root directory."
        # Hidden entries are not shown: they are copies kept by code (paper_workspace/.last_compiled holds the
        # last version of the paper that compiled). An agent that sees them searches and edits the copy.
        files = [name for name in os.listdir(chosen_dir) if not name.startswith(".")]
        if files == []:
            return f"The directory {directory} is empty."
        else:
            return '\n'.join(files)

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
                    f"Example: Use 'subdirectory/' instead of the full path."
                )
        else:
            # Relative path - join with workspace
            abs_path = os.path.abspath(os.path.join(abs_working_dir, path))
            
            # For directory listing, directories should exist
            if not os.path.exists(abs_path):
                # Provide helpful error for agent
                parent_dir = os.path.dirname(abs_path)
                if os.path.exists(parent_dir):
                    raise FileNotFoundError(
                        f"Directory not found: '{path}' does not exist in the workspace. "
                        f"The parent directory exists. Please check the directory name."
                    )
                else:
                    raise FileNotFoundError(
                        f"Directory not found: '{path}' does not exist in the workspace. "
                        f"The parent directory '{os.path.dirname(path)}' was not found."
                    )
            
            return abs_path


class SeeFile(Tool):
    name = "see_file"
    description = (
        "Read workspace files quickly. Use for code files, configs, logs, and simple text files in your workspace. "
        "Returns clean file content without line numbers. "
        "For a PDF it returns the text that can be read from its pages (no figures). "
        "Images and other binary files cannot be shown."
    )
    inputs = {"filename": {"type": "string", "description": "Name of the file to check."}}
    output_type = "string"

    def __init__(self, working_dir):
        super().__init__()
        # Always store working_dir as absolute path to prevent any path resolution issues
        self.working_dir = os.path.abspath(working_dir)

    def forward(self, filename: str) -> str:
        try:
            filepath = self._safe_path(filename)
        except PermissionError as e:
            return str(e)
        except FileNotFoundError as e:
            return str(e)
        if not os.path.exists(filepath):
            return f"The file {filename} does not exist."
        if os.path.isdir(filepath):
            return f"{filename} is a directory, not a file. Use list_dir to see what is in it."
        # A file that is not text used to end the step with a UnicodeDecodeError (seen with the real model: the
        # reviewer opened final_paper.pdf). A PDF is shown as the text of its pages; other binary files are named.
        lower = filename.lower()
        size = os.path.getsize(filepath)
        if lower.endswith(".pdf"):
            try:
                from ....paper_workspace import pdf_text
                text = pdf_text(filepath, 40_000)
            except Exception:  # noqa: BLE001
                text = ""
            if text.strip():
                return (f"[{filename} is a PDF. This is the text code can read from its pages; figures are not "
                        f"shown.]\n\n{text}")
            return (f"{filename} is a PDF ({size:,} bytes) and its text could not be read. If it is the paper, read "
                    "the LaTeX sources (.tex files) next to it instead.")
        if lower.endswith(_BINARY_SUFFIXES):
            return (f"{filename} is not a text file ({size:,} bytes): see_file shows text files and the text of "
                    "PDFs. An image cannot be read with this tool.")
        with open(filepath, "rb") as file:
            raw = file.read()
        if b"\x00" in raw[:8192]:
            return f"{filename} is not a text file ({size:,} bytes): see_file shows text files and the text of PDFs."
        return raw.decode("utf-8", errors="replace").replace("\r\n", "\n")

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
                    f"Example: Use 'subdirectory/filename.txt' instead of the full path."
                )
        else:
            # Relative path - join with workspace
            abs_path = os.path.abspath(os.path.join(abs_working_dir, path))
            if abs_path != abs_working_dir and not abs_path.startswith(abs_working_dir + os.sep):
                raise PermissionError(
                    f"Access denied: The relative path '{path}' leaves the workspace (it resolves to '{abs_path}'). "
                    f"Use a path inside the workspace, e.g. 'subdirectory/filename.txt'."
                )
            # Return path (existence checks handled by individual tools as needed)
            return abs_path


class ReplaceText(Tool):
    name = "replace_text"
    description = (
        "Replace one piece of text in a plain text file and leave the rest of the file as it is. `old_text` is "
        "copied from the file as see_file shows it (a few words or one line are enough) and must occur exactly "
        "once; if it is not found or occurs several times, nothing is changed and the reason is returned. "
        "Write LaTeX in raw strings, r\"...\", so that backslashes stay."
    )
    inputs = {
        "filename": {"type": "string", "description": "Name of the file to change."},
        "old_text": {"type": "string", "description": "The text to replace, exactly as it is in the file."},
        "new_text": {"type": "string", "description": "The text that takes its place."},
    }
    output_type = "string"

    def __init__(self, working_dir):
        super().__init__()
        self.working_dir = os.path.abspath(working_dir)

    def forward(self, filename: str, old_text: str, new_text: str) -> str:
        try:
            filepath = SeeFile._safe_path(self, filename)
        except PermissionError as e:
            return str(e)
        if not os.path.isfile(filepath):
            return f"The file {filename} does not exist."
        if os.path.basename(os.path.dirname(filepath)).startswith("."):
            return f"{filename} is a copy kept by code and is not edited. Edit the file in the folder above it."
        try:
            with open(filepath, "r", encoding="utf-8", newline="") as file:
                content = file.read()
        except UnicodeDecodeError:
            return f"{filename} is not a text file; nothing was changed."
        if not (old_text or "").strip():
            return "Error: old_text is empty. Nothing was changed."
        new_text = new_text or ""
        crlf = "\r\n" in content
        text = content.replace("\r\n", "\n")
        old_text, new_text = old_text.replace("\r\n", "\n"), new_text.replace("\r\n", "\n")
        latex = filename.lower().endswith(LATEX_SUFFIXES)
        if latex:
            new_text = restore_latex_backslashes(new_text)
        candidates = [old_text]
        if latex and restore_latex_backslashes(old_text) != old_text:
            candidates.append(restore_latex_backslashes(old_text))
        candidates += [c.strip() for c in list(candidates) if c.strip() != c]
        span, several = None, 0
        for candidate in candidates:
            count = text.count(candidate)
            if count == 1:
                start = text.index(candidate)
                span = (start, start + len(candidate))
                break
            several = max(several, count)
        if span is None and not several:
            # the same words with other line breaks or spacing (a line that was wrapped)
            for candidate in candidates[:2]:
                words = candidate.split()
                if len(words) < 2:
                    continue
                found = list(re.finditer(r"\s+".join(re.escape(word) for word in words), text))
                if len(found) == 1:
                    span = found[0].span()
                    break
                several = max(several, len(found))
        if span is None:
            if several:
                first = candidates[-1].split()[0]
                lines = [str(number) for number, line in enumerate(text.split("\n"), 1) if first in line][:6]
                return (f"Error: old_text occurs {several} times in {filename} (near lines {', '.join(lines)}). "
                        "Nothing was changed. Add the words before or after it, so that it occurs once.")
            return (f"Error: old_text was not found in {filename}. Nothing was changed. Copy it exactly as "
                    "see_file shows it (a few words or one line are enough), and write LaTeX in a raw string, "
                    "r\"...\", so that backslashes stay.")
        line = text.count("\n", 0, span[0]) + 1
        removed = span[1] - span[0]
        text = text[:span[0]] + new_text + text[span[1]:]
        with open(filepath, "w", encoding="utf-8", newline="") as file:
            file.write(text.replace("\n", "\r\n") if crlf else text)
        return (f"Replaced 1 occurrence in {filename} at line {line}: {removed} characters by "
                f"{len(new_text)} characters.")


class ModifyFile(Tool):
    name = "modify_file"
    description = (
        "Modify a plain text file by replacing specific lines with new content. "
        "Only works with plain text files (e.g., .txt, .py, .md). Ensure correct indentation. "
        "Not applicable for binary files such as .pdf, .docx, or spreadsheets."
    )
    inputs = {
        "filename": {"type": "string", "description": "Name of the file to modify."},
        "start_line": {"type": "integer", "description": "Start line number to replace."},
        "end_line": {"type": "integer", "description": "End line number to replace."},
        "new_content": {"type": "string", "description": "New content to insert (with proper indentation)."}
    }
    output_type = "string"

    def __init__(self, working_dir):
        super().__init__()
        # Always store working_dir as absolute path to prevent any path resolution issues
        self.working_dir = os.path.abspath(working_dir)

    def forward(self, filename: str, start_line: int, end_line: int, new_content: str) -> str:
        try:
            filepath = self._safe_path(filename)
        except PermissionError as e:
            return str(e)
        if not os.path.exists(filepath):
            return f"The file {filename} does not exist."
        if filename.lower().endswith(LATEX_SUFFIXES):
            new_content = restore_latex_backslashes(new_content)
        with open(filepath, "r+") as file:
            lines = file.readlines()
            lines[start_line - 1:end_line] = [new_content + "\n"]
            file.seek(0)
            file.truncate()
            file.write("".join(lines))
        return "Content modified."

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
                    f"Example: Use 'subdirectory/filename.txt' instead of the full path."
                )
        else:
            # Relative path - join with workspace
            abs_path = os.path.abspath(os.path.join(abs_working_dir, path))
            if abs_path != abs_working_dir and not abs_path.startswith(abs_working_dir + os.sep):
                raise PermissionError(
                    f"Access denied: The relative path '{path}' leaves the workspace (it resolves to '{abs_path}'). "
                    f"Use a path inside the workspace, e.g. 'subdirectory/filename.txt'."
                )
            # Return path (existence checks handled by individual tools as needed)
            return abs_path

class CreateFileWithContent(Tool):
    name = "create_file_with_content"
    description = (
        "Create a new plain text file (e.g., .txt, .py, .md) and write content into it. "
        "This tool does not support creating binary files such as .pdf, .docx, or images."
    )
    inputs = {
        "filename": {"type": "string", "description": "Name of the file to create."},
        "content": {"type": "string", "description": "Content to write into the file."}
    }
    output_type = "string"

    def __init__(self, working_dir):
        super().__init__()
        # Always store working_dir as absolute path to prevent any path resolution issues
        self.working_dir = os.path.abspath(working_dir)

    # Names agents have used as FILES when they meant directories (sixth run: create_file_with_content("paper_workspace",
    # "") made every later paper_workspace/... call fail with NotADirectoryError / FileExistsError).
    DIRECTORY_NAMES = {"paper_workspace", "experiment_data", "figures", "experiment_runs", "memory_backup"}

    def forward(self, filename: str, content: str) -> str:
        try:
            filepath = self._safe_path(filename)
        except PermissionError as e:
            return str(e)
        base = os.path.basename(filename.rstrip("/\\"))
        if filename.endswith(("/", "\\")) or base in self.DIRECTORY_NAMES:
            return (f"Error: '{filename}' is a directory name, not a file. Directories are created automatically "
                    f"when you write a file inside them, e.g. create_file_with_content('{base}/notes.txt', ...).")
        if os.path.isdir(filepath):
            return f"Error: '{filename}' is an existing directory; write a file inside it instead."
        problem = self._check_content(filename, content)
        if problem:
            return problem
        content = self._unwrap_double_encoded_json(filename, content)
        if filename.lower().endswith(LATEX_SUFFIXES):
            content = restore_latex_backslashes(content)
        # Agents write "paper_workspace/x.md" before anything made the folder; without this every such call
        # fails with FileNotFoundError and the agent retries the same block for hours.
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as file:
            file.write(content)
        return "File created successfully."

    @staticmethod
    def _check_content(filename: str, content: str):
        """Refuse content that cannot be what the file is for; the agent gets told how to fix it."""
        if filename.lower().endswith(".bib"):
            # Sixth run: `entries.extend(citation_search_tool(...))` extended a list with the CHARACTERS of a JSON
            # string, and references.bib became 16,000 one-character lines.
            stripped = content.lstrip()
            if stripped[:1] in ("{", "["):
                try:
                    json.loads(content)
                    return ("Error: this is the tool's raw JSON, not BibTeX. Use data = json.loads(result); "
                            "content = '\\n\\n'.join(data['bibtex_entries']).")
                except json.JSONDecodeError:
                    pass
            if not re.search(r"@\w+\s*\{", content):
                return ("Error: a .bib file must contain BibTeX entries (@article{key, ...}). citation_search_tool "
                        "returns a JSON string: data = json.loads(result); entries = data['bibtex_entries']; "
                        "content = '\\n\\n'.join(entries).")
            lines = [ln for ln in content.splitlines() if ln.strip()]
            if lines and sum(len(ln.strip()) <= 1 for ln in lines) > len(lines) // 2:
                return ("Error: the content is one character per line (a string was iterated as a list). Join the "
                        "BibTeX entries with '\\n\\n' instead.")
        return None

    @staticmethod
    def _unwrap_double_encoded_json(filename: str, content: str) -> str:
        """json.dumps(<JSON string>) writes a quoted, escaped blob; store the inner object instead."""
        if not filename.lower().endswith(".json"):
            return content
        try:
            parsed = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            return content
        for _ in range(2):
            if not isinstance(parsed, str):
                break
            try:
                parsed = json.loads(parsed)
            except (json.JSONDecodeError, TypeError):
                return content
        if isinstance(parsed, (dict, list)) and isinstance(json.loads(content), str):
            return json.dumps(parsed, indent=2, ensure_ascii=False)
        return content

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
                    f"Example: Use 'subdirectory/filename.txt' instead of the full path."
                )
        else:
            # Relative path - join with workspace
            abs_path = os.path.abspath(os.path.join(abs_working_dir, path))
            if abs_path != abs_working_dir and not abs_path.startswith(abs_working_dir + os.sep):
                raise PermissionError(
                    f"Access denied: The relative path '{path}' leaves the workspace (it resolves to '{abs_path}'). "
                    f"Use a path inside the workspace, e.g. 'subdirectory/filename.txt'."
                )
            # Return path (existence checks handled by individual tools as needed)
            return abs_path

class SearchKeyword(Tool):
    name = "search_keyword"
    description = (
        "Search for a keyword in a plain text file or recursively in all plain text files within a folder. "
        "Returns matching lines with file names, line numbers and context lines before and after each match. "
        "Only supports plain text files (e.g., .txt, .py, .md). Not suitable for binary formats like .pdf, .docx, .xlsx."
    )
    inputs = {
        "path": {"type": "string", "description": "Path to the file or folder to search in."},
        "keyword": {"type": "string", "description": "Keyword to search for."},
        "context_lines": {
            "type": "integer",
            "description": "Number of lines to include before and after each match."
        }
    }
    output_type = "string"

    def __init__(self, working_dir):
        super().__init__()
        # Always store working_dir as absolute path to prevent any path resolution issues
        self.working_dir = os.path.abspath(working_dir)

    def forward(self, path: str, keyword: str, context_lines: int) -> str:
        try:
            target_path = self._safe_path(path)
        except PermissionError as e:
            return str(e)
        if not os.path.exists(target_path):
            return f"The path '{path}' does not exist."

        if os.path.isfile(target_path):
            return self._search_in_file(target_path, keyword, context_lines, display_path=path)
        elif os.path.isdir(target_path):
            results = []
            for root, dirs, files in os.walk(target_path):
                dirs[:] = [name for name in dirs if not name.startswith(".")]   # copies kept by code, see ListDir
                for fname in files:
                    if fname.startswith("."):
                        continue
                    fpath = os.path.join(root, fname)
                    rel_path = os.path.relpath(fpath, self.working_dir)
                    try:
                        result = self._search_in_file(fpath, keyword, context_lines, display_path=rel_path)
                        if "No matches found" not in result:
                            results.append(result)
                    except Exception as e:
                        results.append(f"[{rel_path}]: Error reading file ({e})")
            return "\n\n".join(results) if results else f"No matches found for '{keyword}' in folder '{path}'."
        else:
            return f"The path '{path}' is neither a file nor a directory."

    def _search_in_file(self, filepath: str, keyword: str, context_lines: int, display_path: str) -> str:
        try:
            with open(filepath, "r", encoding="utf-8") as file:
                lines = file.readlines()
        except UnicodeDecodeError:
            return f"[{display_path}]: Cannot read binary or non-text file."

        num_lines = len(lines)
        match_indices = [i for i, line in enumerate(lines) if keyword in line]

        if not match_indices:
            return f"[{display_path}]: No matches found for '{keyword}'."

        output_lines = set()
        for idx in match_indices:
            start = max(0, idx - context_lines)
            end = min(num_lines, idx + context_lines + 1)
            output_lines.update(range(start, end))

        sorted_output = sorted(output_lines)
        formatted_output = [f"{i+1}: {lines[i].rstrip()}" for i in sorted_output]

        return f"--- Matches in [{display_path}] ---\n" + "\n".join(formatted_output)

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
                    f"Example: Use 'subdirectory/filename.txt' instead of the full path."
                )
        else:
            # Relative path - join with workspace
            abs_path = os.path.abspath(os.path.join(abs_working_dir, path))
            if abs_path != abs_working_dir and not abs_path.startswith(abs_working_dir + os.sep):
                raise PermissionError(
                    f"Access denied: The relative path '{path}' leaves the workspace (it resolves to '{abs_path}'). "
                    f"Use a path inside the workspace, e.g. 'subdirectory/filename.txt'."
                )
            # Return path (existence checks handled by individual tools as needed)
            return abs_path

class DeleteFileOrFolder(Tool):
    name = "delete_file_or_folder"
    description = (
        "Delete a specified file or folder. This action is irreversible."
        "If no filename is provided, the tool will delete everything in the working directory."
        "Only files under the allowed working directory are accessible."
    )
    inputs = {"filename": {"type": "string", "description": "Name of the file or folder to delete."}}
    output_type = "string"

    def __init__(self, working_dir):
        super().__init__()
        # Always store working_dir as absolute path to prevent any path resolution issues
        self.working_dir = os.path.abspath(working_dir)
    
    def forward(self, filename: str) -> str:
        if filename == "":
            abs_working_dir = os.path.abspath(self.working_dir)
            # Only delete inside the working directory
            for root, dirs, files in os.walk(abs_working_dir, topdown=False):
                for name in files:
                    os.remove(os.path.join(root, name))
                for name in dirs:
                    os.rmdir(os.path.join(root, name))
            return "All files and folders in the working directory have been deleted."
        else:
            try:
                filepath = self._safe_path(filename)
            except PermissionError as e:
                return str(e)
            if os.path.exists(filepath):
                if os.path.isfile(filepath):
                    os.remove(filepath)
                    return f"The file {filename} has been deleted."
                elif os.path.isdir(filepath):
                    os.rmdir(filepath)
                    return f"The folder {filename} has been deleted."
                else:
                    return f"The path {filename} is neither a file nor a folder."
            else:
                return f"The file or folder {filename} does not exist."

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
                    f"Example: Use 'subdirectory/filename.txt' instead of the full path."
                )
        else:
            # Relative path - join with workspace
            abs_path = os.path.abspath(os.path.join(abs_working_dir, path))
            if abs_path != abs_working_dir and not abs_path.startswith(abs_working_dir + os.sep):
                raise PermissionError(
                    f"Access denied: The relative path '{path}' leaves the workspace (it resolves to '{abs_path}'). "
                    f"Use a path inside the workspace, e.g. 'subdirectory/filename.txt'."
                )
            # Return path (existence checks handled by individual tools as needed)
            return abs_path

# class LoadObjectFromPythonFile(Tool):
#     name = "load_object_from_python_file"
#     description = "Load a class or method from a Python file so it can be used by the agent."
#     inputs = {
#         "filename": {"type": "string", "description": "The Python file to load from."},
#         "object_name": {"type": "string", "description": "The name of the class or method to load."}
#     }
#     output_type = "object"  # We return an actual callable Python object

#     def __init__(self, working_dir: str):
#         super().__init__()
#         self.working_dir = working_dir

#     def forward(self, filename: str, object_name: str) -> Any:
#         try:
#             file_path = self._safe_path(filename)
#         except PermissionError as e:
#             raise FileNotFoundError(str(e))
#         if not os.path.exists(file_path):
#             raise FileNotFoundError(f"The file {filename} does not exist.")

#         # Create a module spec
#         module_name = os.path.splitext(os.path.basename(file_path))[0]
#         spec = importlib.util.spec_from_file_location(module_name, file_path)

#         if spec is None or spec.loader is None:
#             raise ImportError(f"Could not load spec for file {filename}")

#         module = importlib.util.module_from_spec(spec)
#         spec.loader.exec_module(module)

#         if not hasattr(module, object_name):
#             raise AttributeError(f"The object {object_name} was not found in {filename}")

#         return getattr(module, object_name)

#     def _safe_path(self, path: str) -> str:
#         # Prevent absolute paths and directory traversal
#         abs_working_dir = os.path.abspath(self.working_dir)
#         abs_path = os.path.abspath(os.path.join(self.working_dir, path))
#         if not abs_path.startswith(abs_working_dir):
#             raise PermissionError("Access outside the working directory is not allowed.")
#         return abs_path