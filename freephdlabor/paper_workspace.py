"""
The paper workspace, prepared in code.

Twelfth V100 run (2026-12-18 15:59): the experiment succeeded and the paper stage produced nothing. The manager
did not know where the results were and passed an invented folder ("experiment_results/"). The resource
preparation agent linked that folder with `os.symlink` (a dangling link), never wrote the inventory or the
bibliography, and reported "Successfully organized experimental resources". The writeup agent then searched an
empty workspace for 34 steps.

Finding the experiment folder, linking it, copying the LaTeX templates and listing the files need no judgement,
so they are done here, the same way on every run. The agent keeps the part that needs a model (the bibliography)
and its answer is checked against the files on disk (`missing_deliverables`).

Layout, relative to the run's workspace:

    experiment_runs/<uuid>/experiments/<timestamp>_<name>/     written by the experiment runner
    paper_workspace/experiment_data  ->  that folder             (symlink, or a copy where links are not allowed)
    paper_workspace/structure_analysis.txt                       inventory, written here
    paper_workspace/references.bib                               bibliography, written by the agents
    paper_workspace/*.sty, *.bst                                 LaTeX templates
"""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
from typing import Iterable, List, Optional

PAPER_WORKSPACE = "paper_workspace"
EXPERIMENT_LINK = "experiment_data"
INVENTORY_FILE = "structure_analysis.txt"
BIBLIOGRAPHY_FILE = "references.bib"
SUMMARY_DIR = os.path.join("logs", "0-run")
SUMMARY_FILES = ("research_summary.json", "baseline_summary.json", "ablation_summary.json", "draft_summary.json")
TEMPLATE_FILES = ("icml2024.sty", "icml2024.bst", "algorithm.sty", "algorithmic.sty", "fancyhdr.sty")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".pdf", ".svg")
INVENTORY_HEADER = "===== COMPLETE EXPERIMENT STRUCTURE ANALYSIS ====="
NOTES_FILE = "notes_for_writeup.md"
NOT_STARTED = "NOT STARTED"
# Folders that hold thousands of files nobody cites: datasets, scratch space, caches.
SKIPPED_DIRS = {"data", "working", "__pycache__", ".git", "wandb", "0-run"}
MAX_TREE_ENTRIES = 250


def _load_json(path: str):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _summary_path(exp_dir: str, name: str = "research_summary.json") -> str:
    return os.path.join(exp_dir, SUMMARY_DIR, name)


def has_results(exp_dir: str) -> bool:
    """True if the runner wrote a summary of a best attempt there."""
    summary = _load_json(_summary_path(exp_dir))
    return isinstance(summary, dict) and isinstance(summary.get("best node"), dict)


def experiment_dirs(root: str) -> List[str]:
    """Experiment folders with results under `root`, newest first. `root` is a workspace or any folder in it."""
    found = set()
    for pattern in (
        os.path.join("experiment_runs", "*", "experiments", "*"),  # root is the workspace
        os.path.join("experiments", "*"),                          # root is experiment_runs/<uuid>
        os.path.join("*", "experiments", "*"),                     # root is experiment_runs
        "*",                                                       # root is .../experiments
    ):
        found.update(d for d in glob.glob(os.path.join(root, pattern)) if os.path.isdir(d))
    with_results = [d for d in found if has_results(d)]
    return sorted(with_results, key=lambda d: os.path.getmtime(_summary_path(d)), reverse=True)


def find_experiment_dir(workspace: str, hints: Iterable[str] = ()) -> Optional[str]:
    """The experiment folder to write up: a hinted folder if it holds results, else the newest one with results.

    Hints come from a model (the manager's `additional_args`), so they are checked, never trusted: a path that
    does not exist or holds no results is ignored.
    """
    workspace = os.path.abspath(workspace)
    for hint in hints:
        if not isinstance(hint, str) or not hint.strip():
            continue
        for candidate in (hint, os.path.join(workspace, hint)):
            candidate = os.path.abspath(candidate)
            if os.path.isdir(candidate):
                if has_results(candidate):
                    return candidate
                inside = experiment_dirs(candidate)
                if inside:
                    return inside[0]
    found = experiment_dirs(workspace)
    return found[0] if found else None


def _same_place(a: str, b: str) -> bool:
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def link_experiment(workspace: str, source: Optional[str] = None, target_name: str = EXPERIMENT_LINK) -> dict:
    """Make `paper_workspace/<target_name>` point at the experiment folder. Safe to call again.

    A dangling link, or a link to another folder, is replaced; a real folder at the target is kept.
    """
    workspace = os.path.abspath(workspace)
    exp_dir = find_experiment_dir(workspace, [source] if source else [])
    note = ""
    if exp_dir is None and source:
        for candidate in (source, os.path.join(workspace, source)):
            if os.path.isdir(candidate):  # an explicit folder without runner summaries is still the caller's choice
                exp_dir = os.path.abspath(candidate)
                note = "This folder holds no research_summary.json; it was linked because it was named explicitly."
                break
    if exp_dir is None:
        return {
            "success": False,
            "error": (
                "No finished experiment found: no folder under experiment_runs/*/experiments/ holds "
                f"{SUMMARY_DIR}/research_summary.json with a best attempt."
                + (f" The given path does not exist: {source}" if source else "")
            ),
        }
    if source and not note and not any(
        os.path.isdir(c) and _same_place(c, exp_dir) for c in (source, os.path.join(workspace, source))
    ):
        note = f"The given path '{source}' is not that folder; the newest experiment with results was used instead."

    paper_dir = os.path.join(workspace, PAPER_WORKSPACE)
    if os.path.isfile(paper_dir):  # a model created a file where the folder belongs
        os.remove(paper_dir)
    os.makedirs(paper_dir, exist_ok=True)
    target = os.path.join(paper_dir, target_name)
    relative_target = f"{PAPER_WORKSPACE}/{target_name}"

    operation = None
    if os.path.islink(target):
        if os.path.exists(target) and _same_place(target, exp_dir):
            operation = "already linked"
        else:
            os.remove(target)  # dangling, or pointing somewhere else
    elif os.path.isdir(target):
        if has_results(target) or _same_place(target, exp_dir):
            operation = "kept existing folder"
        else:
            return {"success": False, "error": f"{relative_target} exists and is not the experiment folder."}
    elif os.path.exists(target):
        os.remove(target)

    if operation is None:
        try:
            os.symlink(exp_dir, target, target_is_directory=True)
            operation = "symlink"
        except (OSError, NotImplementedError):
            shutil.copytree(exp_dir, target, ignore=shutil.ignore_patterns("data", "working", "__pycache__"))
            operation = "copy"
    return {"success": True, "operation": operation, "source": exp_dir, "target": relative_target, "note": note}


def copy_latex_templates(workspace: str) -> List[str]:
    """Copy the conference style files next to the paper; returns the names now present."""
    source_dir = os.environ.get("FREEPHDLABOR_LATEX_TEMPLATES") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "toolkits", "writeup"
    )
    paper_dir = os.path.join(os.path.abspath(workspace), PAPER_WORKSPACE)
    os.makedirs(paper_dir, exist_ok=True)
    present = []
    for name in TEMPLATE_FILES:
        destination = os.path.join(paper_dir, name)
        if not os.path.exists(destination) and os.path.isfile(os.path.join(source_dir, name)):
            shutil.copy2(os.path.join(source_dir, name), destination)
        if os.path.exists(destination):
            present.append(name)
    return present


def _tree(exp_dir: str) -> List[str]:
    lines, count = [f"{EXPERIMENT_LINK}/"], 0
    for root, dirs, files in os.walk(exp_dir):
        dirs.sort()
        relative = os.path.relpath(root, exp_dir)
        depth = 0 if relative == "." else relative.count(os.sep) + 1
        if relative != ".":
            lines.append(f"{'    ' * (depth - 1)}├── {os.path.basename(root)}/")
        skipped = [d for d in dirs if d in SKIPPED_DIRS and not (d == "0-run" and os.path.basename(root) == "logs")]
        for name in skipped:
            dirs.remove(name)
            lines.append(f"{'    ' * depth}├── {name}/   (not listed: datasets, scratch files or caches)")
        for name in sorted(files):
            count += 1
            if count > MAX_TREE_ENTRIES:
                lines.append(f"... more than {MAX_TREE_ENTRIES} files; the rest is not listed")
                return lines
            size = os.path.getsize(os.path.join(root, name))
            lines.append(f"{'    ' * depth}├── {name}   ({size:,} bytes)")
    return lines


def _in_link(path: str, exp_dir: str) -> str:
    """A path inside the experiment folder as the writeup agent addresses it: paper_workspace/experiment_data/..."""
    if not isinstance(path, str):
        return str(path)
    for base in (exp_dir, os.path.dirname(os.path.dirname(exp_dir))):  # absolute, or relative to the runner's folder
        candidate = path if os.path.isabs(path) else os.path.join(base, path)
        if os.path.exists(candidate):
            relative = os.path.relpath(os.path.realpath(candidate), os.path.realpath(exp_dir))
            if not relative.startswith(".."):
                return f"{PAPER_WORKSPACE}/{EXPERIMENT_LINK}/" + relative.replace(os.sep, "/")
    return path


def _node_lines(title: str, node: dict, exp_dir: str, output_chars: int) -> List[str]:
    lines = [f"--- {title} ---"]
    if node.get("metric") is not None:
        lines.append("METRIC (parsed from the run): " + json.dumps(node["metric"], default=str))
    if node.get("analysis"):
        lines.append(f"ANALYSIS: {node['analysis']}")
    if node.get("output_tail"):
        lines += ["SCRIPT OUTPUT (last lines, copied as printed):", node["output_tail"][-output_chars:].rstrip()]
    for path in node.get("exp_results_npy_files") or []:
        lines.append(f"DATA FILE: {_in_link(os.path.join(SUMMARY_DIR, path), exp_dir)}")
    analyses = {a.get("plot_path") or a.get("path"): a.get("analysis") for a in node.get("plot_analyses") or [] if isinstance(a, dict)}
    for path in node.get("plot_paths") or []:
        lines.append(f"PLOT: {_in_link(path, exp_dir)}")
        if analyses.get(path):
            lines.append(f"  WHAT IT SHOWS (vision model): {analyses[path]}")
    if node.get("vlm_feedback_summary"):
        lines.append(f"PLOT REVIEW: {node['vlm_feedback_summary']}")
    return lines


def build_inventory(exp_dir: str) -> str:
    """Text of structure_analysis.txt: what the experiment produced and where each file is."""
    here = f"{PAPER_WORKSPACE}/{EXPERIMENT_LINK}"
    lines = [
        INVENTORY_HEADER,
        "",
        "Written by code from the files on disk (freephdlabor/paper_workspace.py); nothing here was typed by a model",
        "except the passages marked as a model's analysis. Every path can be opened as written.",
        f"Experiment folder: {exp_dir}",
        f"Linked at: {here}/",
        "",
        "KEY FILES:",
    ]
    key_files = [
        ("idea.md", "the research idea the experiment was run for"),
        ("idea.json", "the same idea as JSON"),
        (f"{SUMMARY_DIR}/research_summary.json", "results of the best attempt, its seed runs and plot analyses"),
        (f"{SUMMARY_DIR}/baseline_summary.json", "baseline stage summary"),
        (f"{SUMMARY_DIR}/ablation_summary.json", "ablation stage summary (a list; empty if that stage was not run)"),
        (f"{SUMMARY_DIR}/draft_summary.json", "first stage summary"),
        ("logs/best_code.py", "the script that produced the results"),
        ("auto_plot_aggregator.py", "the script that drew the files in figures/"),
    ]
    for name, meaning in key_files:
        state = "present" if os.path.exists(os.path.join(exp_dir, name)) else "MISSING"
        lines.append(f"  {here}/{name.replace(os.sep, '/')}   [{state}]   {meaning}")
    figures_dir = os.path.join(exp_dir, "figures")
    figures = sorted(f for f in os.listdir(figures_dir) if f.lower().endswith(IMAGE_SUFFIXES)) \
        if os.path.isdir(figures_dir) else []
    lines += ["", f"FIGURES FOR THE PAPER ({len(figures)}):"] + [f"  {here}/figures/{name}" for name in figures]

    summary = _load_json(_summary_path(exp_dir)) or {}
    lines += ["", "RESULTS:"]
    if summary.get("note"):
        lines.append(f"NOTE: {summary['note']}")
    lines.append(
        f"Stage: {summary.get('stage', 'unknown')}; attempts: {summary.get('attempts', '?')}; "
        f"working attempts: {summary.get('working_attempts', '?')}"
    )
    for key in ("Experiment_description", "Significance", "Description"):
        if summary.get(key):
            lines.append(f"{key.replace('_', ' ')} (written by a model from the logs): {summary[key]}")
    best = summary.get("best node")
    if isinstance(best, dict):
        lines += [""] + _node_lines("Best attempt", best, exp_dir, 4000)
    for index, seed in enumerate(summary.get("best node with different seeds") or []):
        if isinstance(seed, dict):
            lines += [""] + _node_lines(f"Repeat of the best attempt with another seed ({index + 1})", seed, exp_dir, 1500)
    if not isinstance(best, dict):
        lines.append("No best attempt is recorded: this experiment has no results to write up.")

    lines += ["", "FULL DIRECTORY TREE:"] + _tree(exp_dir)
    lines += [
        "",
        "BIBLIOGRAPHY:",
        f"  {PAPER_WORKSPACE}/{BIBLIOGRAPHY_FILE}   BibTeX entries found by citation_search_tool; cite only keys in it.",
    ]
    return "\n".join(lines) + "\n"


def bibliography_entries(workspace: str) -> int:
    """Number of BibTeX entries in paper_workspace/references.bib; -1 if the file does not exist."""
    path = os.path.join(os.path.abspath(workspace), PAPER_WORKSPACE, BIBLIOGRAPHY_FILE)
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return sum(1 for line in fh if line.lstrip().startswith("@"))
    except OSError:
        return -1


def bibliography_titles(workspace: str) -> List[tuple]:
    """(key, title) of every entry in references.bib, so a reader can judge whether the papers fit the topic."""
    path = os.path.join(os.path.abspath(workspace), PAPER_WORKSPACE, BIBLIOGRAPHY_FILE)
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return []
    return re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,[^@]*?title\s*=\s*\{(.*?)\}\s*,?\s*\n", text)


# ---- a bibliography LaTeX can print ---------------------------------------------------------------------------------
#
# The entries of references.bib are written by code from what arXiv and Semantic Scholar return. A title is plain
# text there ("Learning with 1% of the labels", "Vision & Language"); in LaTeX "%" starts a comment and "&" is an
# error. BibTeX copies the title into final_paper.bbl as it is, pdflatex stops on it in its second pass, and the
# error names a line of a file no agent wrote. The values are escaped when an entry is written and again, for
# entries that are already there, before every compilation of the paper.

_BIB_TEXT_FIELDS = frozenset((
    "title booktitle journal author editor publisher series note organization institution school address "
    "edition type annote").split())
_BIB_FIELD_LINE = re.compile(
    r"^(?P<head>\s*(?P<name>[A-Za-z][\w-]*)\s*=\s*)(?P<open>[{\"])(?P<value>.*)(?P<close>[}\"])(?P<tail>\s*,?\s*)$")
_BIB_ENTRY_START = re.compile(r"\s*@\w+\s*\{\s*([^,\s]+)\s*,")


# What stays as it is. Maths: $...$, $$...$$, \(...\), and \ensuremath{...} (which code itself writes for a Greek
# letter or a degree sign; "^" inside it is maths, and escaping it there is an error). And the argument of \url,
# \path and \href, which LaTeX reads character by character.
_MATH_SPAN = re.compile(
    r"(?<!\\)\$\$.+?(?<!\\)\$\$|(?<!\\)\$[^$]+?(?<!\\)\$|\\\(.+?\\\)|\\ensuremath\{(?:[^{}]|\{[^{}]*\})*\}"
    r"|\\(?:url|path|nolinkurl|href)\{[^{}]*\}")


def _escape_text(text: str) -> str:
    out, after_backslash = [], False
    for character in text:
        if after_backslash:                 # "\&" is escaped already, "\alpha" is a command
            out.append(character)
            after_backslash = False
        elif character == "\\":
            after_backslash = True
            out.append(character)
        elif character in "&%#_$":          # a "$" here has no partner: it is a price, not maths
            out.append("\\" + character)
        elif character == "^":
            out.append("\\^{}")
        else:
            out.append(character)
    return "".join(out)


def _escape_for_latex(value: str) -> str:
    """`value` with the characters LaTeX reads as commands escaped: & % # _ ^, and a "$" without a partner.
    What already has a backslash before it, and maths, stays as it is."""
    out, position = [], 0
    for span in _MATH_SPAN.finditer(value):
        out.append(_escape_text(value[position:span.start()]))
        out.append(span.group(0))
        position = span.end()
    out.append(_escape_text(value[position:]))
    return "".join(out)


def _braces_balance(value: str) -> bool:
    depth = 0
    for match in re.finditer(r"(?<!\\)[{}]", value):
        depth += 1 if match.group(0) == "{" else -1
        if depth < 0:
            return False
    return depth == 0


def bib_value(value) -> str:
    """A title, a name or a venue as it can stand in a BibTeX field: on one line, special characters escaped,
    and without a brace that has no partner (one such brace ends the entry early, and BibTeX then skips it
    and what follows)."""
    text = _escape_for_latex(" ".join(str(value or "").split()))
    return text if _braces_balance(text) else re.sub(r"(?<!\\)[{}]", "", text)


def sanitize_bibliography(text: str) -> tuple:
    """Escape the special characters in the text fields of a .bib file. Returns (text, fixes).

    Only a field that stands on one line is read ("title = {...},", as code writes them and as models mostly
    do). The url, doi and eprint fields are left alone, and so is a value that is not one piece:
    `{A} # " and " # {B}` joins strings with "#", which must stay. Nothing else in the file is touched.
    """
    fixes, lines, key = [], [], ""
    for line in (text or "").split("\n"):
        entry = _BIB_ENTRY_START.match(line)
        if entry:
            key = entry.group(1)
        field = _BIB_FIELD_LINE.match(line)
        if field and field.group("name").lower() in _BIB_TEXT_FIELDS \
                and (field.group("open"), field.group("close")) in (("{", "}"), ('"', '"')) \
                and _braces_balance(field.group("value")) \
                and not (field.group("open") == '"' and '"' in field.group("value")):
            safe = _escape_for_latex(field.group("value"))
            if safe != field.group("value"):
                fixes.append(f"{key or 'an entry'}: special characters in the {field.group('name').lower()} "
                             "were escaped (&, %, #, _ are commands in LaTeX)")
                line = field.group("head") + field.group("open") + safe + field.group("close") + field.group("tail")
        lines.append(line)
    return "\n".join(lines), fixes


def prepare_paper_workspace(workspace: str, hints: Iterable[str] = ()) -> dict:
    """Link the newest finished experiment, copy the templates and write the inventory.

    Returns {"ready": False, "error": ...} when the workspace holds no finished experiment.
    """
    workspace = os.path.abspath(workspace)
    exp_dir = find_experiment_dir(workspace, hints)
    if exp_dir is None:
        return {"ready": False, "error": link_experiment(workspace)["error"]}
    link = link_experiment(workspace, exp_dir)
    if not link["success"]:
        return {"ready": False, "error": link["error"]}
    templates = copy_latex_templates(workspace)
    inventory_path = os.path.join(workspace, PAPER_WORKSPACE, INVENTORY_FILE)
    with open(inventory_path, "w", encoding="utf-8") as fh:
        fh.write(build_inventory(exp_dir))
    return {
        "ready": True,
        "experiment_dir": exp_dir,
        "link": link["target"],
        "operation": link["operation"],
        "inventory": f"{PAPER_WORKSPACE}/{INVENTORY_FILE}",
        "templates": templates,
        "bibliography_entries": bibliography_entries(workspace),
        "notes": f"{PAPER_WORKSPACE}/{NOTES_FILE}"
        if os.path.isfile(os.path.join(workspace, PAPER_WORKSPACE, NOTES_FILE)) else None,
    }


def missing_deliverables(workspace: str, bibliography: bool = True) -> List[str]:
    """What the writeup agent needs and does not find. Empty list: the paper workspace is complete."""
    workspace = os.path.abspath(workspace)
    paper_dir = os.path.join(workspace, PAPER_WORKSPACE)
    link = os.path.join(paper_dir, EXPERIMENT_LINK)
    missing = []
    if not os.path.isdir(link):  # False for a dangling link
        missing.append(f"{PAPER_WORKSPACE}/{EXPERIMENT_LINK}/ does not lead to an experiment folder")
    elif not has_results(link):
        missing.append(f"{PAPER_WORKSPACE}/{EXPERIMENT_LINK}/{SUMMARY_DIR}/research_summary.json has no best attempt")
    inventory = os.path.join(paper_dir, INVENTORY_FILE)
    if not os.path.isfile(inventory) or os.path.getsize(inventory) < 200:
        missing.append(f"{PAPER_WORKSPACE}/{INVENTORY_FILE} is missing or empty")
    if bibliography and bibliography_entries(workspace) < 0:
        missing.append(
            f"{PAPER_WORKSPACE}/{BIBLIOGRAPHY_FILE} does not exist (citation_search_tool writes it when called with "
            f"bib_file='{PAPER_WORKSPACE}/{BIBLIOGRAPHY_FILE}')"
        )
    return missing


def status_block(workspace: str) -> str:
    """Facts about the paper workspace, read from disk; attached to an agent's report so claims can be compared."""
    workspace = os.path.abspath(workspace)
    link = os.path.join(workspace, PAPER_WORKSPACE, EXPERIMENT_LINK)
    entries = bibliography_entries(workspace)
    missing = missing_deliverables(workspace)
    lines = ["## PAPER WORKSPACE STATUS (checked on disk automatically, not written by the agent)"]
    if os.path.isdir(link):
        lines.append(
            f"- {PAPER_WORKSPACE}/{EXPERIMENT_LINK}/ -> {os.path.realpath(link)}" if os.path.islink(link)
            else f"- {PAPER_WORKSPACE}/{EXPERIMENT_LINK}/ is a copy of the experiment folder"
        )
    inventory = os.path.join(workspace, PAPER_WORKSPACE, INVENTORY_FILE)
    if os.path.isfile(inventory):
        lines.append(f"- {PAPER_WORKSPACE}/{INVENTORY_FILE}: {os.path.getsize(inventory):,} bytes")
    lines.append(
        f"- {PAPER_WORKSPACE}/{BIBLIOGRAPHY_FILE}: "
        + ("does not exist" if entries < 0 else f"{entries} BibTeX entr{'y' if entries == 1 else 'ies'}")
    )
    for key, title in bibliography_titles(workspace)[:20]:
        lines.append(f"    {key}: {title}")
    lines.append("- Missing: " + ("; ".join(missing) if missing else "nothing"))
    return "\n".join(lines)


def find_paper(workspace: str) -> dict:
    """Where final_paper.tex / final_paper.pdf are, relative to the workspace ({} keys absent when not found).

    The PDF is looked for next to the LaTeX source only. A final_paper.pdf in another folder (a copy an agent
    made in the workspace root) is not the compiled version of that source: counted as "the paper compiled",
    it kept a paper that no longer compiled from being put back.
    """
    workspace = os.path.abspath(workspace)

    def there(folder: str, kind: str) -> Optional[str]:
        relative = os.path.join(folder, f"final_paper.{kind}") if folder else f"final_paper.{kind}"
        return relative.replace(os.sep, "/") if os.path.isfile(os.path.join(workspace, relative)) else None

    for folder in (PAPER_WORKSPACE, ""):
        tex = there(folder, "tex")
        if tex:
            pdf = there(folder, "pdf")
            return {"tex": tex, "pdf": pdf} if pdf else {"tex": tex}
    for folder in (PAPER_WORKSPACE, ""):      # no source anywhere: a PDF alone can still be read
        pdf = there(folder, "pdf")
        if pdf:
            return {"pdf": pdf}
    return {}


# ---- material for the paper's text -----------------------------------------------------------------------------------
#
# Thirteenth run: the writeup agent passed the section generator two to four qualitative sentences per section, and
# the generator wrote a 3,000-character results section from them. It never saw the table of the 8 runs, the script
# or the plots (it looked in paper_workspace/figures, which does not exist), and it was shown no citation keys
# (references.bib was read once, when the program started). The functions below give the generator the real
# material and check its text against it.

SECTION_LABELS = ("introduction", "methods", "results", "discussion", "conclusion")
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w]|\.\d)")
CITE = re.compile(r"\\(cite[a-zA-Z]*\*?)((?:\[[^\]]*\])*)\{([^}]*)\}")
# Numbers that describe the page, not the experiment: widths, lengths, positions.
_LAYOUT = re.compile(r"\d+(?:\.\d+)?\s*(?:\\(?:line|text|column|paper)(?:width|height)|in\b|cm\b|mm\b|pt\b|em\b|ex\b)")


def _read(path: str, limit: int, tail: bool = False) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return ""
    if len(text) <= limit:
        return text
    return ("...\n" + text[-limit:]) if tail else (text[:limit] + "\n... (cut)")


def _idea_title(workspace: str, exp_dir: str, idea_text: str) -> str:
    real = os.path.realpath(exp_dir)
    for path in (
        os.path.join(real, "idea.json"),
        os.path.join(os.path.dirname(os.path.dirname(real)), "idea.json"),  # experiment_runs/<uuid>/idea.json
        os.path.join(workspace, "working_idea.json"),
    ):
        idea = _load_json(path)
        if isinstance(idea, list) and idea:
            idea = idea[0]
        if isinstance(idea, dict):
            title = idea.get("Title") or idea.get("title")
            if isinstance(title, str) and title.strip():
                return title.strip()
    match = re.search(r"(?im)^#+\s*title\s*:?\s*\n+\s*(\S.*)$", idea_text) or \
        re.search(r"(?im)^\**title\**\s*:\s*(\S.*)$", idea_text) or re.search(r"(?m)^#\s+(\S.*)$", idea_text)
    return match.group(1).strip() if match else ""


def paper_facts(workspace: str) -> Optional[dict]:
    """What the experiment produced, read from paper_workspace/experiment_data. None without results."""
    workspace = os.path.abspath(workspace)
    exp_dir = os.path.join(workspace, PAPER_WORKSPACE, EXPERIMENT_LINK)
    if not has_results(exp_dir):
        return None
    summary = _load_json(_summary_path(exp_dir)) or {}
    best = summary.get("best node") or {}
    seeds = [s for s in summary.get("best node with different seeds") or [] if isinstance(s, dict)]
    analyses = {}
    for node in [best] + seeds:
        for item in node.get("plot_analyses") or []:
            if isinstance(item, dict) and item.get("analysis"):
                name = os.path.basename(str(item.get("plot_path") or item.get("path") or ""))
                analyses.setdefault(name, item["analysis"])
    figures_dir = os.path.join(exp_dir, "figures")
    figures = []
    if os.path.isdir(figures_dir):
        for name in sorted(os.listdir(figures_dir)):
            if name.lower().endswith((".png", ".jpg", ".jpeg", ".pdf")):
                # final_paper.tex is compiled inside paper_workspace/, so paths start at experiment_data/
                figures.append({"name": name, "path": f"{EXPERIMENT_LINK}/figures/{name}",
                                "analysis": analyses.get(name, "")})
    idea = _read(os.path.join(exp_dir, "idea.md"), 4000)
    code = _read(os.path.join(exp_dir, "logs", "best_code.py"), 12000) or str(best.get("code") or "")[:12000]
    return {
        "title": _idea_title(workspace, exp_dir, idea),
        "idea": idea,
        "note": summary.get("note") or "",
        "script_output": str(best.get("output_tail") or "")[-6000:],
        "metric": best.get("metric"),
        "analysis": str(best.get("analysis") or ""),
        "seed_outputs": [str(s.get("output_tail") or "")[-2500:] for s in seeds[:3] if s.get("output_tail")],
        "code": code,
        "figures": figures,
    }


def facts_text(facts: dict, section_type: str) -> str:
    """The material a section is written from. Every section gets the results; methods also gets the script."""
    parts = []
    if facts.get("idea"):
        parts.append("RESEARCH IDEA (what was asked):\n" + facts["idea"].strip())
    if facts.get("note") and section_type in ("discussion", "conclusion"):
        # the runner's own vocabulary ("stage 1_initial") does not belong in a methods section; what it means does
        parts.append(
            "LIMITS OF THE RUN (for the limitations; do not use the word 'stage' in the paper): " + facts["note"]
            + " Only this one experiment was run: no hyperparameter tuning and no ablation studies."
        )
    if section_type == "methods" and facts.get("code"):
        parts.append("THE SCRIPT THAT PRODUCED THE RESULTS (the method is what this code does):\n" + facts["code"].strip())
    output = facts.get("script_output") or ""
    parts.append(
        "OUTPUT OF THE EXPERIMENT SCRIPT (copied as printed; the only source of result numbers):\n"
        + (output.strip() or "(the script printed nothing)")
    )
    if facts.get("metric") is not None:
        parts.append("METRIC PARSED FROM THE RUN: " + json.dumps(facts["metric"], default=str)[:1500])
    if facts.get("analysis"):
        parts.append("ANALYSIS OF THE RUN (written by a model, may be wrong; take no numbers from it): " + facts["analysis"])
    if section_type in ("results", "discussion"):
        for index, seed_output in enumerate(facts.get("seed_outputs") or []):
            parts.append(f"THE SAME SCRIPT RUN AGAIN ({index + 1}), output:\n" + seed_output.strip())
    figures = paper_figures(facts)
    if figures:
        lines = ["FIGURES OF THE PAPER (a program puts them into the results section; the only figures and the "
                 "only figure labels that exist; refer to one as Figure~\\ref{<label>} with the label copied "
                 "from this list):"]
        for figure in figures:
            lines.append(f"- label {figure['label']}   file {figure['path']}" + (
                f" (described by a vision model, may be wrong: {figure['analysis']})" if figure["analysis"] else ""))
        left_out = len(facts.get("figures") or []) - len(figures)
        if left_out > 0:
            lines.append(f"({left_out} more plot files exist and are not in the paper; do not refer to them.)")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def bib_keys(workspace: str) -> List[str]:
    return [key for key, _ in bibliography_titles(workspace)] or _bare_bib_keys(workspace)


def _bare_bib_keys(workspace: str) -> List[str]:
    path = os.path.join(os.path.abspath(workspace), PAPER_WORKSPACE, BIBLIOGRAPHY_FILE)
    return re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", _read(path, 2_000_000))


def clean_citations(text: str, known_keys: Iterable[str]) -> tuple:
    """Drop citation keys that are not in references.bib. Returns (text, removed keys).

    A key the model remembered ("he2016deep") is not an entry: it compiles to "?". The sentence stays, the
    citation goes; a \\cite left without keys is removed with the space before it.
    """
    known = set(known_keys)
    by_lower = {}
    for key in known:
        by_lower.setdefault(key.lower(), []).append(key)
    removed = []

    def replace(match):
        if _not_a_key_list(match):
            return match.group(0)
        kept = []
        for key in (k.strip() for k in match.group(3).split(",")):
            if not key:
                continue
            same = by_lower.get(key.lower()) or []
            if key in known:
                kept.append(key)
            elif len(same) == 1:
                kept.append(same[0])       # the entry exists; only upper and lower case differ
            else:
                removed.append(key)
        if not kept:
            return _without_keys(match)
        return f"\\{match.group(1)}{match.group(2)}{{{','.join(dict.fromkeys(kept))}}}"

    return _close_gaps(CITE.sub(replace, text)), removed


_TEXTUAL_CITES = ("citet", "citeauthor", "textcite", "citealt")   # the citation is a word of the sentence
_NOT_CITATIONS = ("citetext", "citestyle")                        # commands whose argument is not a list of keys


def _not_a_key_list(match) -> bool:
    r"""True when what a \cite-like command holds is not a list of keys: a macro's parameter ("\cite{#1}" in a
    \newcommand), another command ("\citetext{see \citealp{x}}"), or a command that takes text."""
    return "#" in match.group(3) or "\\" in match.group(3) or match.group(1).rstrip("*").lower() in _NOT_CITATIONS


def _without_keys(match) -> str:
    r"""What stands in for a citation that has no key left. A citation in parentheses goes, with the space before
    it. One that is a word of the sentence ("\citet{x} show that") becomes words, or the sentence loses its
    subject."""
    if match.group(1).rstrip("*").lower() in _TEXTUAL_CITES:
        return "Earlier work" if _starts_sentence(match.string, match.start()) else "earlier work"
    return "\x00"


def _close_gaps(text: str) -> str:
    r"""Take out the marks (\x00) that removed citations and references left, with the punctuation that held
    only them: "(\x00)" goes with the space before it, "(\x00; \citealp{b})" becomes "(\citealp{b})"."""
    text = re.sub(r"(?:~|[ \t])*\(\s*\x00(?:\s*[;,]\s*\x00)*\s*\)", "", text)
    text = re.sub(r"\(\s*\x00\s*[;,]\s*", "(", text)
    text = re.sub(r"\s*[;,]\s*\x00\s*\)", ")", text)
    text = re.sub(r"[;,]\s*\x00(?=\s*[;,])", "", text)          # "a; \x00; c" -> "a; c"
    return re.sub(r"(?:~|[ \t])*\x00", "", text)


def _numbers(text: str) -> List[str]:
    return NUMBER.findall(_LAYOUT.sub(" ", text))


def unsupported_numbers(text: str, sources: Iterable[str]) -> List[str]:
    """Decimal numbers and percentages in `text` that the experiment's material does not contain.

    A number counts as supported if a source number rounds to it (0.6841 -> 0.68), also as a percentage
    (0.6841 -> 68.4). Numbers the writer computed (differences, averages) are not in the material and are
    reported: a model's arithmetic is not a result. Whole numbers are not checked (years, counts, section
    numbers), unless they are written as a percentage.
    """
    source_values = set()
    for chunk in sources:
        for token in _numbers(chunk or ""):
            try:
                source_values.add(float(token))
            except ValueError:
                pass
    candidates = source_values | {100 * v for v in source_values if abs(v) <= 1.5}

    stripped = re.sub(r"(?m)(?<!\\)%.*$", "", text)                       # LaTeX comments
    stripped = re.sub(r"\\(?:ref|eqref|label|cite[a-zA-Z]*\*?|includegraphics)(?:\[[^\]]*\])*\{[^}]*\}", " ", stripped)
    unsupported = []
    for match in NUMBER.finditer(_LAYOUT.sub(" ", stripped)):
        token = match.group(0)
        is_percent = stripped[match.end():match.end() + 3].lstrip().startswith(("\\%", "%"))
        if "." not in token and not is_percent:
            continue
        value = float(token)
        decimals = len(token.split(".")[1]) if "." in token else 0
        tolerance = 0.5 * 10 ** (-decimals) + 1e-9
        if not any(abs(c - value) <= tolerance for c in candidates) and token not in unsupported:
            unsupported.append(token)
    return unsupported


SAME_OPENING_WORDS = 6    # sentences "begin the same" if their first six words are equal
SAME_OPENING_ALLOWED = 2  # that many may; the third and later are a model looping


def drop_repeated_sentences(text: str) -> tuple:
    """Remove sentences that already occurred in the text. Returns (text, number removed).

    A small model that has said everything keeps going until its token limit: with the real model on the
    laptop, the methods section was eight correct sentences followed by the same three sentences 25 times and
    a sentence cut off in the middle; on the next attempt, sixty sentences that all began "The script does not
    include any analysis of". A sentence is removed if it occurred before, or if two earlier sentences already
    begin with the same six words. Only prose is touched (no line of a table or a LaTeX command line), and
    only sentences of 40 characters or more. After a repetition the cut-off fragment at the end is dropped too.
    """
    seen, openings, removed, lines = set(), {}, 0, []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped or stripped.startswith(("\\", "%")) or "&" in stripped:
            lines.append(line)
            continue
        kept = []
        for sentence in re.split(r"(?<=[.!?])\s+", stripped):
            key = " ".join(sentence.lower().split())
            opening = " ".join(key.split()[:SAME_OPENING_WORDS])
            if len(key) >= 40 and (key in seen or openings.get(opening, 0) >= SAME_OPENING_ALLOWED):
                removed += 1
                continue
            seen.add(key)
            if len(key) >= 40:
                openings[opening] = openings.get(opening, 0) + 1
            kept.append(sentence)
        if kept:
            lines.append(" ".join(kept))
    if removed:
        for index in range(len(lines) - 1, -1, -1):
            stripped = lines[index].strip()
            if not stripped:
                continue
            if not stripped.startswith("\\") and not stripped.endswith((".", "!", "?", "}", ":")):
                cut = max(stripped.rfind(". "), stripped.rfind("? "), stripped.rfind("! "))
                lines[index] = stripped[:cut + 1] if cut > 0 else ""
            break
    return "\n".join(lines).rstrip() + "\n", removed


MAX_PAPER_FIGURES = 6  # plots of the experiment that go into the paper


def figure_label(name: str) -> str:
    """The LaTeX label of a figure file: fig:<file name without extension, lower case, _ for other characters>."""
    stem = os.path.splitext(os.path.basename(name))[0]
    return "fig:" + re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")


def paper_figures(facts: Optional[dict]) -> List[dict]:
    """The experiment's plots that go into the paper, each with the label it gets there.

    Sixteenth run: the writer was shown five plots and told it may refer to any of them, and code inserted four.
    The reference to the fifth printed as "??" and the paper was refused for it twice. The writer is now shown
    exactly the figures that are inserted, with their labels.
    """
    return [dict(figure, label=figure_label(figure["name"]))
            for figure in ((facts or {}).get("figures") or [])[:MAX_PAPER_FIGURES]]


def figure_block(figure: dict) -> str:
    """LaTeX for one figure of the experiment. The caption names the plot and claims nothing about it: the
    description a vision model wrote of the plot is not checked, so it does not go into the paper as fact."""
    stem = os.path.splitext(figure["name"])[0]
    caption = stem.replace("_", " ").strip().capitalize() + " (plot written by the experiment script)."
    return (
        "\\begin{figure}[t]\n\\centering\n"
        f"\\includegraphics[width=\\linewidth]{{{figure['path']}}}\n"
        f"\\caption{{{caption}}}\n\\label{{{figure_label(figure['name'])}}}\n\\end{{figure}}"
    )


# One figure from its beginning to its end; it does not reach over the beginning of another figure.
_FIGURE_ENV = re.compile(r"\\begin\s*\{figure\*?\}(?:(?!\\begin\s*\{figure\*?\}).)*?\\end\s*\{figure\*?\}[ \t]*\n?",
                         re.S)
_FIGURE_BEGIN = re.compile(r"\\begin\s*\{figure\*?\}(?:\[[^\]\n]*\])?")
_FIGURE_END = re.compile(r"\\end\s*\{figure\*?\}[ \t]*\n?")
_FIGURE_NAME = re.compile(r"(?<=\{)figure(?=\*?\})")
_TABULAR = re.compile(r"\\begin\s*\{tabular")
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")
_FIGURE_PARTS = re.compile(r"\\(?:includegraphics|subfigure|subfloat)\b|\\label\{fig")
_GRAPHIC = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}")


def _comments_blanked(text: str) -> str:
    """`text` with every comment replaced by blanks: the same length, so that positions in both agree."""
    return _LATEX_COMMENT.sub(lambda match: " " * len(match.group(0)), text)


def without_comments(text: str) -> str:
    """LaTeX source without its comments ("\\%" is a percent sign, not a comment)."""
    return _LATEX_COMMENT.sub("", text or "")


def _cut(text: str, blanked: str, pattern) -> tuple:
    """Remove from `text` what `pattern` matches in `blanked`, the same text with its comments blanked.
    Returns (text, blanked, number of matches)."""
    spans = [match.span() for match in pattern.finditer(blanked)]
    for start, end in reversed(spans):
        text, blanked = text[:start] + text[end:], blanked[:start] + blanked[end:]
    return text, blanked, len(spans)


def strip_figures(text: str) -> tuple:
    """Remove the figures a model wrote into a section. Returns (text, number removed).

    The paper's figures are placed by code (`figure_block`), with labels that are known beforehand. A figure the
    model writes has a label and a caption of its own choosing, points at a file that may not exist, and shows the
    same plot a second time when code adds it too.

    What stands in a comment is not a figure. Read as one, "% \\begin{figure}" in a comment took the text up
    to the next real "\\end{figure}" with it, and a commented-out figure joined its "%" to the paragraph after
    it, which then was a comment. Figures are looked for in the text with its comments blanked.
    """
    blanked = _comments_blanked(text)
    # A table the model set inside a figure environment is the table of the section, not a plot. It stays, as
    # a table; removed with the environment, the numbers of the section were gone.
    for figure in reversed(list(_FIGURE_ENV.finditer(blanked))):
        if _TABULAR.search(figure.group(0)):
            for name in reversed(list(_FIGURE_NAME.finditer(blanked, figure.start(), figure.end()))):
                text = text[:name.start()] + "table" + text[name.end():]
                blanked = blanked[:name.start()] + "table" + blanked[name.end():]
    text, blanked, removed = _cut(text, blanked, _FIGURE_ENV)
    begins = list(_FIGURE_BEGIN.finditer(blanked))
    for index in reversed(range(len(begins))):
        # A "\begin{figure}" that is left has no end that LaTeX would read: the model's output stopped inside
        # the figure, or the end stands in a comment ("\caption{5% better}\end{figure}"). The figure is what
        # follows up to that end or, without one, up to the end of the paragraph: the text after it is the
        # section's and stays. Not a figure at all is the command in running text ("we do not use a
        # \begin{figure} here") with nothing of a figure after it.
        begin = begins[index]
        until = begins[index + 1].start() if index + 1 < len(begins) else len(text)
        paragraph_end = _PARAGRAPH_BREAK.search(text, begin.end(), until)
        until = paragraph_end.start() if paragraph_end else until
        end_in_a_comment = _FIGURE_END.search(text, begin.end(), until)
        if end_in_a_comment:
            line_end = text.find("\n", end_in_a_comment.start())
            until = line_end + 1 if line_end >= 0 else len(text)
        line_start = blanked.rfind("\n", 0, begin.start()) + 1
        if not blanked[line_start:begin.start()].strip() or _FIGURE_PARTS.search(blanked, begin.end(), until):
            kept = len(text[:begin.start()].rstrip())
            text, blanked, removed = text[:kept] + "\n" + text[until:], blanked[:kept] + "\n" + blanked[until:], removed + 1
    # a "\begin{figure}" in running text: the command goes, the text stays
    text, blanked, _ = _cut(text, blanked, _FIGURE_BEGIN)
    text, blanked, _ = _cut(text, blanked, _FIGURE_END)
    text, blanked, graphics = _cut(text, blanked, _GRAPHIC)
    return text, removed + graphics


# ---- references that cannot print as "??" ----------------------------------------------------------------------------
#
# LaTeX prints "??" for \ref{label} when no \label{label} exists, and compiles without an error. Nothing checked
# this. The functions below find such references in the source and repair them: a label that differs only in
# spelling is corrected, any other reference is replaced by words ("Figure~\ref{fig:x}" -> "the figure").

_REF_COMMANDS = "ref|autoref|cref|Cref|eqref|pageref|nameref|vref"
_REF_ITEM = re.compile(r"\\(?P<command>%s)\*?\{(?P<label>[^}]*)\}" % _REF_COMMANDS)
_ONE_REF = r"(?:\(\\(?:%s)\*?\{[^}]*\}\)|\\(?:%s)\*?\{[^}]*\})" % (_REF_COMMANDS, _REF_COMMANDS)
_REF_JOIN = r"(?:\s*,\s*(?:and|or)?(?:~|\s)*|(?:~|\s)+(?:and|or|to)(?:~|\s)+|\s*--\s*)"
_REF_LEAD = (r"(?i:figures?|figs?\.?|tables?|tabs?\.?|(?:sub){0,2}sections?|(?:sub)?secs?\.?|equations?|"
             r"eqs?\.?|eqns?\.?|appendix|appendices|algorithms?)")
# before a reference these end an abbreviation, not a sentence: "(cf. Table 2)"
_NOT_A_SENTENCE_END = re.compile(r"(?i)\b(?:cf|e\.g|i\.e|vs|viz|resp|approx|et al|incl)\.$")
_REF_GROUP = re.compile(r"(?:(?<![A-Za-z\\{])(?P<lead>%s)(?:~|\\ |\s)*)?(?P<refs>%s(?:%s%s)*)"
                        % (_REF_LEAD, _ONE_REF, _REF_JOIN, _ONE_REF))
_LABEL = re.compile(r"\\label\{([^}]*)\}")
_LATEX_COMMENT = re.compile(r"(?m)(?<!\\)%.*$")
_LABEL_KINDS = {"fig": "fig", "figure": "fig", "figs": "fig", "tab": "tab", "table": "tab", "tbl": "tab",
                "sec": "sec", "section": "sec", "subsec": "sec", "eq": "eq", "eqn": "eq", "equation": "eq",
                "alg": "alg", "algorithm": "alg", "app": "app", "appendix": "app"}
_KIND_WORDS = {"fig": ("the figure", "the figures"), "tab": ("the table", "the tables"),
               "sec": ("the corresponding section", "the corresponding sections"),
               "eq": ("the equation", "the equations"), "alg": ("the algorithm", "the algorithms"),
               "app": ("the appendix", "the appendix")}


def label_names(text: str) -> set:
    """Every label a LaTeX text defines (comments are not read)."""
    return {name.strip() for name in _LABEL.findall(_LATEX_COMMENT.sub("", text or "")) if name.strip()}


def _label_key(label: str) -> tuple:
    """(kind, name) of a label with spelling differences removed: 'Figure:Acc-vs-Eps.png' -> ('fig', 'acc_vs_eps')."""
    label = re.sub(r"\.(png|pdf|jpe?g|svg|eps)$", "", label.strip().lower())
    prefix, colon, name = label.partition(":")
    if not colon:
        prefix, name = "", label
    return _LABEL_KINDS.get(prefix, prefix), re.sub(r"[^a-z0-9]+", "_", name).strip("_")


def _starts_sentence(text: str, position: int) -> bool:
    before = text[:position]
    line_start = before.rfind("\n") + 1
    at_line_start = not before[line_start:].strip(" \t~")
    stripped = before.rstrip(" \t~\n")
    if not stripped or re.search(r"\n[ \t]*\n[ \t~]*$", before):
        return True
    if _NOT_A_SENTENCE_END.search(stripped):
        return False
    return stripped[-1] in (".!?}" if at_line_start else ".!?")


def repair_references(text: str, defined: Iterable[str]) -> tuple:
    """Make every \\ref in `text` point at a label in `defined`, or replace it by words. Returns (text, fixes).

    A label that matches after spelling differences are removed (upper case, '-' for '_', a file extension, a
    missing 'fig:') is corrected. Any other reference has no target and would print as "??": it is replaced by
    words, "the figure", "the table", "the corresponding section". In a list ("Figures 1 and ??") the missing
    one is dropped. A wrong guess at which figure was meant would be an error in the paper; words are not.
    """
    defined = set(defined)
    by_key, by_name = {}, {}
    for label in defined:
        kind, name = _label_key(label)
        by_key.setdefault((kind, name), []).append(label)
        by_name.setdefault(name, []).append(label)
    fixes = []

    def resolve(label: str, lead_kind: Optional[str] = None) -> Optional[str]:
        if label in defined or "#" in label or "\\" in label:   # a macro's parameter is not a label
            return label
        kind, name = _label_key(label)
        same = by_key.get((kind, name)) or []
        if len(same) == 1:
            return same[0]
        named = by_name.get(name) or []
        if len(named) == 1 and name and (not kind or not _label_key(named[0])[0]):
            target_kind = _label_key(named[0])[0]
            if lead_kind and target_kind and target_kind != lead_kind:
                return None      # "Table~\ref{results}" does not mean the section labelled sec:results
            return named[0]
        return None

    def replace(match):
        lead = match.group("lead")
        lead_kind = next((k for k in ("fig", "tab", "sec", "eq", "app", "alg")
                          if lead and re.sub(r"^(?:sub)+", "", lead.lower()).startswith(k)), None)
        kept, dropped, changed, per_item = [], [], False, []
        for item in _REF_ITEM.finditer(match.group("refs")):
            labels = [part.strip() for part in item.group("label").split(",") if part.strip()]
            targets = [resolve(label, lead_kind) for label in labels]
            missing = [label for label, target in zip(labels, targets) if target is None]
            found = [target for target in targets if target is not None]
            for label, target in zip(labels, targets):
                if target is not None and target != label:
                    fixes.append(f"\\ref{{{label}}} corrected to the existing label {target}")
                    changed = True
            for label in missing:
                fixes.append(f"\\ref{{{label}}}: no such label (it would print as '??'); replaced by words")
            dropped.extend((item, label) for label in missing)
            if not labels:
                fixes.append("\\ref{}: a reference without a label (it would print as '??'); removed")
                dropped.append((item, ""))
            if found:
                kept.append(f"\\{item.group('command')}{{{','.join(found)}}}")
            per_item.append(kept[-1] if found else None)
        if not dropped and not changed:
            return match.group(0)
        if kept and not dropped:               # only spellings were corrected: keep the author's wording
            corrected = iter(per_item)
            return match.group(0)[:match.start("refs") - match.start()] + _REF_ITEM.sub(
                lambda item: next(corrected, None) or item.group(0), match.group("refs"))
        if kept:
            listed = kept[0] if len(kept) == 1 else ", ".join(kept[:-1]) + " and~" + kept[-1]
            if lead and len(kept) == 1:        # "Figures 1 and ??" -> "Figure 1"
                lead = re.sub(r"(?i)^((?:sub)*section|figure|table|equation|algorithm|fig|tab|(?:sub)?sec|eq|eqn)s(\.?)$",
                              r"\1\2", lead)
            return (lead + "~" if lead else "") + listed
        first_item, first_label = dropped[0]
        kind = lead_kind or _label_key(first_label)[0] or ("eq" if first_item.group("command") == "eqref" else "")
        words = _KIND_WORDS.get(kind)
        if not words:
            return "\x00"
        phrase = words[1 if len(dropped) > 1 else 0]
        return phrase.capitalize() if _starts_sentence(match.string, match.start()) else phrase

    return _close_gaps(_REF_GROUP.sub(replace, text)), fixes


_CITE_COMMAND = re.compile(
    r"\\((?:[cC]ite(?:p|t|alp|alt|author|year|yearpar|num)?|parencite|textcite|autocite|footcite|fullcite|nocite)\*?)"
    r"((?:\[[^\]]*\])*)\{([^}]*)\}")


def repair_citations(text: str, known_keys: Iterable[str]) -> tuple:
    """Make every citation key in `text` one of `known_keys`. Returns (text, fixes).

    A key that differs only in upper and lower case is corrected; any other key has no entry and would print as
    "?": it is removed (a \\cite left without keys goes with the space before it). With no known key at all
    nothing is changed: an unreadable bibliography must not empty the paper of its citations.
    """
    known = set(known_keys)
    if not known:
        return text, []
    by_lower = {}
    for key in known:
        by_lower.setdefault(key.lower(), []).append(key)
    fixes = []

    def replace(match):
        if _not_a_key_list(match):
            return match.group(0)
        kept = []
        for key in (k.strip() for k in match.group(3).split(",")):
            if not key:
                continue
            same = by_lower.get(key.lower()) or []
            if key in known or key == "*":
                kept.append(key)
            elif len(same) == 1:
                kept.append(same[0])
                fixes.append(f"\\cite{{{key}}} corrected to the key {same[0]}")
            else:
                fixes.append(f"\\cite{{{key}}}: no such entry in the bibliography (it would print as '?'); removed")
        if not kept:
            return _without_keys(match)
        return f"\\{match.group(1)}{match.group(2)}{{{','.join(dict.fromkeys(kept))}}}"

    return _close_gaps(_CITE_COMMAND.sub(replace, text)), list(dict.fromkeys(fixes))


def drop_citation_keys(text: str, unknown: Iterable[str]) -> tuple:
    """Remove the given citation keys from `text` (a \\cite left without keys goes too). Returns (text, removed)."""
    unknown = set(unknown)
    used = {key.strip() for match in CITE.finditer(text) for key in match.group(3).split(",") if key.strip()}
    return clean_citations(text, used - unknown)


def undefined_in_latex_log(log_text: str) -> dict:
    """{"references": [...], "citations": [...]}: the names pdflatex reported as undefined in its log.

    This is what prints as "??" (reference) or "?" (citation) in the PDF, by name. The log breaks its lines at
    79 characters, in the middle of a name if need be; such lines are joined first.
    """
    joined, buffer = [], ""
    for line in (log_text or "").splitlines():
        buffer += line
        if len(line) != 79:
            joined.append(buffer)
            buffer = ""
    if buffer:
        joined.append(buffer)
    text = "\n".join(joined)

    def unique(names):
        return list(dict.fromkeys(name.strip() for name in names if name.strip()))

    return {
        "references": unique(re.findall(r"Warning: Reference `([^'\n]+)' on page \S+ undefined", text)),
        "citations": unique(re.findall(r"Warning: Citation `([^'\n]+)' (?:on page \S+ )?undefined", text)),
    }


# ---- what can be seen in the compiled PDF -----------------------------------------------------------------------------

_PDF_MARK = re.compile(r"\?\?+|\[\s*\?(?:\s*[,;]\s*\?)*\s*\]|\(\s*\?(?:\s*[,;]\s*\?)*\s*\)")


def _pdf_pages(pdf_path: str) -> Optional[List[str]]:
    """The text of each page; None when the file cannot be read as a PDF (or PyMuPDF is not installed)."""
    try:
        import pymupdf as fitz  # PyMuPDF under its current name
    except ImportError:
        try:
            import fitz
        except ImportError:
            return None
    try:
        with fitz.open(pdf_path) as document:
            return [page.get_text() for page in document]
    except Exception:  # noqa: BLE001 - a file that is not a PDF
        return None


def pdf_question_marks(pdf_path: str) -> Optional[List[dict]]:
    """Where the PDF prints "??", "[?]" or "(?)": [{"page", "mark", "context"}]. None if the PDF cannot be read.

    These marks are what LaTeX prints for a reference or citation without a target. The page and the words
    around the mark are returned, so it can be found in the source with a text search. Reading the text takes
    under a second; the check that did this before asked a vision model about every figure first (sixteenth
    run: five to nine minutes per check, four times).
    """
    pages = _pdf_pages(pdf_path)
    if pages is None:
        return None
    found = []
    for number, page_text in enumerate(pages, 1):
        flat = " ".join(page_text.split())
        for match in _PDF_MARK.finditer(flat):
            found.append({"page": number, "mark": match.group(0),
                          "context": flat[max(0, match.start() - 50):match.end() + 50]})
    return found


def pdf_text(pdf_path: str, limit: int = 20000) -> str:
    """The paper as plain text, page by page; "" if the PDF cannot be read."""
    pages = _pdf_pages(pdf_path)
    if not pages:
        return ""
    text = "\n\n".join(f"[page {number}]\n{page.strip()}" for number, page in enumerate(pages, 1))
    return text if len(text) <= limit else text[:limit] + f"\n... (cut after {limit:,} of {len(text):,} characters)"


# ---- the last version that compiled ------------------------------------------------------------------------------------

LAST_COMPILED_DIR = ".last_compiled"
PAPER_MAIN = "final_paper"      # the paper is <PAPER_MAIN>.tex; every other .tex file in the folder is a part of it


def is_the_paper(tex_path: str) -> bool:
    """True for the paper's main file. Its include tree is the whole document; that of any other file is not."""
    return os.path.splitext(os.path.basename(str(tex_path)))[0] == PAPER_MAIN


def keep_compiled_version(tex_path: str, main: str = "final_paper") -> Optional[str]:
    """Copy the sources, the PDF and the log of a successful compilation to <folder>/.last_compiled/.

    Returns that folder. A later edit can break the paper: the compiler tool then moves the half-made PDF aside
    and no paper is left. With this copy the last version that compiled can be put back
    (`restore_compiled_version`). The log goes with it: after a failed compilation the log on disk describes the
    broken version, and the names it calls undefined are not those of the PDF that is put back.

    Only the paper itself (`main`.tex) is kept: a successful compilation of another file in the folder (a test
    of one section) must not replace the kept paper by a copy that has no final_paper.pdf.
    """
    tex_path = os.path.abspath(tex_path)
    folder, pdf = os.path.dirname(tex_path), os.path.splitext(tex_path)[0] + ".pdf"
    if not os.path.isfile(pdf) or os.path.splitext(os.path.basename(tex_path))[0] != main:
        return None
    target, fresh = os.path.join(folder, LAST_COMPILED_DIR), os.path.join(folder, LAST_COMPILED_DIR + ".new")
    try:
        shutil.rmtree(fresh, ignore_errors=True)
        os.makedirs(fresh)
        with_the_paper = {os.path.normcase(os.path.basename(pdf)),
                          os.path.normcase(os.path.basename(os.path.splitext(tex_path)[0] + ".log"))}
        for name in os.listdir(folder):
            path = os.path.join(folder, name)
            if os.path.isfile(path) and (name.lower().endswith((".tex", ".bib")) or os.path.normcase(name) in with_the_paper):
                shutil.copy2(path, os.path.join(fresh, name))
        shutil.rmtree(target, ignore_errors=True)
        os.replace(fresh, target)
    except OSError:
        return None
    return target


def restore_compiled_version(workspace: str, main: str = "final_paper") -> List[str]:
    """Put back the sources and PDF of the last compilation that succeeded. Returns the file names restored.

    Nothing is restored (empty list) when no such copy exists.
    """
    workspace = os.path.abspath(workspace)
    tex = find_paper(workspace).get("tex")
    folder = os.path.dirname(os.path.join(workspace, tex)) if tex else os.path.join(workspace, PAPER_WORKSPACE)
    kept = os.path.join(folder, LAST_COMPILED_DIR)
    if not os.path.isfile(os.path.join(kept, main + ".pdf")) or not os.path.isfile(os.path.join(kept, main + ".tex")):
        return []
    restored = []
    for name in sorted(os.listdir(kept)):
        try:
            shutil.copy2(os.path.join(kept, name), os.path.join(folder, name))
            restored.append(name)
        except OSError:
            pass
    return restored


# ---- claims about direction ----------------------------------------------------------------------------------------------

_PLAIN_NUMBER = r"\d+(?:\.\d+)?"
_FROM_TO = re.compile(
    r"\bfrom\s+(?P<a>%(n)s)\s*(?P<ap>\\?%%)?\s+to\s+(?P<b>%(n)s)\s*(?P<bp>\\?%%)?"
    r"(?P<more>(?:\s*(?:,\s*(?:and\s+)?|and\s+)%(n)s\s*(?:\\?%%)?)*)" % {"n": _PLAIN_NUMBER})
_DOWN_WORD = re.compile(r"\b(?:decreas|reduc|drop|fall|fell|declin|lower|shrink|shrank|diminish)\w*", re.I)
_UP_WORD = re.compile(r"\b(?:increas\w*|rise|rises|rising|risen|rose|grow\w*|grew|rais\w*|climb\w*)", re.I)
# Words between the direction word and "from" that show the numbers belong to something else: the setting that
# was varied ("decreases as epsilon goes from 0.0 to 0.2", "drops when the rate is raised from ..."), not the
# quantity that moved.
_OTHER_SUBJECT = re.compile(
    r"\b(?:as|when|while|where|whereas|if|because|since|although|though|with|for|over|across|between|and|but|or|"
    r"goes|going|went|varies|varied|vary|varying|ranges|ranging|ranged|sweeps|swept|sweeping|moves|moved|moving|"
    r"changes|changed|changing|is|are|was|were|be|been)\b|[.;:()]", re.I)
_NOT_A_VALUE_AFTER = re.compile(r"\s*(?:\\?%)?\s*(?:of|is|are|was|were|points?|percentage|percent|times|seeds?|runs?|"
                                r"epochs?|steps?)\b", re.I)
MAX_WORDS_TO_FROM = 6


def direction_contradictions(text: str) -> List[str]:
    """Sentences that name a direction and give numbers that go the other way.

    Sixteenth run, abstract: "mean ECE decreasing from 0.0426 to 0.0395 and 0.0697". 0.0697 is an increase. Only
    the plain form "<falls|rises> [a few words] from A to B [and C]" is read, where the numbers are the values
    of what falls or rises. A sentence this does not understand is left alone: a wrong entry here costs a
    rewrite of a section and hands the reviewer a defect that is none, a missed one costs nothing. So
    "ECE decreases as the smoothing value goes from 0.0 to 0.2" is not read (the numbers are the setting).
    Each entry names the claim and the number that contradicts it.
    """
    stripped = _LATEX_COMMENT.sub("", text or "")
    found = []
    for match in _FROM_TO.finditer(stripped):
        start = max(stripped.rfind(". ", 0, match.start()), stripped.rfind(".\n", 0, match.start()),
                    stripped.rfind("\n\n", 0, match.start()), match.start() - 160, -1) + 1
        window = stripped[start:match.start()]
        verbs = [(v.start(), v.end(), "down") for v in _DOWN_WORD.finditer(window)] + \
                [(v.start(), v.end(), "up") for v in _UP_WORD.finditer(window)]
        if not verbs:
            continue
        position, verb_end, direction = max(verbs)
        between = window[verb_end:]
        if len(between.split()) > MAX_WORDS_TO_FROM or _OTHER_SUBJECT.search(between):
            continue
        first = match.group("a")
        if ("." in first) != ("." in match.group("b")) or bool(match.group("ap")) != bool(match.group("bp")):
            continue             # "from 1 to 0.5", "from 0.56 to 55%": not two values of one quantity
        more = [n for n in re.findall(_PLAIN_NUMBER, match.group("more") or "") if ("." in n) == ("." in first)]
        if more and _NOT_A_VALUE_AFTER.match(stripped, match.end()):
            more = more[:-1]     # "... to 0.57 and 0.01 of that is noise": the last number starts something new
        others = [match.group("b")] + more
        wrong = [n for n in others if (float(n) > float(first) if direction == "down" else float(n) < float(first))]
        if wrong:
            claim = " ".join(stripped[start + position:match.end()].split())
            found.append(f'"{claim[:200]}": {", ".join(wrong)} is '
                         f'{"larger" if direction == "down" else "smaller"} than {first}')
    return list(dict.fromkeys(found))


def number_sources(facts: dict) -> List[str]:
    """Every text of the experiment a number in the paper may come from.

    What the scripts printed, the script, the parsed metric and the idea. Not the analyses that models wrote
    about the run and its plots: in the thirteenth run one of them read accuracy 0.58 as "0.58%".
    """
    return [facts.get("script_output"), json.dumps(facts.get("metric"), default=str), facts.get("code"),
            facts.get("idea"), facts.get("note"), *(facts.get("seed_outputs") or [])]


def paper_number_check(workspace: str) -> Optional[dict]:
    """{section file: numbers not found in the experiment's material}; None without results on disk.

    Run on the finished paper, so it also covers text the agent or the reflection tool changed after the
    section was generated.
    """
    facts = paper_facts(workspace)
    if facts is None:
        return None
    sources = number_sources(facts)
    folder = os.path.join(os.path.abspath(workspace), PAPER_WORKSPACE)
    found = {}
    for section in ("abstract",) + SECTION_LABELS:
        text = _read(os.path.join(folder, section + ".tex"), 200_000)
        numbers = unsupported_numbers(text, sources) if text else []
        if numbers:
            found[section + ".tex"] = numbers
    return found


def paper_direction_check(workspace: str) -> dict:
    """{section file: claims whose own numbers contradict them} for the sections on disk."""
    folder = os.path.join(os.path.abspath(workspace), PAPER_WORKSPACE)
    found = {}
    for section in ("abstract",) + SECTION_LABELS:
        claims = direction_contradictions(_read(os.path.join(folder, section + ".tex"), 200_000))
        if claims:
            found[section + ".tex"] = claims
    return found


def paper_defects(workspace: str) -> List[str]:
    """What code can see is wrong with the compiled paper, one line per defect. Empty list: nothing found.

    Read from the files: marks in the PDF's text, the names pdflatex reported as undefined, numbers that are
    not in the experiment's output, and claims that their own numbers contradict. The reviewer and the
    proofreader get these lines in their task; a paper is never refused for them.
    """
    workspace = os.path.abspath(workspace)
    paper = find_paper(workspace)
    lines = []
    if "pdf" in paper:
        marks = pdf_question_marks(os.path.join(workspace, paper["pdf"])) or []
        for mark in marks[:6]:
            lines.append(f"The PDF prints {mark['mark']} on page {mark['page']} (a reference or citation without a "
                         f"target): \"...{mark['context']}...\"")
        if len(marks) > 6:
            lines.append(f"... and {len(marks) - 6} more such marks")
    if "tex" in paper and lines:   # the log names what the marks above are; without marks it may be an older log
        log = os.path.splitext(os.path.join(workspace, paper["tex"]))[0] + ".log"
        undefined = undefined_in_latex_log(_read(log, 2_000_000))
        if undefined["references"]:
            lines.append("pdflatex reported these \\ref labels as undefined: " + ", ".join(undefined["references"][:10]))
        if undefined["citations"]:
            lines.append("pdflatex reported these citation keys as undefined: " + ", ".join(undefined["citations"][:10]))
    try:
        numbers = paper_number_check(workspace) or {}
    except Exception:  # noqa: BLE001 - a summary that cannot be read is not a defect of the paper
        numbers = {}
    for name, values in numbers.items():
        lines.append(f"{name} contains numbers that are not in the experiment's output: {', '.join(values[:8])}")
    for name, claims in paper_direction_check(workspace).items():
        for claim in claims[:3]:
            lines.append(f"{name} states a direction that its own numbers contradict: {claim}")
    return lines
