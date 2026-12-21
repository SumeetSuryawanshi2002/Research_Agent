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
    """Where final_paper.tex / final_paper.pdf are, relative to the workspace ({} keys absent when not found)."""
    workspace = os.path.abspath(workspace)
    found = {}
    for folder in (PAPER_WORKSPACE, ""):
        for kind in ("tex", "pdf"):
            relative = os.path.join(folder, f"final_paper.{kind}") if folder else f"final_paper.{kind}"
            if kind not in found and os.path.isfile(os.path.join(workspace, relative)):
                found[kind] = relative.replace(os.sep, "/")
    return found
