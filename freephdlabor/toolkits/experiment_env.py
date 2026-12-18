"""
Experiment environment facts: which ML packages are really installed, and what an idea needs.

Shared by three places (pure stdlib so the experiment subprocess can import it too):

* the AI-Scientist-v2 runner's "Installed Packages" prompt (``env_manifest`` shim in the runner), which
  used to be a hard-coded list that promised torchvision was installed when it was not;
* ``RunExperimentTool``'s preflight, which refuses to launch a two-hour tree search when a package the
  idea names is missing;
* ``InstallPackageTool``, which maps package names to import names.

Seventh V100 run (2026-12-16): every draft imported torchvision, the venv did not have it, and the
tree search spent 1.5 h producing ten identical ModuleNotFoundErrors.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from typing import Dict, Iterable, List, Tuple

# distribution name -> top-level import name. Order matters only for the prompt listing.
KNOWN_PACKAGES: Dict[str, str] = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "scikit-learn": "sklearn",
    "statsmodels": "statsmodels",
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "torch": "torch",
    "torchvision": "torchvision",
    "torchaudio": "torchaudio",
    "torch-geometric": "torch_geometric",
    "timm": "timm",
    "albumentations": "albumentations",
    "bayesian-optimization": "bayes_opt",
    "transformers": "transformers",
    "datasets": "datasets",
    "tokenizers": "tokenizers",
    "accelerate": "accelerate",
    "peft": "peft",
    "sentencepiece": "sentencepiece",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "pillow": "PIL",
    "opencv-python-headless": "cv2",
    "tqdm": "tqdm",
    "einops": "einops",
}

# Without these the runner itself cannot train or plot anything.
REQUIRED_PACKAGES: Tuple[str, ...] = ("torch", "numpy", "matplotlib")

# Words in an idea that unambiguously name a package (generic words like "datasets" are left out on purpose).
_MENTION_PATTERNS: Dict[str, re.Pattern] = {
    "torchvision": re.compile(r"\btorchvision\b", re.I),
    "torchaudio": re.compile(r"\btorchaudio\b", re.I),
    "torch-geometric": re.compile(r"\btorch[_\- ]geometric\b|\bpyg\b", re.I),
    "timm": re.compile(r"\btimm\b", re.I),
    "transformers": re.compile(r"\btransformers\b|\bDistilBERT\b|\bBERT\b|\bGPT-?2\b|\bPythia\b|\bT5\b", re.I),
    "datasets": re.compile(r"\bload_dataset\b|\bHugging\s*Face (?:Hub )?datasets?\b|\bHF datasets?\b", re.I),
    "xgboost": re.compile(r"\bxgboost\b", re.I),
    "lightgbm": re.compile(r"\blightgbm\b", re.I),
    "albumentations": re.compile(r"\balbumentations\b", re.I),
    "statsmodels": re.compile(r"\bstatsmodels\b", re.I),
    "scikit-learn": re.compile(r"\bscikit[\- ]learn\b|\bsklearn\b", re.I),
    "seaborn": re.compile(r"\bseaborn\b", re.I),
    "opencv-python-headless": re.compile(r"\bopencv\b|\bcv2\b", re.I),
    "peft": re.compile(r"\bLoRA\b|\bpeft\b", re.I),
}


def normalise_name(name: str) -> str:
    """PEP 503 normalisation: case-insensitive, runs of -_. collapse to '-'."""
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


def import_name_for(package: str) -> str:
    key = normalise_name(package)
    for dist, mod in KNOWN_PACKAGES.items():
        if normalise_name(dist) == key:
            return mod
    return key.replace("-", "_")


def is_installed(package: str) -> bool:
    """True when the package's top-level module can be found by the *current* interpreter (no import)."""
    try:
        return importlib.util.find_spec(import_name_for(package)) is not None
    except (ImportError, ValueError):
        return False


def installed_packages(candidates: Iterable[str] = KNOWN_PACKAGES) -> Tuple[List[str], List[str]]:
    """Split ``candidates`` into (available, missing) for this interpreter."""
    available, missing = [], []
    for name in candidates:
        (available if is_installed(name) else missing).append(name)
    return available, missing


def packages_mentioned(text: str) -> List[str]:
    """Packages an idea text unambiguously depends on."""
    found = [name for name, pat in _MENTION_PATTERNS.items() if pat.search(text or "")]
    return sorted(set(found))


def preflight(idea_text: str, required: Iterable[str] = REQUIRED_PACKAGES) -> Dict[str, object]:
    """Check the interpreter that will run the experiment before launching a tree search.

    Returns ``{"ok": bool, "missing_required": [...], "missing_mentioned": [...], "python": sys.executable}``.
    """
    missing_required = [p for p in required if not is_installed(p)]
    missing_mentioned = [p for p in packages_mentioned(idea_text) if not is_installed(p) and p not in missing_required]
    return {
        "ok": not missing_required and not missing_mentioned,
        "missing_required": missing_required,
        "missing_mentioned": missing_mentioned,
        "python": sys.executable,
    }


HUB_DATASET_IDS = (
    "uoft-cs/cifar10", "uoft-cs/cifar100", "ylecun/mnist", "zalando-datasets/fashion_mnist", "stanfordnlp/imdb",
    "stanfordnlp/sst2", "nyu-mll/glue", "fancyzhx/ag_news",
)


def environment_prompt() -> Dict[str, str]:
    """The truthful replacement for AIDE's "all packages are already installed!" prompt section."""
    available, missing = installed_packages()
    lines = {
        "Installed Packages": (
            "The ONLY third-party packages available in this environment are: "
            + ", ".join(f"`{p}`" for p in available)
            + ". For neural networks use PyTorch."
        ),
        "NOT installed": (
            "These packages are NOT installed and must not be imported: "
            + (", ".join(f"`{p}`" for p in missing) if missing else "(none of the common ML packages are missing)")
            + ". Your script cannot install packages (no pip, no network installs); if you need one of these, "
            "use an installed alternative. Example: when `torchvision` is missing, load CIFAR-10 or MNIST with "
            "`datasets.load_dataset(...)` from the HuggingFace Hub and convert images with `numpy`/`PIL`."
        ),
    }
    if "datasets" in available:
        lines["HuggingFace datasets"] = (
            "`load_dataset` needs the full `namespace/name` id; short names such as `imdb` or `cifar10` fail. Use: "
            + ", ".join(f"`{i}`" for i in HUB_DATASET_IDS)
            + " (GLUE tasks are configs: `load_dataset('nyu-mll/glue', 'sst2')`). Print `ds.column_names` before using "
            "columns; they differ between datasets (CIFAR-10 has `img` and `label`)."
        )
        lines["HuggingFace image datasets"] = (
            "An image column (CIFAR-10 `img`, MNIST `image`) holds PIL images. Do NOT call `set_format('torch')` or "
            "`with_format('torch')` on it and do not index a batch dict as if it were one image: that gives lists, "
            "`KeyError: 'img'` or `pic should be PIL Image`. For a small subset, convert once and train on tensors: "
            "`x = torch.tensor(np.stack([np.array(im) for im in ds['img']])).permute(0, 3, 1, 2).float() / 255` and "
            "`y = torch.tensor(ds['label'])`, then use `TensorDataset(x, y)`; normalise and augment on the tensors. "
            "This is also much faster than transforming each PIL image in `__getitem__`."
        )
    return lines


_MISSING_MODULE_RE = re.compile(r"No module named '([A-Za-z0-9_\.]+)'")


def missing_module_from(exc_type: "str | None", term_out: str) -> "str | None":
    """Top-level module name when an execution died on a missing import, else None."""
    if exc_type not in ("ModuleNotFoundError", "ImportError"):
        return None
    m = _MISSING_MODULE_RE.search(term_out or "")
    if not m:
        return None
    return m.group(1).split(".")[0]


def distribution_for_module(module: str) -> str:
    """Best-effort distribution name for an import name (``sklearn`` -> ``scikit-learn``)."""
    for dist, mod in KNOWN_PACKAGES.items():
        if mod == module:
            return dist
    return module.replace("_", "-")


def failure_report(module: str, attempts: int) -> Dict[str, object]:
    dist = distribution_for_module(module)
    return {
        "status": "environment_failure",
        "missing_module": module,
        "missing_package": dist,
        "attempts": attempts,
        "summary": (
            f"Every generated script failed with ModuleNotFoundError: No module named '{module}'. "
            f"This is an environment problem, not a code bug, so the tree search was stopped after {attempts} attempts."
        ),
        "how_to_fix": (
            f"Call install_package(package=\"{dist}\") if it is allow-listed in the profile, then re-run the experiment once. "
            f"Otherwise ask the operator to install it in the experiment venv (torch-family packages from the pinned CUDA index)."
        ),
    }


def write_failure_file(path: str, module: str, attempts: int) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(failure_report(module, attempts), fh, indent=2)
