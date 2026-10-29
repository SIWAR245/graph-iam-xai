"""Shared helpers for the analysis notebooks.

Every notebook reads saved artifacts only (dataset JSON, training reports and
explanation exports); none of them retrains a model.  Figures are written to
``figures/`` as both PDF (for LaTeX) and PNG.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Iterable

import warnings

import matplotlib as mpl

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt


def find_root(start: Path | None = None) -> Path:
    current = Path(start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "graph.py").is_file() and (candidate / "semantics.py").is_file():
            return candidate
    raise FileNotFoundError("Run the notebook from inside the project folder.")


ROOT = find_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ARTIFACTS = ROOT / "artifacts"
# Which experiment the notebooks read: set IAM_EXPERIMENT=experiment_2 or
# experiment_3 (the notebooks in notebooks/experiment_N/ set it themselves).
import os

CAMPAIGN_NAME = os.environ.get("IAM_EXPERIMENT", "experiment_3")
CAMPAIGN = ARTIFACTS / CAMPAIGN_NAME
EXPERIMENT_LABEL = CAMPAIGN_NAME.replace("_", " ").capitalize()  # e.g. "Experiment 3"
DATA = ROOT / f"data_{CAMPAIGN_NAME}"
# Configuration selected on validation in each campaign.
SELECTED = "gcn_L5" if CAMPAIGN_NAME == "experiment_3" else "gat_L5"
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

FAMILIES = ("wildcard_action", "wildcard_resource", "missing_condition", "cross_assume", "passrole_lambda", "combined")
GROUPS = (*FAMILIES, "none")
SEEDS = (7, 17, 29, 43, 59)

# Validated categorical palette (light mode), assigned in fixed order.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948",
)
CATEGORICAL = (BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED)
INK, INK_2, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "font.size": 10,
            "axes.edgecolor": INK_MUTED,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "lines.linewidth": 2.0,
            "legend.frameon": False,
            "axes.prop_cycle": mpl.cycler(color=list(CATEGORICAL)),
        }
    )


def save(fig: plt.Figure, name: str) -> Path:
    fig.tight_layout()
    pdf = FIGURES / f"{name}.pdf"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    return pdf


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_split_accounts(split: str, limit: int | None = None) -> list[dict[str, Any]]:
    splits = load_json(DATA / "splits.json")
    ids = splits[split][:limit] if limit else splits[split]
    return [load_json(DATA / "accounts" / f"{account_id}.json") for account_id in ids]


def family_group(families: Iterable[str]) -> str:
    families = list(families)
    return "none" if not families else (families[0] if len(families) == 1 else "combined")


def run_dirs(config: str = "main", root: Path = CAMPAIGN) -> list[Path]:
    return sorted((root / config).glob("seed_*"), key=lambda p: int(p.name.removeprefix("seed_")))


setup_style()
