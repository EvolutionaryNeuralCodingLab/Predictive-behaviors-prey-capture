"""Publication dimensions, typography, and figure export."""

from dataclasses import dataclass
from io import BytesIO
import json
import logging
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import matplotlib as mpl
import matplotlib.font_manager as fonts
import matplotlib.pyplot as plt
from IPython.display import display
from PIL import Image
import numpy as np
import pandas as pd

from panel_stats import stars


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUT = ROOT / "output"
CM = 1 / 2.54
PANEL_GAP_CM = .1
PREVIEW_DPI = 165
ANIMAL_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#e377c2"]
SPEEDS = [2, 4, 6, 8]


def configure_style():
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    local_helvetica = Path("/System/Library/Fonts/Helvetica.ttc")
    if local_helvetica.is_file():
        fonts.fontManager.addfont(str(local_helvetica))
    fonts.findfont(fonts.FontProperties(family="Helvetica"), fallback_to_default=False)
    mpl.rcParams.update({
        "font.family": "Helvetica",
        "font.size": 8,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.labelpad": 2.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "axes.unicode_minus": False,
    })


def table(stem):
    return pd.read_csv(DATA / f"{stem}.csv.gz")


def arrays(stem):
    with np.load(DATA / f"{stem}.npz", allow_pickle=False) as contents:
        return dict(contents)


def animal_color(animal):
    return ANIMAL_COLORS[int(animal[6:]) - 1]


def bracket(ax, left, right, y, p):
    low, high = ax.get_ylim()
    rise = (high - low) * 0.025
    ax.plot([left, left, right, right], [y - rise, y, y, y - rise],
            color="black", lw=.65, clip_on=False)
    ax.text((left + right) / 2, y + rise * .25, stars(p),
            ha="center", va="bottom", fontsize=8, clip_on=False)


def panel(size=(4, 4), margins=(.26, .24, .07, .13)):
    """Create a fixed-size canvas. Margins are left, bottom, right, top fractions."""
    fig = plt.figure(figsize=np.asarray(size) * CM, facecolor="white")
    left, bottom, right, top = margins
    ax = fig.add_axes([left, bottom, 1 - left - right, 1 - bottom - top])
    return fig, ax


@dataclass(frozen=True)
class RenderedPanel:
    pdf: bytes
    preview: Image.Image


def render_panel(letter, fig):
    fig.text(.025, .98, letter, ha="left", va="top", fontsize=12, fontweight="bold")
    try:
        with BytesIO() as pdf, BytesIO() as png:
            fig.savefig(pdf, format="pdf", facecolor="white")
            fig.savefig(png, format="png", dpi=PREVIEW_DPI, facecolor="white")
            png.seek(0)
            with Image.open(png) as source:
                return RenderedPanel(pdf.getvalue(), source.convert("RGB"))
    finally:
        plt.close(fig)


def run_pdf_export(*args):
    subprocess.run([sys.executable, ROOT / "pdf_export.py", *args], check=True)


def export_figure(number, rows):
    """Assemble a single vector page and display a preview of its panel layout."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"figure_{number}.pdf"
    with TemporaryDirectory(prefix="predictive_panels_") as temporary:
        layout = []
        for i, row in enumerate(rows):
            paths = []
            for j, panel in enumerate(row):
                panel_path = Path(temporary) / f"{i}_{j}.pdf"
                panel_path.write_bytes(panel.pdf)
                paths.append(str(panel_path))
            layout.append(paths)
        run_pdf_export("assemble", path, json.dumps(layout), str(PANEL_GAP_CM * CM * 72))

    gap = round(PANEL_GAP_CM * CM * PREVIEW_DPI)
    width = max(sum(panel.preview.width for panel in row) + gap * (len(row) - 1) for row in rows)
    heights = [max(panel.preview.height for panel in row) for row in rows]
    height = sum(heights) + gap * (len(rows) - 1)
    overview = Image.new("RGB", (width, height), "white")
    y = 0
    for row, row_height in zip(rows, heights):
        x = 0
        for panel in row:
            overview.paste(panel.preview, (x, y))
            x += panel.preview.width + gap
        y += row_height + gap
    display(overview)
