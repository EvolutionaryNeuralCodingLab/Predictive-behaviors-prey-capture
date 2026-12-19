"""Render notebook-supplied source through the MATLAB command-line executable."""

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image

from panel_style import ROOT, DATA, RenderedPanel, run_pdf_export


def matlab_executable():
    override = os.environ.get("MATLAB_BIN")
    if override:
        return Path(override).expanduser()
    on_path = shutil.which("matlab")
    if on_path:
        return Path(on_path)
    for app in sorted(Path("/Applications").glob("MATLAB*.app"),reverse=True):
        candidate = app / "bin" / "matlab"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Install MATLAB R2025a or set MATLAB_BIN to your MATLAB executable.")


def matlab_string(path):
    return "'" + str(path).replace("'", "''") + "'"


def render_matlab_panels(source, figure_number, panel_rows, *, tables=()):
    """Run the supplied render_panels function and collect its PDF and PNG pairs."""
    with TemporaryDirectory(prefix="predictive_matlab_") as temporary:
        dest = Path(temporary)
        (dest / "render_panels.m").write_text(source, encoding="utf-8")
        for filename, frame in tables:
            frame.to_csv(dest / filename, index=False)
        code = (f"addpath({matlab_string(dest)}); "
                f"render_panels({matlab_string(DATA)}, {matlab_string(dest)});")
        log_path = dest / "matlab.log"
        # A MATLAB background service may retain inherited output handles after the batch exits.
        with log_path.open("wb") as log:
            run = subprocess.run([str(matlab_executable()), "-batch", code], cwd=ROOT,
                                 stdout=log, stderr=subprocess.STDOUT)
        if run.returncode:
            error = log_path.read_text(encoding="utf-8", errors="replace").strip()
            raise RuntimeError(f"MATLAB exited with status {run.returncode}. {error}")
        run_pdf_export("finalize-matlab", dest)
        rows = []
        for letters in panel_rows:
            row = []
            for letter in letters:
                path = dest / f"{figure_number}{letter}"
                with Image.open(path.with_suffix(".png")) as preview:
                    row.append(RenderedPanel(path.with_suffix(".pdf").read_bytes(),
                                             preview.convert("RGB")))
            rows.append(row)
    return rows
