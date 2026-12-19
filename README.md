# Predictive Behaviors

Open **Predictive_Behaviors.ipynb** with a Python kernel and select **Run All**. It displays a preview for each figure and writes eleven single-page PDFs directly to `output/`, named `figure_1.pdf` to `figure_6.pdf` and `figure_S1.pdf` to `figure_S5.pdf`. Each PDF uses the panel arrangement shown in the notebook preview and preserves each panel’s print size. Figure 6 runs in MATLAB. All other figures run in Python.

Edit panel layouts, labels, and drawing commands in the relevant notebook section. Figure 6’s MATLAB source is in its notebook cells. Statistical tests and data summaries live in `panel_stats.py`. If the gradient-based optimizers fail to converge, the mixed-effects fit retries the same model with Powell’s method. The other Python modules handle shared styling, MATLAB execution, and PDF export.

## Setup

Place the paper’s figure input exports in a `data/` directory beside the notebook, using the filenames referenced in the notebook and `figure3_analysis.py`. This repository contains the figure code. The data exports, including the annotated frame crops for Figure S4A, are required separately.

Create a Python 3.8 kernel with the numerical versions used to reproduce the mixed-effects fits. Run these commands from the repository root.

```sh
python3.8 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name predictive-behaviors --display-name "Python (Predictive Behaviors)"
```

Open `Predictive_Behaviors.ipynb` in JupyterLab or another Jupyter client and select **Python (Predictive Behaviors)**. JupyterLab can run in a separate, newer Python environment.

The package was tested with MATLAB R2025a. The notebook looks for MATLAB on the executable search path and under `/Applications/MATLAB*.app/bin/`. Set `MATLAB_BIN` to the full path for a different installation. Helvetica must be available to both renderers.

## Panel coverage and dimensions

| Figure | Generated panels | Width × height exceptions |
| --- | --- | --- |
| 1 | B–E, G–I, K–P | N and P are each 4 × 4 cm, as in the combined 8 × 4 cm replot. |
| 2 | B–J | D/E 4 × 6 cm, F 6 × 5 cm, I 6 × 4 cm. |
| 3 | B–I | 4 × 4 cm. |
| 4 | B–F | B 8.5 × 4.5 cm, C–F 4.5 × 4 cm. |
| 5 | A–H | A/B 4.8 × 4 cm. |
| 6 | E–L and N–S | Signal, spectrogram and raster panels 4.5 × 3.5 cm. G/P and the rate pairs IJ/RS 5 × 3 cm per panel group. K/L 4 × 4 cm. |
| S1 | A and C–E | C 6 × 4 cm, D 9 × 11.4 cm, E 10 × 11.4 cm. D/E each contain six animal subplots. |
| S2 | A, C and D | A 14 × 7.6 cm, C 5 × 4 cm, D 4.5 × 4 cm. |
| S3 | A–C | 4 × 4 cm. |
| S4 | A–D | A 18 × 6.2 cm, C 5.4 × 4 cm, D 4.5 × 4 cm. |
| S5 | C and D | C 8 × 4 cm, D 9 × 7.5 cm. |

Other panels use 4 × 4 cm. Helvetica is 12 pt for titles, 10 pt for axis labels and 8 pt for ticks and legends. The notebook covers 73 labeled panels. Illustration panels and brain or implantation photographs are outside the figure-generation scope.

## Data provenance

`data/` contains the inputs consumed by the plots and their calculations. CSV and compressed CSV files hold tabular values. NPZ and MAT files hold matrices, traces and the S4A camera crops. Animal, session and day labels are local to each panel cohort. Figure generation reads the inputs from this directory.

| Panels | Source and calculation |
| --- | --- |
| 1B–E | 1B uses the cached trial shown in the attachment, displayed over the same two-second segment with a time scale starting at zero. The classifier counts and seed accuracies come from the 200 ms classifier caches. |
| 1G–I, K–M | The screened aim and lead series come from the revised signed-lead exports. Prediction distances use eligible strike rows. The shaded portion of 1L follows the original display. The ranking in 1M uses samples in the effective −0.8 to −0.5 s interval. |
| 1N–P | The target-shift histogram uses the 741 estimates inside the displayed ±1 s range. The population RMSE uses the detected leap boundaries. 1O uses the held-out example from the trajectory-model explainer. |
| 2B–J | Circular strike, tongue and kinematic-model caches from `paper_figures.ipynb`. 2E errors are in circle radii. The model tests use the audited mixed-effects analysis. In 2I the earliest label includes 11 eligible tongue extensions per animal. |
| 3B–I | `3_strikes.json.gz` contains the workbook’s Strikes rows and the original 3B example trace. `3_trials.json.gz` contains the workbook’s 948 first-strike trials used for E. `figure3_analysis.py` builds block means for C and F–I, selects D from the first and last three `circle_accelerate` calendar days per animal, and tests E with two-sided Welch tests. C dates each block by its earliest strike and F/H use the first 18 observed velocity days for Animal1. Figure 3 assigns the labels Animal1–Animal3 in order of first recorded strike and plots relative observation days. H and I plot predictive angle in degrees. D, G and I use 1,000 bootstrap resamples of each group's sorted values with seed 5. E plots mean ± SEM. |
| 4B–F | 4B combines the original vector feature traces with the classifier score for the same trial. 4C/E plot the scored trials for one animal. 4D/F recompute the animal curves and score-weighted pooled curves from the trial exports. The score contrasts are exploratory. |
| 5A–H | The aligned spatial cache supplies binned occupancy, density grids, quartiles, observed example paths and 269 endpoints. The published dashed path overlay came from a display heuristic. The notebook shows the recorded paths and their order. The cache did not establish prey-visibility timing for the example paths. |
| 6E–S | The traced signals, spectral and raster matrices, and example rate inputs come from the revised November 26 MATLAB renderer. 6G/J/P/S recompute the plotted animal bars from session means. 6K uses the 520-trial appearance/transition export. 6L shows the reference artwork’s 45 recording-by-pixel-condition means. The within-recording regression uses 165 informative trials from 20 of the 25 displayed recordings. |
| S1A, C–E | Model input from the original 200 ms velocity cache, seed-level ablations, and stored class probabilities and true classes. Confusion matrices and ROC coordinates are recomputed from the stored predictions. |
| S2A, C–D | The 750 eligible strikes from six animals. Screen coordinates are aligned to prey direction. The same values supply the per-animal scatter plots, the empirical cumulative distributions and the paired medians. |
| S3A–C | S3A reuses 1I’s per-trial movement-direction means with prey speed. S3B/C use the corresponding head-orientation projection, with the 98 example traces and the six-animal trial means. |
| S4A–D | S4A uses the twelve individually cropped, annotated camera frames from the supplied artwork. The notebook regenerates their layout and time labels. S4B/C use the original example’s kinematics, and S4D recomputes velocity from the cached position snippets. |
| S5C–D | S5C recomputes animal means from the updated session spectra, then weights animals equally. S5D uses 1,582 plotted LFP trials, with cumulative numbers calculated from all logged transitions in the included sessions. The code recomputes session means, day-clustered regression statistics and Benjamini–Hochberg adjustment. |

Model training, pose tracking and signal extraction are upstream steps. The numeric inputs here start where the paper plots consume them.
