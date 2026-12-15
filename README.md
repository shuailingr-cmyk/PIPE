# PIPE: Perovskite Interaction Performance Evaluation

This repository contains the primary data, code, and computed results for a study of perovskite solar-cell power conversion efficiency (PCE). The workflow predicts PCE from device records, compares factor-group contributions, measures second-order changes in model predictions when two groups are perturbed together, and examines observed condition strata. Model perturbations and observational associations motivate hypotheses for controlled experiments; they are not causal effects.

## Repository contents

| Path | Description |
| --- | --- |
| `data/01_performance_prediction.csv` | Source table with 62,592 device records; 61,452 have a usable single-valued PCE target. |
| `scripts/train.py` | Feature construction, row-level split, four LightGBM candidates, model selection, SHAP contributions, group permutation, pairwise group perturbations, and observed summaries. |
| `scripts/plot_results.py` | Generates four figures from the result tables. |
| `scripts/verify_results.py` | Checks the source-data hash, row counts, and published test-set metrics. |
| `results/` | CSV and JSON outputs for predictions, model comparison, factor contributions, pairwise perturbations, and observed strata. |
| `figures/` | Four PNG figures generated from the published results. |

The source CSV has SHA-256 `c3e6a6ab606f82a794720b8531abecf68577ac871ab2619557d50babd7d34209`. Fields such as `paper_id` and `source_id` retain provenance. The prediction model excludes these identifiers and performance outputs such as Voc, Jsc, and fill factor. The source CSV is preserved byte for byte, including its original text fields; descriptive labels in `results/` are provided in English.

## Inspect and verify

Run from the repository root:

```bash
python scripts/verify_results.py
```

With random seed 42, the 61,452 usable records were split by row into 43,016 training, 9,218 validation, and 9,218 test records. The selected model achieved test R² = 0.811 and MAE = 1.784 PCE percentage points. This random holdout measures performance within the compiled data. Related measurements from the same paper may appear in both training and test sets, so it does not establish performance on unseen papers or laboratories.

## Reproduce the analysis

The original environment used Python 3.14.3 and the package versions in `requirements.txt`. Full training requires NVIDIA GPU 0, a working `nvidia-smi` command, and a LightGBM build with GPU support.

```bash
python -m pip install -r requirements.txt
python scripts/train.py
python scripts/plot_results.py
```

Training uses observed records only and generates no interpolated records. `train.py` writes updated results, full intermediate tables, and four candidate model files to `results/`. The large intermediate tables and models are excluded from this repository; `.gitignore` prevents them from being added after a local run. `plot_results.py` writes English-language figures to `figures/` using Matplotlib's DejaVu Sans font.

## Data provenance and reuse

The source table retains source identifiers and notes to support record-level tracing. Check the source datasets' citation and redistribution terms before public release or reuse. The code in this repository is released under the MIT License (see `LICENSE`). The source data are not covered by that license; the data rights holder should confirm redistribution permission and add appropriate attribution before uploading the repository publicly.
