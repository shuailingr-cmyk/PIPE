import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


project_root = Path(__file__).resolve().parents[1]
root = project_root / "results"
figures = project_root / "figures"
figures.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

summary_path = root / "analysis_summary.json"
summary = json.loads(summary_path.read_text(encoding="utf-8"))
groups = pd.read_csv(root / "group_importance.csv", encoding="utf-8-sig")
pairs = pd.read_csv(root / "interaction_matrix.csv", index_col=0, encoding="utf-8-sig")
pred = pd.read_csv(root / "test_predictions.csv", encoding="utf-8-sig")
numeric = pd.read_csv(root / "numeric_effects.csv", encoding="utf-8-sig")
best = next(item for item in summary["models"] if item["selected_on_validation"])


def save(fig, name):
    fig.savefig(figures / name, dpi=170, bbox_inches="tight")
    plt.close(fig)


fig, ax = plt.subplots(figsize=(6.8, 6.08))
hexbin = ax.hexbin(
    pred.actual_pce_pct,
    pred.predicted_pce_pct,
    gridsize=55,
    mincnt=1,
    cmap="Blues",
    bins="log",
)
limit = max(pred.actual_pce_pct.max(), pred.predicted_pce_pct.max()) + 1
ax.plot([0, limit], [0, limit], color="#D18B35", linewidth=1.4)
ax.set(
    xlim=(0, limit),
    ylim=(0, limit),
    xlabel="Observed test-set PCE (%)",
    ylabel="Predicted PCE (%)",
    title=f"Held-out records: R²={best['test']['r2']:.3f}, MAE={best['test']['mae_pp']:.2f} percentage points",
)
fig.colorbar(hexbin, ax=ax, label="Record count (log scale)")
fig.tight_layout()
save(fig, "02_test_prediction.png")

fig, axes = plt.subplots(1, 2, figsize=(13, 5.71), gridspec_kw={"width_ratios": [1.2, 1]})
y = np.arange(len(groups))
axes[0].barh(y, groups.mean_abs_group_shap_pp, color="#386FA4")
axes[0].set_yticks(y, groups.group_label)
axes[0].invert_yaxis()
axes[0].set_xlabel("Mean absolute group SHAP (PCE percentage points)")
axes[0].set_title(f"Factor-group contribution (n={len(pred):,} observed test records)")
axes[1].barh(
    y,
    groups.permutation_mae_increase_pp,
    xerr=groups.permutation_sd_pp,
    color="#D18B35",
    capsize=3,
)
axes[1].set_yticks(y, [])
axes[1].invert_yaxis()
axes[1].set_xlabel("MAE increase after joint group permutation (pp)")
axes[1].set_title("Four permutation repeats")
for axis in axes:
    axis.grid(axis="x", alpha=0.18)
    axis.set_axisbelow(True)
fig.tight_layout()
save(fig, "01_factor_importance.png")

order = groups.group.tolist()
pairs = pairs.loc[order, order]
values = pairs.to_numpy()
masked = np.ma.array(values, mask=np.eye(len(values), dtype=bool))
short_labels = {
    "composition": "Composition", "additives": "Additives", "solvents": "Solvents",
    "annealing": "Annealing", "etl": "ETL", "htl": "HTL",
    "contacts": "Contacts", "deposition": "Deposition", "geometry": "Geometry",
    "measurement": "Measurement",
}
labels = [short_labels[group] for group in order]
fig, ax = plt.subplots(figsize=(9, 7.97))
image = ax.imshow(masked, cmap="YlOrRd", vmin=0)
ax.set_xticks(range(len(order)), labels, rotation=48, ha="right")
ax.set_yticks(range(len(order)), labels)
for i in range(len(order)):
    for j in range(len(order)):
        if i != j:
            value = values[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if value > 0.6 * values.max() else "#222222")
ax.set_title("Second-order group perturbation (384 observed test records)")
fig.colorbar(image, ax=ax, shrink=0.72, label="Mean absolute difference (PCE percentage points)")
fig.tight_layout()
save(fig, "03_interaction_heatmap.png")

features = list(numeric.feature.drop_duplicates())
feature_titles = {
    "anneal_temperature_C__last_known": "Last known annealing temperature (°C)",
    "anneal_time_min__last_known": "Last known annealing time (min)",
    "a_Cs_fraction": "A-site Cs fraction",
    "x_Br_fraction": "X-site Br fraction",
}
interval_titles = {
    "(-inf, 80.0]": "≤80",
    "(80.0, 100.0]": "80-100",
    "(100.0, 120.0]": "100-120",
    "(120.0, 150.0]": "120-150",
    "(150.0, inf]": ">150",
    "(-inf, 5.0]": "≤5",
    "(5.0, 10.0]": "5-10",
    "(10.0, 20.0]": "10-20",
    "(20.0, 30.0]": "20-30",
    "(30.0, 60.0]": "30-60",
    "(60.0, inf]": ">60",
    "(-inf, 0.0]": "0%",
    "(0.0, 0.05]": "0-5%",
    "(0.05, 0.1]": "5-10%",
    "(0.1, 0.2]": "10-20%",
    "(0.2, 0.5]": "20-50%",
    "(0.5, inf]": ">50%",
    "(0.0, 0.1]": "0-10%",
    "(0.1, 0.2]": "10-20%",
    "(0.2, 0.5]": "20-50%",
    "(0.5, inf]": ">50%",
}
fig, axes = plt.subplots(2, 2, figsize=(13, 7.93))
for axis, feature in zip(axes.ravel(), features):
    part = numeric[(numeric.feature == feature) & (numeric.n >= 30)].reset_index(drop=True)
    axis.bar(np.arange(len(part)), part.observed_mean_pce_pct, color="#598B82")
    tick_labels = [interval_titles.get(label, label) for label in part["bin"]]
    axis.set_xticks(np.arange(len(part)), tick_labels, rotation=25, ha="right")
    axis.set_title(feature_titles.get(feature, feature))
    axis.set_ylabel("Mean observed PCE (%)")
    for i, row in part.iterrows():
        axis.text(i, row.observed_mean_pce_pct + 0.25, f"n={int(row.n):,}", ha="center", fontsize=8)
    axis.set_ylim(0, max(24, float(part.observed_mean_pce_pct.max()) + 4))
    axis.grid(axis="y", alpha=0.16)
    axis.set_axisbelow(True)
fig.suptitle("Observed intervals (other conditions uncontrolled; n ≥ 30)", fontsize=12)
fig.tight_layout()
save(fig, "04_observed_ranges.png")
