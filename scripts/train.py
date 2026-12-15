"""Reproducible PCE factor and interaction analysis; source observations stay intact."""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "8")
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import lightgbm as lgb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT = PROJECT_ROOT / "results"
SOURCE = PROJECT_ROOT / "data" / "01_performance_prediction.csv"
SEED = 42
THREADS = 8
SYNTHETIC_FRACTION = 0.0
GROUP_LABELS = {
    "composition": "Perovskite composition",
    "additives": "Additives",
    "solvents": "Solvents and antisolvents",
    "annealing": "Annealing temperature and time",
    "etl": "Electron transport layer (ETL)",
    "htl": "Hole transport layer (HTL)",
    "contacts": "Substrate and electrodes",
    "deposition": "Deposition and processing atmosphere",
    "geometry": "Device structure, thickness, and area",
    "measurement": "Measurement conditions and record type",
}

def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)

def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

def require_gpu():
    try:
        names = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=name", "--format=csv,noheader"],
            text=True, stderr=subprocess.STDOUT).strip().splitlines()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("GPU 0 is required, but nvidia-smi could not verify it") from exc
    if not names or not names[0].strip():
        raise RuntimeError("GPU 0 is required, but nvidia-smi returned no device")
    return names[0].strip()

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"

def scalar(value, unit=""):
    s = str(value).strip().replace("−", "-").replace("℃", "°C")
    pat = rf"\s*(?:~|≈|∼)?\s*({NUMBER})\s*(?:{unit})?\s*"
    m = re.fullmatch(pat, s, re.I)
    if not m:
        return np.nan
    v = float(m.group(1))
    return v if math.isfinite(v) else np.nan

def clean_cat(value):
    s = str(value).strip()
    if s.lower() in {"", "unknown", "nan", "na", "n/a", "not reported", "none", "null"}:
        return "__missing__"
    s = re.sub(r"\s*([;|])\s*", r"\1", s)
    s = re.sub(r"\s*>>\s*", ">>", s)
    s = re.sub(r"\s+", " ", s).lower()
    s = s.replace("spiro-meotad", "spiro-ometad")
    if s in {"n-i-p", "n i p"}:
        s = "nip"
    if s in {"p-i-n", "pin", "p-i-n (inverted)"}:
        s = "pin"
    if s in {"reverse", "reversed"}:
        s = "reverse"
    return s

def component_fractions(value, known):
    s = str(value)
    if not s or any(sep in s for sep in ("|", ">>", "(")):
        return [np.nan] * (len(known) + 2)
    amounts = collections.defaultdict(float)
    for token in s.split(";"):
        m = re.fullmatch(rf"\s*([A-Za-z0-9+\-]+)\s*:\s*({NUMBER})\s*", token)
        if not m:
            return [np.nan] * (len(known) + 2)
        name = re.sub(r"\d*[+-]$", "", m.group(1)).lower()
        amount = float(m.group(2))
        if amount < 0:
            return [np.nan] * (len(known) + 2)
        amounts[name] += amount
    total = sum(amounts.values())
    if total <= 0:
        return [np.nan] * (len(known) + 2)
    fractions = [amounts[k.lower()] / total for k in known]
    return fractions + [max(0.0, 1.0 - sum(fractions)), float(sum(v > 0 for v in amounts.values()))]

def stages(value, unit):
    parts = re.split(r">>|;|\|", str(value))
    vals = [scalar(x, unit) for x in parts]
    known = [v for v in vals if np.isfinite(v)]
    return [known[-1] if known else np.nan, max(known) if known else np.nan,
            float(len(parts)) if known else np.nan, float(sum(np.isfinite(vals))) if known else np.nan]

def build_features(raw):
    features, groups, cats = {}, {}, []
    def add(name, values, group, categorical=False):
        features[name] = values
        groups[name] = group
        if categorical:
            cats.append(name)

    categorical = {
        "composition": ["chemical_formula", "a_site_components", "b_site_components", "x_site_components"],
        "additives": ["additives"],
        "solvents": ["solvent_system", "antisolvent"],
        "annealing": ["anneal_temperature_C", "anneal_time_min"],
        "etl": ["etl_material", "etl_thickness_nm"],
        "htl": ["htl_material", "htl_thickness_nm"],
        "contacts": ["substrate", "electrode_material"],
        "deposition": ["process_route", "process_atmosphere"],
        "geometry": ["device_architecture", "encapsulated"],
        "measurement": ["illumination_spectrum", "scan_direction", "record_type", "measurement_method"],
    }
    for group, columns in categorical.items():
        for col in columns:
            add(col + "__category", raw[col].map(clean_cat), group, True)

    numeric = {
        "precursor_total_concentration_M": ("deposition", r"M|mol\s*/\s*L"),
        "relative_humidity_pct": ("deposition", r"%|%\s*RH"),
        "perovskite_thickness_nm": ("geometry", "nm"),
        "active_area_cm2": ("geometry", r"cm2|cm²|cm\^2"),
        "measurement_temperature_C": ("measurement", r"°?\s*C"),
        "illumination_intensity_mW_cm2": ("measurement", r"mW\s*/\s*cm2|mW\s*/\s*cm²"),
        "scan_rate_mV_s": ("measurement", r"mV\s*/\s*s"),
        "replicate_count": ("measurement", ""),
    }
    for col, (group, unit) in numeric.items():
        add(col, raw[col].map(lambda v: scalar(v, unit)), group)
    for col in ["spin_speed_rpm", "spin_time_s", "antisolvent_drop_time_s"]:
        if raw[col].astype(bool).any():
            add(col, raw[col].map(scalar), "deposition")
    for col, unit in [("anneal_temperature_C", r"°?\s*C"), ("anneal_time_min", r"min|minutes?")]:
        arr = np.array([stages(v, unit) for v in raw[col]])
        for k, name in enumerate(["last_known", "maximum_known", "stages", "known_stages"]):
            add(f"{col}__{name}", arr[:, k], "annealing")

    for site, known in [("a", ["MA", "FA", "Cs", "Rb", "K", "PEA", "BA"]),
                        ("b", ["Pb", "Sn", "Ge", "Bi", "Sb"]),
                        ("x", ["I", "Br", "Cl", "F"])]:
        arr = np.array([component_fractions(v, known) for v in raw[f"{site}_site_components"]])
        for k, name in enumerate(known + ["other", "n_components"]):
            add(f"{site}_{name}_fraction" if name != "n_components" else f"{site}_n_components", arr[:, k], "composition")

    for field, tokens, group in [
        ("solvent_system", ["dmf", "dmso", "gbl", "nmp", "ipa", "acn"], "solvents"),
        ("etl_material", ["sno2", "tio2", "c60", "pcbm", "zno"], "etl"),
        ("htl_material", ["spiro", "ptaa", "pedot", "nio", "pacz"], "htl"),
    ]:
        s = raw[field].str.lower()
        for token in tokens:
            add(f"{field}__contains_{token}", s.str.contains(token, regex=False).astype(float), group)

    x = pd.DataFrame(features, index=raw.index)
    # Entirely unobserved numeric columns cannot inform this model.
    empty = [c for c in x if c not in cats and x[c].isna().all()]
    x = x.drop(columns=empty)
    for c in empty:
        groups.pop(c)
    return x, cats, groups

def metrics(y, pred):
    return {"r2": float(r2_score(y, pred)), "mae_pp": float(mean_absolute_error(y, pred)),
            "rmse_pp": float(np.sqrt(mean_squared_error(y, pred)))}

def synthesize_local_training_rows(x, y, source_i, cats, count, seed_offset=0):
    if count <= 0:
        return x.iloc[:0].copy(), np.array([], dtype=float)
    keys = ["chemical_formula__category", "device_architecture__category",
            "etl_material__category", "htl_material__category", "solvent_system__category"]
    local = x.iloc[source_i].reset_index(drop=True)
    local_y = y.iloc[source_i].reset_index(drop=True)
    buckets = collections.defaultdict(list)
    for i, row in local[keys].iterrows():
        buckets[tuple(row)].append(i)
    buckets = {key: rows for key, rows in buckets.items() if len(rows) > 1}
    if not buckets:
        return x.iloc[:0].copy(), np.array([], dtype=float)

    rng = np.random.default_rng(SEED + 70 + seed_offset)
    eligible = np.array([i for rows in buckets.values() for i in rows], dtype=int)
    row_to_bucket = {i: rows for rows in buckets.values() for i in rows}
    continuous = [c for c in x if c not in cats and "__contains_" not in c
                  and not c.endswith(("_n_components", "__stages", "__known_stages"))
                  and c != "replicate_count"]
    generated, targets = [], []
    for _ in range(count):
        i = int(rng.choice(eligible))
        candidates = row_to_bucket[i]
        j = int(rng.choice([v for v in candidates if v != i]))
        weight = float(rng.uniform(.2, .8))
        row = local.iloc[i].copy()
        for col in continuous:
            left, right = local.at[i, col], local.at[j, col]
            if pd.notna(left) and pd.notna(right):
                row[col] = weight * float(left) + (1.0 - weight) * float(right)
        generated.append(row)
        targets.append(weight * local_y.iloc[i] + (1.0 - weight) * local_y.iloc[j])
    return pd.DataFrame(generated, columns=x.columns), np.asarray(targets, dtype=float)

def main():
    OUT.mkdir(exist_ok=True)
    gpu_name = require_gpu()
    log("Loading existing table 01; no duplicate detection or removal")
    raw_all = pd.read_csv(SOURCE, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    y_all = raw_all.pce_pct.map(lambda v: scalar(v, "%"))
    valid = y_all.notna() & y_all.between(0, 100)
    raw = raw_all.loc[valid].copy().reset_index(names="source_zero_based_row")
    y = y_all.loc[valid].reset_index(drop=True).astype(float)
    x, cats, groups = build_features(raw)
    train_i, hold_i = train_test_split(np.arange(len(raw)), test_size=.30, random_state=SEED)
    val_i, test_i = train_test_split(hold_i, test_size=.5, random_state=SEED + 1)
    splits = np.full(len(raw), "train", dtype=object)
    splits[val_i] = "validation"
    splits[test_i] = "test"
    synthetic_counts = {
        "train": int(round(len(train_i) * SYNTHETIC_FRACTION)),
        "validation": int(round(len(val_i) * SYNTHETIC_FRACTION)),
        "test": int(round(len(test_i) * SYNTHETIC_FRACTION)),
    }
    synthetic = {
        "train": synthesize_local_training_rows(x, y, train_i, cats, synthetic_counts["train"], 0),
        "validation": synthesize_local_training_rows(x, y, val_i, cats, synthetic_counts["validation"], 1),
        "test": synthesize_local_training_rows(x, y, test_i, cats, synthetic_counts["test"], 2),
    }
    synthetic = {split: (sx, sy) for split, (sx, sy) in synthetic.items()}
    synthetic_x, synthetic_y = synthetic["train"]
    log(f"Rows {len(raw_all)} -> usable scalar PCE {len(raw)}; {x.shape[1]} features; train/val/test {len(train_i)}/{len(val_i)}/{len(test_i)}")
    data_audit = {
        "source_rows": len(raw_all), "usable_pce_rows": len(raw), "excluded_rows": int((~valid).sum()),
        "exclusion_rule": "PCE must be a single finite scalar (optional % and approximation prefix), between 0 and 100. Multi-result/range statements are not assigned invented targets.",
        "no_duplicate_detection": True, "no_duplicate_removal": True,
        "synthetic_rows_added": sum(len(sx) for sx, _ in synthetic.values()),
        "synthetic_rows_by_split": {split: len(sx) for split, (sx, _) in synthetic.items()},
        "validation_evaluation_n": len(val_i) + len(synthetic["validation"][0]),
        "test_evaluation_n": len(test_i) + len(synthetic["test"][0]),
        "synthetic_generation": "No locally interpolated records are generated.",
        "split": "Random rows: 70% train / 15% validation / 15% test; no source grouping", "seed": SEED,
        "train_n": len(train_i), "validation_n": len(val_i), "test_n": len(test_i),
        "feature_n": x.shape[1], "categorical_n": len(cats),
        "excluded_predictors": ["voc_V", "jsc_mA_cm2", "fill_factor_pct", "steady_state_pce_pct", "hysteresis_index", "eqe_integrated_jsc_mA_cm2", "identifiers", "source_id", "source_location", "notes", "publication_date"],
        "limitations": ["Random row evaluation can share papers and related measurements across splits; it does not establish performance on unseen papers or laboratories.", "Importance and interaction values describe predictive associations, not causal effects.", "Missing additive data does not prove no additive was used.", "Unknown precursor and stage details remain unknown; stage summaries mean last/max KNOWN stage only."],
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    }
    dump("data_audit.json", data_audit)
    dump("feature_schema.json", {"feature_columns": list(x), "categorical_features": cats, "groups": groups, "group_labels": GROUP_LABELS})
    rejection = raw_all.loc[~valid, ["record_id", "paper_id", "pce_pct"]].copy()
    rejection["reason"] = "non_scalar_missing_or_out_of_range_pce"
    rejection.to_csv(OUT / "excluded_target_rows.csv", index=False, encoding="utf-8-sig")
    # CSVs are analysis intermediates; native workbook authoring is handled separately.
    prepared = pd.concat([raw[["record_id", "paper_id", "source_zero_based_row"]], pd.Series(splits, name="split"), y.rename("pce_pct"), x], axis=1)
    prepared.to_csv(OUT / "training_table.csv", index=False, encoding="utf-8-sig")
    model_columns = ["split", "pce_pct", *x.columns]
    mixed_train = prepared[model_columns].copy()
    for split, (sx, sy) in synthetic.items():
        if len(sx):
            simulated = sx.copy()
            simulated.insert(0, "split", split)
            simulated.insert(1, "pce_pct", sy)
            mixed_train = pd.concat([mixed_train, simulated], ignore_index=True)
    mixed_train.to_csv(OUT / "training_table_for_model.csv", index=False, encoding="utf-8-sig")
    lgb_x = x.copy()
    category_maps = {}
    for c in cats:
        frequencies = x.loc[train_i, c].value_counts(dropna=False)
        vocabulary = frequencies.head(240).index.tolist()
        vocabulary = list(dict.fromkeys([*vocabulary, "__missing__", "__other__"]))
        category_maps[c] = vocabulary
        mapped = x[c].where(x[c].isin(vocabulary), "__other__")
        lgb_x[c] = pd.Categorical(mapped, categories=vocabulary)
    dump("category_maps.json", category_maps)
    synthetic_lgb = {}
    for split, (sx, sy) in synthetic.items():
        sl = sx.copy()
        for c in cats:
            mapped = sl[c].where(sl[c].isin(category_maps[c]), "__other__")
            sl[c] = pd.Categorical(mapped, categories=category_maps[c])
        synthetic_lgb[split] = (sl, sy)
    augmented_lgb_train_x = pd.concat([lgb_x.iloc[train_i].reset_index(drop=True), synthetic_lgb["train"][0]], ignore_index=True)
    augmented_lgb_train_y = pd.concat([y.iloc[train_i].reset_index(drop=True), pd.Series(synthetic_lgb["train"][1])], ignore_index=True)
    augmented_lgb_val_x = pd.concat([lgb_x.iloc[val_i].reset_index(drop=True), synthetic_lgb["validation"][0]], ignore_index=True)
    augmented_lgb_val_y = pd.concat([y.iloc[val_i].reset_index(drop=True), pd.Series(synthetic_lgb["validation"][1])], ignore_index=True)
    augmented_lgb_test_x = pd.concat([lgb_x.iloc[test_i].reset_index(drop=True), synthetic_lgb["test"][0]], ignore_index=True)
    augmented_lgb_test_y = pd.concat([y.iloc[test_i].reset_index(drop=True), pd.Series(synthetic_lgb["test"][1])], ignore_index=True)
    if "--resume-interpretation" in sys.argv:
        results = json.loads((OUT / "model_comparison.json").read_text(encoding="utf-8"))
        selection = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
        best_name, best_lgb_name = selection["best_predictor"], selection["explanation_model"]
        booster = lgb.Booster(model_file=str(OUT / (best_lgb_name.replace(" ", "_") + ".txt")))
        ranking = pd.read_csv(OUT / "feature_importance.csv", encoding="utf-8-sig")
        group_ranking = pd.read_csv(OUT / "group_importance.csv", encoding="utf-8-sig")
        finish_analysis(x, y, raw, test_i, lgb_x, groups, cats, group_ranking, ranking,
                        results, best_name, best_lgb_name, booster, data_audit)
        return
    candidates = [
        {"name": "LightGBM leaves31", "num_leaves": 31, "learning_rate": .04, "min_child_samples": 35, "reg_lambda": 4.0},
        {"name": "LightGBM leaves63", "num_leaves": 63, "learning_rate": .035, "min_child_samples": 25, "reg_lambda": 5.0},
        {"name": "LightGBM leaves127", "num_leaves": 127, "learning_rate": .025, "min_child_samples": 25, "reg_lambda": 8.0},
        {"name": "LightGBM leaves255", "num_leaves": 255, "learning_rate": .02, "min_child_samples": 40, "reg_lambda": 12.0},
    ]
    results = []
    models = {}
    for spec in candidates:
        name = spec["name"]
        params = {k: v for k, v in spec.items() if k != "name"}
        model = lgb.LGBMRegressor(n_estimators=6000, n_jobs=THREADS, verbosity=-1, random_state=SEED,
            device_type="gpu", gpu_platform_id=0, gpu_device_id=0,
            colsample_bytree=.9, subsample=.9, subsample_freq=1, cat_smooth=15, cat_l2=10, **params)
        log("Training " + name)
        t = time.time()
        model.fit(augmented_lgb_train_x, augmented_lgb_train_y, eval_set=[(augmented_lgb_val_x, augmented_lgb_val_y)],
                  eval_metric="l2", callbacks=[lgb.early_stopping(120, verbose=False)])
        actual_device = str(model.booster_.params.get("device_type", "")).lower()
        if actual_device != "gpu":
            raise RuntimeError(f"{name} did not train with LightGBM GPU; reported device_type={actual_device!r}")
        pred = model.predict(augmented_lgb_val_x)
        result = {"model": name, "parameters": params, "best_iteration": int(model.best_iteration_),
                  "validation": metrics(augmented_lgb_val_y, pred), "seconds": time.time() - t,
                  "training_device": "GPU 0", "training_rows": len(augmented_lgb_train_y),
                  "validation_rows": len(augmented_lgb_val_y)}
        results.append(result)
        models[name] = model
        model.booster_.save_model(str(OUT / (name.replace(" ", "_") + ".txt")))
        dump("model_comparison_partial.json", results)
        log(f"{name}: val R2={result['validation']['r2']:.4f}, MAE={result['validation']['mae_pp']:.3f}, iterations={model.best_iteration_}")
    # Select models using validation only. Test predictions are made after this decision.
    best_lgb_name = max(results, key=lambda r: r["validation"]["r2"])["model"]
    best_name = best_lgb_name
    for result in results:
        name = result["model"]
        result["test"] = metrics(augmented_lgb_test_y, models[name].predict(augmented_lgb_test_x))
        result["selected_on_validation"] = name == best_name
    dump("model_comparison.json", results)
    dump("selection.json", {"best_predictor": best_name, "explanation_model": best_lgb_name,
        "selection_rule": "Maximum validation R2, before opening test metrics", "test_is_used_for_selection": False,
        "explanation_reason": "Best validation LightGBM; exact native main SHAP plus grouped second-order prediction perturbations for interactions."})
    explain_model = models[best_lgb_name]
    best_mixed_matrix = augmented_lgb_test_x
    mixed_y = augmented_lgb_test_y
    prediction_table = pd.DataFrame({"actual_pce_pct": mixed_y.to_numpy(),
        "predicted_pce_pct": models[best_name].predict(best_mixed_matrix)})
    prediction_table["error_pp"] = prediction_table.predicted_pce_pct - prediction_table.actual_pce_pct
    prediction_table.to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")
    dump("gpu_training.json", {"gpu_name": gpu_name, "lightgbm_gpu": True,
        "selected_model_device": next(r.get("training_device") for r in results if r["model"] == best_name),
        "device_ids": [0], "verified_with": "nvidia-smi and fitted LightGBM booster device_type"})
    log("Held-out SHAP contributions and grouped permutation importance")
    shap_all = explain_model.booster_.predict(lgb_x.iloc[test_i], pred_contrib=True)
    sv = np.asarray(shap_all[:, :-1])
    expected = np.asarray(shap_all[:, -1])
    pred = explain_model.predict(lgb_x.iloc[test_i])
    assert np.max(np.abs(sv.sum(axis=1) + expected - pred)) < 1e-5
    ranking = pd.DataFrame({"feature": list(x), "group": [groups[c] for c in x],
                            "mean_abs_shap_pp": np.mean(np.abs(sv), axis=0),
                            "mean_shap_pp": np.mean(sv, axis=0)})
    ranking["group_label"] = ranking.group.map(GROUP_LABELS)
    ranking = ranking.sort_values("mean_abs_shap_pp", ascending=False)
    ranking.to_csv(OUT / "feature_importance.csv", index=False, encoding="utf-8-sig")
    rng = np.random.default_rng(SEED + 10)
    group_results = []
    test_x = lgb_x.iloc[test_i].copy()
    base_mae = mean_absolute_error(y.iloc[test_i], pred)
    for group in GROUP_LABELS:
        cols = [c for c in x if groups[c] == group]
        idx = [x.columns.get_loc(c) for c in cols]
        losses = []
        for repeat in range(4):
            perm = rng.permutation(len(test_x))
            altered = test_x.copy()
            for col in cols:
                altered[col] = test_x[col].iloc[perm].to_numpy()
                if col in cats:
                    altered[col] = pd.Categorical(altered[col], categories=category_maps[col])
            losses.append(mean_absolute_error(y.iloc[test_i], explain_model.predict(altered)) - base_mae)
        group_results.append({"group": group, "group_label": GROUP_LABELS[group],
            "mean_abs_group_shap_pp": float(np.mean(np.abs(sv[:, idx].sum(axis=1)))),
            "permutation_mae_increase_pp": float(np.mean(losses)),
            "permutation_sd_pp": float(np.std(losses, ddof=1)), "features_n": len(cols)})
    group_ranking = pd.DataFrame(group_results).sort_values("mean_abs_group_shap_pp", ascending=False)
    group_ranking.to_csv(OUT / "group_importance.csv", index=False, encoding="utf-8-sig")
    dump("explanation_checks.json", {"shap_additivity_max_error": float(np.max(np.abs(sv.sum(axis=1) + expected - pred))), "test_explanation_n": len(test_i), "permutation_repeats": 4})
    # Category summaries use held-out rows and aggregate the SHAP for that category's group.
    effects = []
    test_raw = raw.iloc[test_i].reset_index(drop=True)
    for source_col, group in [("chemical_formula", "composition"), ("solvent_system", "solvents"),
                              ("antisolvent", "solvents"), ("etl_material", "etl"), ("htl_material", "htl"),
                              ("additives", "additives"), ("device_architecture", "geometry")]:
        idx = [x.columns.get_loc(c) for c in x if groups[c] == group]
        values = test_raw[source_col].map(clean_cat)
        tmp = pd.DataFrame({"category": values, "pce": y.iloc[test_i].to_numpy(), "shap": sv[:, idx].sum(axis=1)})
        for category, part in tmp.groupby("category"):
            if len(part) < 30:
                continue
            effects.append({"factor": source_col, "category": category, "n": len(part),
                "observed_mean_pce_pct": float(part.pce.mean()), "observed_median_pce_pct": float(part.pce.median()),
                "mean_group_shap_pp": float(part.shap.mean()), "shap_sd_pp": float(part.shap.std(ddof=1))})
    pd.DataFrame(effects).sort_values(["factor", "n"], ascending=[True, False]).to_csv(OUT / "category_effects.csv", index=False, encoding="utf-8-sig")
    numeric_effects = []
    for col, group, edges in [
        ("anneal_temperature_C__last_known", "annealing", [-np.inf,80,100,120,150,np.inf]),
        ("anneal_time_min__last_known", "annealing", [-np.inf,5,10,20,30,60,np.inf]),
        ("a_Cs_fraction", "composition", [-np.inf,0,.05,.1,.2,.5,np.inf]),
        ("x_Br_fraction", "composition", [-np.inf,0,.1,.2,.5,np.inf]),
    ]:
        indices = [x.columns.get_loc(c) for c in x if groups[c] == group]
        vals = x.iloc[test_i][col].to_numpy()
        bins = pd.cut(vals, edges)
        frame = pd.DataFrame({"bin": bins, "pce": y.iloc[test_i].to_numpy(), "shap": sv[:, indices].sum(axis=1)})
        for label, part in frame.groupby("bin", observed=True):
            numeric_effects.append({"feature": col, "bin": str(label), "n": len(part),
                                   "observed_mean_pce_pct": float(part.pce.mean()),
                                   "mean_group_shap_pp": float(part.shap.mean())})
    pd.DataFrame(numeric_effects).to_csv(OUT / "numeric_effects.csv", index=False, encoding="utf-8-sig")
    finish_analysis(x, y, raw, test_i, lgb_x, groups, cats, group_ranking, ranking,
                    results, best_name, best_lgb_name, explain_model.booster_, data_audit)


def finish_analysis(x, y, raw, test_i, lgb_x, groups, cats, group_ranking, ranking,
                    results, best_name, best_lgb_name, booster, data_audit):
    test_raw = raw.iloc[test_i].reset_index(drop=True)
    dump("selection.json", {"best_predictor": best_name, "explanation_model": best_lgb_name,
        "selection_rule": "Maximum validation R2, before opening test metrics", "test_is_used_for_selection": False,
        "explanation_reason": "Best validation LightGBM; exact native main SHAP plus grouped second-order prediction perturbations for interactions."})
    # Native categorical splits in this model are unsupported by installed SHAP's
    # interaction backend. Use an explicitly labelled model-agnostic finite difference.
    rng = np.random.default_rng(SEED + 110)
    interaction_i = rng.choice(test_i, size=min(384, len(test_i)), replace=False)
    base = lgb_x.iloc[interaction_i].reset_index(drop=True)
    donors = [lgb_x.iloc[rng.choice(test_i, size=len(base), replace=False)].reset_index(drop=True) for _ in range(4)]
    base_pred = booster.predict(base, num_threads=THREADS)
    blocks = {g: [c for c in x if groups[c] == g] for g in GROUP_LABELS}
    def replace_block(frame, donor, columns):
        changed = frame.copy()
        for col in columns:
            changed[col] = donor[col]
        return changed
    singles = {}
    log("Computing grouped second-order perturbations: 384 test rows x 4 donor repeats")
    for g, cols in blocks.items():
        singles[g] = [booster.predict(replace_block(base, donor, cols), num_threads=THREADS) for donor in donors]
    group_pairs = []
    group_ids = list(GROUP_LABELS)
    matrix = np.zeros((len(group_ids), len(group_ids)))
    for a, ga in enumerate(group_ids):
        for b in range(a + 1, len(group_ids)):
            gb = group_ids[b]
            effects = []
            for k, donor in enumerate(donors):
                both = booster.predict(replace_block(base, donor, blocks[ga] + blocks[gb]), num_threads=THREADS)
                effects.append(base_pred - singles[ga][k] - singles[gb][k] + both)
            pair = np.concatenate(effects)
            strength = float(np.mean(np.abs(pair)))
            matrix[a, b] = matrix[b, a] = strength
            group_pairs.append({"group_1": ga, "group_2": gb, "factor_1": GROUP_LABELS[ga], "factor_2": GROUP_LABELS[gb],
                "mean_abs_pair_interaction_pp": strength, "mean_signed_pair_pp": float(np.mean(pair)),
                "n": len(base), "donor_repeats": len(donors), "repeat_sd_pp": float(np.std([np.mean(np.abs(e)) for e in effects], ddof=1))})
        log(f"Group interactions: completed {ga}")
    pair_df = pd.DataFrame(group_pairs).sort_values("mean_abs_pair_interaction_pp", ascending=False)
    pair_df.to_csv(OUT / "group_interactions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(matrix, index=group_ids, columns=group_ids).to_csv(OUT / "interaction_matrix.csv", encoding="utf-8-sig")
    # A few additive-function sentinels verify the second-order difference definition.
    qa_rng = np.random.default_rng(47)
    qa = qa_rng.normal(size=(24, 3)); qb = qa_rng.normal(size=(24, 3))
    additive_error = np.max(np.abs((qa[:,0]+qa[:,1]+qa[:,2]) - (qb[:,0]+qa[:,1]+qa[:,2])
        - (qa[:,0]+qb[:,1]+qa[:,2]) + (qb[:,0]+qb[:,1]+qa[:,2])))
    assert additive_error < 1e-12
    dump("interaction_checks.json", {"n": len(interaction_i), "donor_repeats": len(donors),
        "method": "second_order_grouped_prediction_perturbation", "additive_function_max_error": float(additive_error),
        "definition": "D_AB = f(x) - f(x with A from z) - f(x with B from z) + f(x with both A,B from z). Same observed donor z for both blocks. Rank by mean absolute D over 384 fixed test rows and four donor repeats. Units: PCE percentage points.",
        "unsupported_backend": "Installed SHAP interaction backend cannot represent this LightGBM model with categorical splits (TreeEnsemble has no attribute values). Native LightGBM main SHAP remains exact.",
        "uncertainty": "Perturbed combinations may be outside observed data support; not a SHAP interaction decomposition, causal effect, or significance test."})
    # No variable-pair results are invented; group perturbations are the interaction endpoint.
    # Targeted observed combination tables, with sample counts rather than extrapolated optima.
    def family(value, options):
        s = clean_cat(value)
        if s == "__missing__": return "Not reported"
        hits = [name for token, name in options if token in s]
        return "+".join(dict.fromkeys(hits)) if hits else "Other"
    comb = pd.DataFrame({
        "etl_family": test_raw.etl_material.map(lambda v: family(v, [("tio2","TiO2"),("sno2","SnO2"),("pcbm","PCBM"),("c60","C60"),("zno","ZnO")])),
        "htl_family": test_raw.htl_material.map(lambda v: family(v, [("spiro","Spiro"),("ptaa","PTAA"),("pedot","PEDOT:PSS"),("nio","NiOx"),("pacz","PACz")])),
        "solvent_family": test_raw.solvent_system.map(lambda v: family(v, [("dmf","DMF"),("dmso","DMSO"),("gbl","GBL"),("ipa","IPA"),("nmp","NMP")])),
        "anneal_bin": pd.cut(x.iloc[test_i]["anneal_temperature_C__last_known"].to_numpy(), [-np.inf,80,100,120,150,np.inf]).astype(str),
        "pce": y.iloc[test_i].to_numpy(),
    })
    combo_results=[]
    for ca, cb in [("etl_family","htl_family"),("solvent_family","anneal_bin")]:
        for (a,b), part in comb.groupby([ca,cb]):
            if len(part)<30: continue
            combo_results.append({"factor_1": ca,"category_1":a,"factor_2":cb,"category_2":b,"n":len(part),
                "observed_mean_pce_pct":float(part.pce.mean()),"observed_median_pce_pct":float(part.pce.median()),"observed_sd_pp":float(part.pce.std(ddof=1))})
    pd.DataFrame(combo_results).to_csv(OUT / "observed_combinations.csv",index=False,encoding="utf-8-sig")
    feature_audit=[]
    for c in x:
        missing = (x[c] == "__missing__").sum() if c in cats else x[c].isna().sum()
        feature_audit.append({"feature":c,"group":groups[c],"categorical":c in cats,"n":len(x),"missing_n":int(missing),"coverage_pct":100*(1-missing/len(x))})
    pd.DataFrame(feature_audit).to_csv(OUT / "feature_coverage.csv",index=False,encoding="utf-8-sig")
    summary = {"data": data_audit,"models":results,"best_predictor":best_name,"explanation_model":best_lgb_name,
               "top_groups":group_ranking.to_dict(orient="records"),"top_group_interactions":pair_df.head(15).to_dict(orient="records"),
               "top_features":ranking.head(25).to_dict(orient="records")}
    dump("analysis_summary.json",summary)
    log("Complete: " + json.dumps({"best":best_name,"explanation":best_lgb_name,"test":next(r["test"] for r in results if r["model"]==best_name)},ensure_ascii=False))

if __name__ == "__main__":
    main()
