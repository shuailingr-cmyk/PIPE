"""Check the packaged source data and published test metrics."""

import csv
import hashlib
import json
import math
from pathlib import Path


root = Path(__file__).resolve().parents[1]
source = root / "data" / "01_performance_prediction.csv"
results = root / "results"
audit = json.loads((results / "data_audit.json").read_text(encoding="utf-8"))
models = json.loads((results / "model_comparison.json").read_text(encoding="utf-8"))
selected = next(model for model in models if model["selected_on_validation"])

digest = hashlib.sha256(source.read_bytes()).hexdigest()
assert digest == audit["source_sha256"], "Source CSV hash does not match data_audit.json"
with source.open(encoding="utf-8-sig", newline="") as handle:
    source_rows = sum(1 for _ in csv.reader(handle)) - 1
assert source_rows == audit["source_rows"], "Source row count differs from the audit"
assert audit["synthetic_rows_added"] == 0, "Published results must use observed rows only"

with (results / "test_predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
    rows = list(csv.DictReader(handle))
assert len(rows) == audit["test_n"], "Test prediction row count differs from the audit"
actual = [float(row["actual_pce_pct"]) for row in rows]
predicted = [float(row["predicted_pce_pct"]) for row in rows]
mean_actual = sum(actual) / len(actual)
sse = sum((a - p) ** 2 for a, p in zip(actual, predicted))
sst = sum((a - mean_actual) ** 2 for a in actual)
observed = {
    "r2": 1 - sse / sst,
    "mae_pp": sum(abs(a - p) for a, p in zip(actual, predicted)) / len(actual),
    "rmse_pp": math.sqrt(sse / len(actual)),
}
for name, value in observed.items():
    assert math.isclose(value, selected["test"][name], rel_tol=0, abs_tol=1e-9), name

print(f"Source: {source_rows:,} rows; SHA-256 verified")
print(f"Selected model: {selected['model']}; test rows: {len(rows):,}")
print(f"R2={observed['r2']:.6f}, MAE={observed['mae_pp']:.6f}, RMSE={observed['rmse_pp']:.6f}")
