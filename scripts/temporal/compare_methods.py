"""Side-by-side offline comparison: hard-coded hybrid vs learned temporal model.

Reads data/results/squat_catalog_baseline/predictions.csv (run_squat_catalog.py
on squat_catalog.csv) and data/results/temporal_model/predictions.csv, and writes
data/results/temporal_model/comparison.csv and comparison.md.
"""
import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
base = {r["sample_id"]: r for r in csv.DictReader((ROOT / "data/results/squat_catalog_baseline/predictions.csv").open())}
temp = {r["sample_id"]: r for r in csv.DictReader((ROOT / "data/results/temporal_model/predictions.csv").open())}
diag = json.loads((ROOT / "data/results/temporal_model/diagnostics.json").read_text())
rows = []
for sid, t in temp.items():
    b = base[sid]
    rows.append(dict(sample_id=sid, dataset=t["dataset"], split=t["split"], camera_id=t["camera_id"],
                     true_count=int(t["true_count"]), hybrid=int(b["predicted_count"]), temporal=int(t["predicted_count"])))
out = ROOT / "data/results/temporal_model"
with (out / "comparison.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
g = defaultdict(list)
for r in rows:
    g[(r["dataset"], r["split"])].append(r)
def m(rs, k):
    e = np.array([abs(r[k] - r["true_count"]) for r in rs])
    return f"{e.mean():.2f}", f"{(e == 0).sum()}/{len(e)}"
lines = ["# Offline counting comparison (squats)", "",
         "Counts: FIT3D = rep_ann markers - 1; MM-Fit = set count. Hybrid = existing hard-coded 2D counter, "
         "unchanged parameters. Temporal = learned window MLP, trained on train, selected on val, test run once.", "",
         "| Dataset / split | Clips | Hybrid MAE | Hybrid exact | 3D-angle rule MAE | Temporal MAE | Temporal exact |",
         "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
abl = diag["ablation_3d_angle_rule"]
for (ds, sp) in sorted(g):
    rs = g[(ds, sp)]
    a = abl.get(f"{ds}/{sp}", {}).get("count_mae", "")
    bm, be = m(rs, "hybrid"); tm, te = m(rs, "temporal")
    note = " (fit data)" if sp == "train" else ""
    lines.append(f"| {ds} / {sp}{note} | {len(rs)} | {bm} | {be} | {a} | {tm} | {te} |")
lines += ["", "Held-out rows are `test` (and MM-Fit `test_seen`, same people as training). `train` rows "
          "are what the model was fit on and say nothing about generalization.", "",
          "## Temporal-model diagnostics (test)", "",
          f"- Event matching vs timing labels: precision {diag['test_event_matching']['precision']}, recall {diag['test_event_matching']['recall']} "
          f"({diag['test_event_matching']['tp']} reps).",
          f"- Count delay (MM-Fit): median {diag['test_count_delay_s_mmfit']['median']} s, p90 {diag['test_count_delay_s_mmfit']['p90']} s after the rep leaves the lower half.",
          f"- With 4 random 0.2-0.8 s pose dropouts per clip (5 seeds): MM-Fit MAE {diag['test_with_dropouts']['mmfit']['count_mae']}, "
          f"FIT3D MAE {diag['test_with_dropouts']['fit3d']['count_mae']}. A dropout during the bottom of a rep can lose that rep.",
          "", "## Worst hybrid errors (held-out)", "", "| Clip | True | Hybrid | Temporal |", "| --- | ---: | ---: | ---: |"]
held = sorted([r for r in rows if r["split"] in ("test", "test_seen")], key=lambda r: -abs(r["hybrid"] - r["true_count"]))[:8]
lines += [f"| {r['sample_id']} | {r['true_count']} | {r['hybrid']} | {r['temporal']} |" for r in held]
(out / "comparison.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
