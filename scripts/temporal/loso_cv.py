"""Grouped cross-validation for the temporal model vs the fixed baselines.

FIT3D: leave-one-subject-out (8 folds; all 4 cameras of the subject held out).
MM-Fit: leave-one-session-out (21 folds). The catalog has no MM-Fit person IDs
and some sessions share a person (the `test_seen` workouts), so MM-Fit folds
can be optimistic; the original cross-subject test split stays the clean check.

Architecture (window 30, MLP 64-32) and counter thresholds are frozen at the
values chosen on the validation split, then reused in every fold; only the
weights are refit. Each fold trains on every other group's clips that have
timing labels (both datasets). Baselines use fixed parameters, so they need no
refit: hybrid = existing predictions, 3D rule = thresholds from val.
Writes data/results/temporal_model/loso_folds.csv and loso_summary.json.
"""
from __future__ import annotations
import csv, json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts/temporal"))
from train_temporal import LABELED, clip_arrays, count_from_p, dropout_frames, load_catalog, stretch
from evaluate_temporal import rule_count
from src.temporal.features import mirror
from src.temporal.model import windows


def group_of(r):
    return ("fit3d", r["participant_id"]) if r["dataset"] == "fit3d" else ("mmfit", r["session_id"])


def main():
    from sklearn.neural_network import MLPClassifier
    sel = json.loads((ROOT / "data/results/temporal_model/summary.json").read_text())
    window, hidden = sel["selected"]["window"], tuple(sel["selected"]["hidden"])
    cp = sel["counter_params"]
    abl = json.loads((ROOT / "data/results/temporal_model/diagnostics.json").read_text())["ablation_3d_angle_rule"]
    hybrid = {r["sample_id"]: int(r["predicted_count"]) for r in
              csv.DictReader((ROOT / "data/results/squat_catalog_baseline/predictions.csv").open())}
    rows, ev = load_catalog()
    rows = [r for r in rows if not r["timing_label_status"].startswith("excluded")]
    t0 = time.time()
    data = {r["sample_id"]: clip_arrays(r, ev.get(r["sample_id"], []), ROOT / "data/cache/poses") for r in rows}
    print(f"loaded {len(data)} clips in {time.time()-t0:.0f}s", flush=True)
    # precompute augmented training windows per clip (fixed seed per clip)
    aug = {}
    for r in rows:
        if r["timing_label_status"] not in LABELED:
            continue
        d, rng, X, Y = data[r["sample_id"]], np.random.default_rng(abs(hash(r["sample_id"])) % 2**32), [], []
        for F, y in [(d["F"], d["y"]), (mirror(d["F"]), d["y"])]:
            for f in (1.0, 0.8, 1.25):
                Fs, ys = (F, y) if f == 1.0 else stretch(F, y, f)
                X.append(windows(dropout_frames(Fs, rng), window)[::2]); Y.append(ys[::2])
        aug[r["sample_id"]] = (np.vstack(X), np.concatenate(Y))
    groups = sorted({group_of(r) for r in rows})
    out = []
    for gi, g in enumerate(groups):
        tr = [s for s in aug if group_of(next(r for r in rows if r["sample_id"] == s)) != g]
        X = np.vstack([aug[s][0] for s in tr]); Y = np.concatenate([aug[s][1] for s in tr])
        mean, std = X.mean(0), X.std(0) + 1e-3
        clf = MLPClassifier(hidden_layer_sizes=hidden, alpha=1e-3, batch_size=512, max_iter=40,
                            early_stopping=True, validation_fraction=0.1, n_iter_no_change=5, random_state=0)
        clf.fit((X - mean) / std, Y)
        for r in (r for r in rows if group_of(r) == g):
            d = data[r["sample_id"]]
            p = clf.predict_proba((windows(d["F"], window) - mean) / std)[:, 1]
            n = count_from_p(d["g"], p, cp["hi"], cp["lo"], cp["min_down_s"])
            rule = rule_count(d["cache"], abl["down_deg"], abl["up_deg"], abl["min_down_s"])
            out.append(dict(dataset=g[0], group=g[1], sample_id=r["sample_id"], split=r["split"],
                            true_count=int(r["rep_count"]), temporal=n, hybrid=hybrid[r["sample_id"]], rule_3d=rule))
        fold = [o for o in out if o["group"] == g[1] and o["dataset"] == g[0]]
        print(f"[{gi+1}/{len(groups)}] {g} temporal err={[o['temporal']-o['true_count'] for o in fold]}", flush=True)
    res = ROOT / "data/results/temporal_model"
    with (res / "loso_folds.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    summ = {}
    for ds in ("mmfit", "fit3d"):
        o = [x for x in out if x["dataset"] == ds]
        summ[ds] = dict(folds=len({x["group"] for x in o}), clips=len(o), **{
            m: dict(count_mae=round(float(np.mean([abs(x[m] - x["true_count"]) for x in o])), 3),
                    exact=round(float(np.mean([x[m] == x["true_count"] for x in o])), 3),
                    worst_fold_mae=round(max(float(np.mean([abs(x[m] - x["true_count"]) for x in o if x["group"] == gg]))
                                             for gg in {x["group"] for x in o}), 3))
            for m in ("temporal", "rule_3d", "hybrid")})
    summ["protocol"] = __doc__.strip().splitlines()[0] + " FIT3D=subject folds, MM-Fit=session folds; frozen architecture/thresholds."
    (res / "loso_summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
