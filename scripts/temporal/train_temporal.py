"""Steps 4-5: build window datasets, train the temporal MLP, select on val, test once.

Inputs: data/datasets/squat_catalog.csv and data/annotations/squat_rep_events.csv
(from verify_squat_catalog.py) plus the pose caches. Trains only on
split=train clips that have timing labels; chooses model + counter thresholds
on split=val; evaluates the frozen choice on split=test (and test_seen for
MM-Fit diagnosis). Writes models/temporal_squat_mlp.npz and
data/results/temporal_model/{predictions.csv,summary.json,selection.json}.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.pose.cache import load_cache
from src.temporal.features import mirror
from src.temporal.model import FPS, grid_features, windows
from src.temporal.signals import depth_signal

LABELED = {"markers", "auto_verified"}


def load_catalog():
    rows = list(csv.DictReader((ROOT / "data/datasets/squat_catalog.csv").open(encoding="utf-8")))
    ev = defaultdict(list)
    for e in csv.DictReader((ROOT / "data/annotations/squat_rep_events.csv").open(encoding="utf-8")):
        ev[e["sample_id"]].append(e)
    return rows, ev


def clip_arrays(row, events, cache_dir):
    cache = load_cache(cache_dir / row["cache_file"])
    g, F = grid_features(cache)
    prefer = "image" if row.get("signal_source", "").startswith("image") else "world"
    dg, depth, _ = depth_signal(cache, prefer=prefer)
    d = np.interp(g, dg, np.nan_to_num(depth, nan=0.0))
    y = np.zeros(len(g), np.float32)
    for e in events:
        s, b, t = float(e["start_s"]), float(e["bottom_s"]), float(e["end_s"])
        y[(g >= s) & (g <= t) & (d >= 0.5)] = 1
        y[np.argmin(abs(g - b))] = 1
    return dict(g=g, F=F, y=y, cache=cache)


def stretch(F, y, factor):
    T = len(F)
    src = np.arange(0, T - 1, factor)
    i0 = np.floor(src).astype(int); a = (src - i0)[:, None]
    i1 = np.minimum(i0 + 1, T - 1)
    return ((1 - a) * F[i0] + a * F[i1]).astype(np.float32), (y[np.rint(src).astype(int)] > .5).astype(np.float32)


def dropout_frames(F, rng, rate=0.03, max_len=8):
    F = F.copy()
    for s in np.where(rng.random(len(F)) < rate / max_len * 2)[0]:
        F[s:s + rng.integers(1, max_len)] = 0
    return F


def count_from_p(g, p, hi, lo, min_down_s):
    state, start, n = "up", None, 0
    for t, v in zip(g, p):
        if state == "up" and v >= hi:
            state, start = "down", t
        elif state == "down" and v <= lo:
            if t - start >= min_down_s:
                n += 1
            state = "up"
    return n


def to_numpy_weights(clf, mean, std, window, counter_params, path):
    W = [w.astype(np.float32) for w in clf.coefs_]
    b = [x.astype(np.float32) for x in clf.intercepts_]
    payload = dict(window=np.array(window), mean=mean.astype(np.float32), std=std.astype(np.float32),
                   n_layers=np.array(len(W)), counter_params=np.array(json.dumps(counter_params)))
    for i, (w, bb) in enumerate(zip(W, b)):
        payload[f"W{i}"], payload[f"b{i}"] = w, bb
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **payload)


def summarize(recs):
    err = [abs(r["predicted_count"] - r["true_count"]) for r in recs]
    return dict(clips=len(recs), count_mae=round(float(np.mean(err)), 4),
                exact=round(float(np.mean([e == 0 for e in err])), 4),
                within_one=round(float(np.mean([e <= 1 for e in err])), 4))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=ROOT / "data/cache/poses")
    ap.add_argument("--out", type=Path, default=ROOT / "data/results/temporal_model")
    ap.add_argument("--weights", type=Path, default=ROOT / "models/temporal_squat_mlp.npz")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from sklearn.neural_network import MLPClassifier

    rows, ev = load_catalog()
    data = {}
    for r in rows:
        if r["timing_label_status"].startswith("excluded"):
            continue
        data[r["sample_id"]] = clip_arrays(r, ev.get(r["sample_id"], []), args.cache)
    by = lambda split: [r for r in rows if r["split"] == split and r["sample_id"] in data]
    train = [r for r in by("train") if r["timing_label_status"] in LABELED]
    val = by("val")
    print(f"train clips with timing labels: {len(train)}  val clips: {len(val)}", flush=True)

    rng = np.random.default_rng(args.seed)
    grids = dict(window=[30, 45], hidden=[(64,), (64, 32)])
    thr = dict(hi=[0.5, 0.6, 0.7, 0.8], lo=[0.2, 0.3, 0.4], min_down_s=[0.15, 0.3, 0.45])
    best, log = None, []
    for window, hidden in itertools.product(grids["window"], grids["hidden"]):
        X, Y = [], []
        for r in train:
            d = data[r["sample_id"]]
            for F, y in [(d["F"], d["y"]), (mirror(d["F"]), d["y"])]:
                for factor in (1.0, 0.8, 1.25):
                    Fs, ys = (F, y) if factor == 1.0 else stretch(F, y, factor)
                    Fs = dropout_frames(Fs, rng)
                    Xw = windows(Fs, window)
                    X.append(Xw[::2]); Y.append(ys[::2])
        X, Y = np.vstack(X), np.concatenate(Y)
        mean, std = X.mean(0), X.std(0) + 1e-3
        clf = MLPClassifier(hidden_layer_sizes=hidden, alpha=1e-3, batch_size=512, learning_rate_init=1e-3,
                            max_iter=40, early_stopping=True, validation_fraction=0.1, n_iter_no_change=5,
                            random_state=args.seed)
        t0 = time.time()
        clf.fit((X - mean) / std, Y)
        pv = {r["sample_id"]: clf.predict_proba((windows(data[r["sample_id"]]["F"], window) - mean) / std)[:, 1] for r in val}
        for hi, lo, md in itertools.product(*thr.values()):
            if lo >= hi:
                continue
            per_ds = defaultdict(list)
            for r in val:
                n = count_from_p(data[r["sample_id"]]["g"], pv[r["sample_id"]], hi, lo, md)
                per_ds[r["dataset"]].append(abs(n - int(r["rep_count"])))
            score = float(np.mean([np.mean(v) for v in per_ds.values()]))  # equal weight per dataset
            entry = dict(window=window, hidden=list(hidden), hi=hi, lo=lo, min_down_s=md, val_mae_macro=round(score, 4),
                         **{f"val_mae_{k}": round(float(np.mean(v)), 4) for k, v in per_ds.items()})
            log.append(entry)
            if best is None or score < best[0]["val_mae_macro"] - 1e-9:
                best = (entry, clf, mean, std)
        print(f"window={window} hidden={hidden} rows={len(X)} fit={time.time()-t0:.0f}s best so far={best[0]}", flush=True)

    entry, clf, mean, std = best
    cp = dict(hi=entry["hi"], lo=entry["lo"], min_down_s=entry["min_down_s"])
    to_numpy_weights(clf, mean, std, entry["window"], cp, args.weights)

    # Frozen model: evaluate every split through the *streaming* code path.
    from src.temporal.model import WindowMLP, run_on_cache
    model = WindowMLP(args.weights)
    recs = []
    for r in rows:
        if r["sample_id"] not in data:
            continue
        events = run_on_cache(data[r["sample_id"]]["cache"], model)
        recs.append(dict(sample_id=r["sample_id"], dataset=r["dataset"], split=r["split"],
                         participant_id=r["participant_id"], camera_id=r["camera_id"],
                         true_count=int(r["rep_count"]), predicted_count=len(events),
                         abs_count_error=abs(len(events) - int(r["rep_count"])),
                         timing_label_status=r["timing_label_status"],
                         event_ends_s=" ".join(f'{e["end_s"]:.2f}' for e in events)))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0])); w.writeheader(); w.writerows(recs)
    groups = defaultdict(list)
    for r in recs:
        groups[f'{r["dataset"]}/{r["split"]}'].append(r)
    summary = dict(selected=entry, counter_params=cp,
                   by_dataset_split={k: summarize(v) for k, v in sorted(groups.items())},
                   note="Model and thresholds chosen on val only; test reported once with frozen weights. "
                        "Train-split rows are fit data, not generalization.")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out / "selection.json").write_text(json.dumps(sorted(log, key=lambda e: e["val_mae_macro"])[:40], indent=2) + "\n")
    print(json.dumps(summary["by_dataset_split"], indent=2))


if __name__ == "__main__":
    main()
