"""Diagnostics for the frozen temporal model on held-out clips.

1. Ablation: a hand-set 3D-knee-angle hysteresis rule (thresholds chosen on
   val), to separate "better signal" from "learned model".
2. Robustness: random pose dropouts (0.2-0.8 s) injected into test clips.
3. Responsiveness: delay from the labeled rep end to the count increment,
   and event precision/recall vs the timing labels (match within the rep).
Writes data/results/temporal_model/diagnostics.json.
"""
from __future__ import annotations
import csv, itertools, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.pose.cache import load_cache
from src.temporal.model import WindowMLP, run_on_cache
from src.temporal.signals import world_knee_angle, resample, interp_nans, smooth


def rule_count(cache, down_deg, up_deg, min_down_s):
    g, a = resample(cache["times"], world_knee_angle(cache["world_landmarks"])[:, None])
    a = smooth(interp_nans(a[:, 0], max_gap=8), 5)
    state, start, n = "up", None, 0
    for t, v in zip(g, a):
        if not np.isfinite(v):
            continue
        if state == "up" and v <= down_deg:
            state, start = "down", t
        elif state == "down" and v >= up_deg:
            n += (t - start) >= min_down_s
            state = "up"
    return int(n)


def with_dropouts(cache, rng, n_drops=4):
    c = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in cache.items()}
    T = len(c["times"])
    dt = np.median(np.diff(c["times"]))
    for _ in range(n_drops):
        L = int(rng.uniform(0.2, 0.8) / dt)
        s = rng.integers(0, max(1, T - L))
        c["image_landmarks"][s:s + L] = np.nan
        c["world_landmarks"][s:s + L] = np.nan
    return c


def main():
    rows = list(csv.DictReader((ROOT / "data/datasets/squat_catalog.csv").open(encoding="utf-8")))
    ev = defaultdict(list)
    for e in csv.DictReader((ROOT / "data/annotations/squat_rep_events.csv").open(encoding="utf-8")):
        ev[e["sample_id"]].append(e)
    caches = {r["sample_id"]: load_cache(ROOT / "data/cache/poses" / r["cache_file"]) for r in rows}
    model = WindowMLP()
    out = {}

    # 1. ablation rule, thresholds selected on val (macro over datasets)
    val = [r for r in rows if r["split"] == "val"]
    best = None
    for d, u, m in itertools.product([90, 100, 110, 120, 130, 140], [140, 150, 160], [0.15, 0.3]):
        if u <= d:
            continue
        per = defaultdict(list)
        for r in val:
            per[r["dataset"]].append(abs(rule_count(caches[r["sample_id"]], d, u, m) - int(r["rep_count"])))
        s = float(np.mean([np.mean(v) for v in per.values()]))
        if best is None or s < best[0]:
            best = (s, d, u, m)
    _, d, u, m = best
    abl = defaultdict(list)
    for r in rows:
        if r["split"] in ("test", "val"):
            n = rule_count(caches[r["sample_id"]], d, u, m)
            abl[f'{r["dataset"]}/{r["split"]}'].append(abs(n - int(r["rep_count"])))
    out["ablation_3d_angle_rule"] = dict(down_deg=d, up_deg=u, min_down_s=m, **{
        k: dict(clips=len(v), count_mae=round(float(np.mean(v)), 4), exact=round(float(np.mean(np.array(v) == 0)), 4))
        for k, v in sorted(abl.items())})

    # 2. dropout robustness on test clips (5 random seeds)
    test = [r for r in rows if r["split"] == "test"]
    rob = defaultdict(list)
    for seed in range(5):
        rng = np.random.default_rng(seed)
        for r in test:
            n = len(run_on_cache(with_dropouts(caches[r["sample_id"]], rng), model))
            rob[r["dataset"]].append(abs(n - int(r["rep_count"])))
    out["test_with_dropouts"] = {k: dict(runs=len(v), count_mae=round(float(np.mean(v)), 4),
                                         exact=round(float(np.mean(np.array(v) == 0)), 4)) for k, v in rob.items()}

    # 3. responsiveness + event matching on test clips with timing labels
    delays, tp, fp, fn = [], 0, 0, 0
    for r in test:
        pred = run_on_cache(caches[r["sample_id"]], model)
        labels = ev.get(r["sample_id"], [])
        used = set()
        for e in labels:
            s, b, t = float(e["start_s"]), float(e["bottom_s"]), float(e["end_s"])
            # a counted event belongs to this rep if its down-interval contains the bottom
            hit = [i for i, p in enumerate(pred) if i not in used and p["start_s"] - 0.3 <= b <= p["end_s"] + 0.3]
            if hit:
                used.add(hit[0]); tp += 1
                if r["dataset"] == "mmfit":  # mmfit end_s = leaving the lower half, comparable to count time
                    delays.append(pred[hit[0]]["end_s"] - t)
            else:
                fn += 1
        fp += len(pred) - len(used)
    out["test_event_matching"] = dict(tp=tp, fp=fp, fn=fn,
                                      precision=round(tp / max(tp + fp, 1), 4), recall=round(tp / max(tp + fn, 1), 4))
    out["test_count_delay_s_mmfit"] = dict(median=round(float(np.median(delays)), 3),
                                           p90=round(float(np.percentile(delays, 90)), 3), n=len(delays),
                                           meaning="count time minus the moment the labeled rep leaves the lower half")
    path = ROOT / "data/results/temporal_model/diagnostics.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
