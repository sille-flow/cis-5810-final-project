"""Clip-level squat signals used to verify counts and derive timing labels.

These helpers look at a whole cached clip (offline), so they may use
clip-wide statistics such as percentiles. They are for *labeling* only; the
streaming model never sees these clip-level normalizations.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

TARGET_FPS = 30.0


def _angle(a, b, c):
    ba, bc = a - b, c - b
    n = np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1)
    cos = np.sum(ba * bc, axis=-1) / np.where(n < 1e-9, np.nan, n)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def world_knee_angle(world):
    """Mean 3D knee angle (deg) per frame from (T,33,4) world landmarks."""
    left = _angle(world[:, 23, :3], world[:, 25, :3], world[:, 27, :3])
    right = _angle(world[:, 24, :3], world[:, 26, :3], world[:, 28, :3])
    return np.nanmean(np.stack([left, right]), axis=0)


def interp_nans(x, max_gap=None):
    x = np.asarray(x, float).copy()
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return x
    idx = np.arange(len(x))
    filled = np.interp(idx, idx[ok], x[ok])
    if max_gap is not None:
        # keep long gaps as NaN
        run_start = None
        for i in range(len(x) + 1):
            bad = i < len(x) and not ok[i]
            if bad and run_start is None:
                run_start = i
            elif not bad and run_start is not None:
                if i - run_start > max_gap:
                    filled[run_start:i] = np.nan
                run_start = None
    return filled


def smooth(x, win):
    if win <= 1:
        return x
    k = np.ones(win) / win
    pad = np.pad(x, (win // 2, win - 1 - win // 2), mode="edge")
    return np.convolve(pad, k, mode="valid")


def resample(times, values, fps=TARGET_FPS):
    """Linear resample of (T,...) values onto a uniform grid starting at times[0]."""
    grid = np.arange(times[0], times[-1] + 1e-9, 1.0 / fps)
    flat = values.reshape(len(times), -1)
    out = np.empty((len(grid), flat.shape[1]))
    for j in range(flat.shape[1]):
        col = flat[:, j]
        ok = np.isfinite(col)
        if ok.sum() < 2:
            out[:, j] = np.nan
            continue
        out[:, j] = np.interp(grid, times[ok], col[ok])
        # re-insert NaN where source frames nearest the grid point were missing
        nearest = np.clip(np.searchsorted(times, grid), 0, len(times) - 1)
        out[~ok[nearest], j] = np.nan
    return grid, out.reshape((len(grid),) + values.shape[1:])


def depth_signal(cache, fps=TARGET_FPS, prefer="world"):
    """Clip-normalized squat depth (0 standing .. 1 deepest) on a uniform grid.

    Uses the 2D image knee angle when tracked, otherwise the 3D world knee
    angle; both are rescaled per clip with robust percentiles.
    """
    t = cache["times"]
    a2 = np.asarray(cache["angles"], float)
    a3 = world_knee_angle(cache["world_landmarks"])
    grid, both = resample(t, np.stack([a2, a3], 1), fps)
    sig = []
    for col in both.T:
        c = interp_nans(col, max_gap=int(0.5 * fps))
        if np.isfinite(c).mean() < 0.5:
            sig.append(None)
            continue
        hi, lo = np.nanpercentile(c, 92), np.nanpercentile(c, 4)
        sig.append(np.clip((hi - c) / max(hi - lo, 1e-6), -0.2, 1.3))
    # 3D world knee angle is view-invariant (2D collapses in frontal views);
    # prefer="image" uses the 2D angle the hybrid counter relies on.
    if prefer == "world" and sig[1] is not None:
        return grid, smooth(interp_nans(sig[1]), 5), "world"
    if sig[0] is None and sig[1] is None:
        return grid, np.full(len(grid), np.nan), "none"
    if sig[0] is None:
        d, src = sig[1], "world"
    elif sig[1] is None:
        d, src = sig[0], "image"
    else:
        d = np.where(np.isfinite(sig[0]), sig[0], sig[1])
        src = "image+world"
    d = interp_nans(d)
    return grid, smooth(d, 5), src


def detect_bottoms(depth, fps=TARGET_FPS, prominence=0.35, min_sep_s=0.8):
    peaks, props = find_peaks(np.nan_to_num(depth, nan=0.0), prominence=prominence,
                              distance=max(1, int(min_sep_s * fps)), height=0.5)
    return peaks, props["prominences"]


def rep_segments(depth, bottoms, level=0.5):
    """For each bottom, the contiguous frame interval where depth >= level."""
    segs = []
    for b in bottoms:
        s = b
        while s > 0 and depth[s - 1] >= level:
            s -= 1
        e = b
        while e < len(depth) - 1 and depth[e + 1] >= level:
            e += 1
        segs.append((s, e))
    return segs
