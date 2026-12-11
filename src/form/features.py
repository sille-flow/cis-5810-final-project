"""Per-rep squat form features from MediaPipe world landmarks.

The form classifier judges one rep at a time. Given a pose cache (the same
arrays `src.pose.cache.extract_cached` returns) and the time of a rep's bottom,
`rep_features` returns one fixed-length vector describing that rep:

* depth:       knee and hip angles at the bottom, hip height, hip drop
* knee cave:   knee separation at the bottom relative to standing
* lean:        torso incline vs vertical, and torso vs shin angle
* heels:       heel rise at the bottom relative to standing
* control:     left/right asymmetry and rep duration
* quality:     how much of the rep window had usable landmarks

Everything uses metric 3D world landmarks so it does not depend on camera
distance or image aspect ratio. Standing values are measured in the same
window (frames with the straightest knees), so features such as hip drop and
knee-cave ratio are relative to the person's own stance.
"""
from __future__ import annotations

import numpy as np

# MediaPipe landmark indices
L_SH, R_SH, L_HIP, R_HIP = 11, 12, 23, 24
L_KNEE, R_KNEE, L_ANK, R_ANK = 25, 26, 27, 28
L_HEEL, R_HEEL, L_TOE, R_TOE = 29, 30, 31, 32
LOWER_BODY = (L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK)

UP = np.array([0.0, -1.0, 0.0])  # world y points down

FORM_FEATURES = (
    "knee_angle_bottom",      # deg, mean of L/R 3D knee angle at the bottom (small = deep)
    "hip_angle_bottom",       # deg, shoulder-hip-knee at the bottom
    "hip_height_bottom",      # (ankle_y - hip_y) / torso length at the bottom
    "hip_drop",               # standing hip height minus bottom hip height, same units
    "knee_width_rel",         # (knee sep / ankle sep) at bottom / same ratio standing (<1 = knees cave in)
    "knee_ankle_ratio_bottom",  # knee sep / ankle sep at the bottom
    "torso_incline_bottom",   # deg from vertical at the bottom
    "torso_incline_max",      # deg, max over the rep window
    "shin_incline_bottom",    # deg from vertical at the bottom
    "torso_minus_shin",       # deg, torso incline minus shin incline (large = chest dropping)
    "heel_rise",              # heel height above toe at bottom minus standing, / torso length
    "knee_asymmetry",         # deg, |left - right| knee angle at the bottom
    "duration_s",             # time spent >20 deg below the standing knee angle
    "coverage",               # fraction of window frames with the trunk and at least one leg visible
)


def _angle(a, b, c):
    """Angle ABC in degrees, vectorised over leading axes."""
    ba, bc = a - b, c - b
    n = np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1)
    cos = np.sum(ba * bc, axis=-1) / np.where(n < 1e-9, np.nan, n)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _incline(vec):
    """Angle of a vector from world vertical, degrees (0 = upright)."""
    n = np.linalg.norm(vec, axis=-1)
    cos = (vec @ UP) / np.where(n < 1e-9, np.nan, n)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _rolling_nanmedian(x, k=5):
    if len(x) < k:
        return x
    pad = np.pad(x, (k // 2, k - 1 - k // 2), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, k)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(win, axis=1)


def frame_signals(world, min_vis=0.4, prefer_gap=0.3):
    """(T,33,4) world landmarks -> dict of per-frame signals (NaN where unusable).

    Legs are checked separately. In a side view the far leg is hidden behind
    the near one (MediaPipe visibility ~0.35), so a frame is usable when the
    trunk and at least one leg are visible. When both legs pass but one is
    much less visible (by more than `prefer_gap`), only the clearer leg is
    used; otherwise the two legs are averaged. Two-leg signals (knee spacing,
    left/right asymmetry) are NaN unless both legs are clear.
    """
    w = np.asarray(world, float)
    xyz, vis = w[..., :3], np.nan_to_num(w[..., 3])
    fin = np.isfinite(xyz).all(axis=-1)

    def seen(ids):
        ids = list(ids)
        return fin[:, ids].all(axis=1) & (vis[:, ids] >= min_vis).all(axis=1)

    trunk = seen((L_SH, R_SH, L_HIP, R_HIP))
    leg_ids = ((L_HIP, L_KNEE, L_ANK), (R_HIP, R_KNEE, R_ANK))
    leg_ok = [trunk & seen(ids) for ids in leg_ids]
    leg_vis = [vis[:, list(ids[1:])].min(axis=1) for ids in leg_ids]
    use_l = leg_ok[0] & ~(leg_ok[1] & (leg_vis[1] - leg_vis[0] > prefer_gap))
    use_r = leg_ok[1] & ~(leg_ok[0] & (leg_vis[0] - leg_vis[1] > prefer_gap))
    ok = use_l | use_r
    both = use_l & use_r

    def combine(left, right):
        out = np.where(use_l & use_r, 0.5 * (left + right), np.where(use_l, left, right))
        return np.where(ok, out, np.nan)

    sh = 0.5 * (xyz[:, L_SH] + xyz[:, R_SH])
    hip = 0.5 * (xyz[:, L_HIP] + xyz[:, R_HIP])
    torso_len = np.linalg.norm(sh - hip, axis=-1)
    torso_len = np.where(torso_len < 1e-3, np.nan, torso_len)

    knee_l = _angle(xyz[:, L_HIP], xyz[:, L_KNEE], xyz[:, L_ANK])
    knee_r = _angle(xyz[:, R_HIP], xyz[:, R_KNEE], xyz[:, R_ANK])
    hip_l = _angle(xyz[:, L_SH], xyz[:, L_HIP], xyz[:, L_KNEE])
    hip_r = _angle(xyz[:, R_SH], xyz[:, R_HIP], xyz[:, R_KNEE])
    ank_y = combine(xyz[:, L_ANK, 1], xyz[:, R_ANK, 1])
    shin_l = _incline(xyz[:, L_KNEE] - xyz[:, L_ANK])
    shin_r = _incline(xyz[:, R_KNEE] - xyz[:, R_ANK])
    knee_sep = np.linalg.norm(xyz[:, L_KNEE] - xyz[:, R_KNEE], axis=-1)
    ank_sep = np.linalg.norm(xyz[:, L_ANK] - xyz[:, R_ANK], axis=-1)
    knee_ankle = np.where(both, knee_sep / np.where(ank_sep < 1e-3, np.nan, ank_sep), np.nan)
    heel_l = (xyz[:, L_TOE, 1] - xyz[:, L_HEEL, 1]) / torso_len  # >0 when heel above toe
    heel_r = (xyz[:, R_TOE, 1] - xyz[:, R_HEEL, 1]) / torso_len
    return dict(
        ok=ok,
        knee=combine(knee_l, knee_r),
        knee_l=np.where(both, knee_l, np.nan), knee_r=np.where(both, knee_r, np.nan),
        hip_angle=combine(hip_l, hip_r),
        hip_height=np.where(ok, (ank_y - hip[:, 1]) / torso_len, np.nan),
        knee_ankle=knee_ankle,
        torso_incline=np.where(trunk, _incline(sh - hip), np.nan),
        shin_incline=combine(shin_l, shin_r),
        heel=combine(heel_l, heel_r),
    )


def rep_features(times, world, bottom_s, half_window_s=1.5, smooth=5):
    """Feature vector (len(FORM_FEATURES),) for the rep whose bottom is near bottom_s.

    The bottom frame is re-located as the deepest knee angle within +-0.5 s of
    bottom_s, so either an offline bottom estimate or a live counter event
    (whose start/end bracket the bottom) can be passed in.
    """
    times = np.asarray(times, float)
    m = (times >= bottom_s - half_window_s) & (times <= bottom_s + half_window_s)
    idx = np.flatnonzero(m)
    out = np.full(len(FORM_FEATURES), np.nan)
    if len(idx) < 5:
        return out
    sig = frame_signals(world[idx])
    t = times[idx]
    s = {k: (v if k == "ok" else _rolling_nanmedian(v, smooth)) for k, v in sig.items()}
    knee = s["knee"]
    if np.isfinite(knee).sum() < 5:
        out[-1] = sig["ok"].mean()
        return out

    near = np.abs(t - bottom_s) <= 0.5
    cand = np.where(near & np.isfinite(knee), knee, np.inf)
    b = int(np.argmin(cand)) if np.isfinite(cand).any() else int(np.nanargmin(knee))

    stand_thr = np.nanpercentile(knee, 85)
    stand = np.isfinite(knee) & (knee >= stand_thr)

    def at_b(name):
        return s[name][b]

    def standing(name):
        v = s[name][stand]
        v = v[np.isfinite(v)]
        return float(np.median(v)) if len(v) else np.nan

    stand_knee = standing("knee")
    below = np.isfinite(knee) & (knee < stand_knee - 20)
    # contiguous run around b
    dur = 0.0
    if below[b]:
        lo = b
        while lo > 0 and below[lo - 1]:
            lo -= 1
        hi = b
        while hi < len(below) - 1 and below[hi + 1]:
            hi += 1
        dur = float(t[hi] - t[lo])

    kwr_stand = standing("knee_ankle")
    vals = dict(
        knee_angle_bottom=at_b("knee"),
        hip_angle_bottom=at_b("hip_angle"),
        hip_height_bottom=at_b("hip_height"),
        hip_drop=standing("hip_height") - at_b("hip_height"),
        knee_width_rel=at_b("knee_ankle") / kwr_stand if np.isfinite(kwr_stand) and kwr_stand > 1e-3 else np.nan,
        knee_ankle_ratio_bottom=at_b("knee_ankle"),
        torso_incline_bottom=at_b("torso_incline"),
        torso_incline_max=float(np.nanmax(s["torso_incline"])) if np.isfinite(s["torso_incline"]).any() else np.nan,
        shin_incline_bottom=at_b("shin_incline"),
        torso_minus_shin=at_b("torso_incline") - at_b("shin_incline"),
        heel_rise=at_b("heel") - standing("heel"),
        knee_asymmetry=abs(s["knee_l"][b] - s["knee_r"][b]),
        duration_s=dur,
        coverage=float(sig["ok"].mean()),
    )
    return np.array([vals[k] for k in FORM_FEATURES], float)


def find_bottoms(times, world, min_drop_deg=25.0, min_sep_s=0.8):
    """Offline rep segmentation from the 3D knee angle, normalized per clip.

    Each recorded set holds one label (all good, all shallow, ...), so a
    clip-relative threshold finds shallow reps that an absolute-depth counter
    could miss. Returns bottom times in seconds.
    """
    from scipy.signal import find_peaks
    times = np.asarray(times, float)
    knee = frame_signals(world)["knee"]
    ok = np.isfinite(knee)
    if ok.sum() < 10:
        return np.array([])
    fps = (len(times) - 1) / max(times[-1] - times[0], 1e-6)
    k = np.interp(np.arange(len(knee)), np.flatnonzero(ok), knee[ok])
    k = _rolling_nanmedian(k, max(3, int(round(fps * 0.15)) | 1))
    top = np.percentile(k, 90)
    depth = top - k  # degrees below standing
    prom = max(min_drop_deg, 0.4 * (top - np.percentile(k, 3)))
    peaks, _ = find_peaks(depth, prominence=prom, height=min_drop_deg,
                          distance=max(1, int(min_sep_s * fps)))
    return times[peaks]
