"""Per-frame landmark features for the learned temporal counter.

Only MediaPipe outputs are used (normalized image landmarks + world
landmarks), so the same function runs offline on caches and live on webcam
frames. No dataset ground-truth joints are ever used as inputs.
"""
from __future__ import annotations

import numpy as np

JOINTS = (11, 12, 23, 24, 25, 26, 27, 28)  # shoulders, hips, knees, ankles
# index pairs inside JOINTS that swap under a left/right mirror
_MIRROR = (1, 0, 3, 2, 5, 4, 7, 6)
N_FEATURES = len(JOINTS) * 3 + 4 + 1


def _angle(a, b, c):
    ba, bc = a - b, c - b
    n = np.linalg.norm(ba) * np.linalg.norm(bc)
    if not np.isfinite(n) or n < 1e-9:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(ba, bc) / n, -1, 1))))


def frame_features(image, world=None):
    """image/world: (33,4) arrays [x,y,z,visibility] or None -> (N_FEATURES,) float32.

    Layout: 8 joints x (x,y) hip-centred and torso-scaled, 8 visibilities,
    4 world angles (L/R knee, L/R hip, /180), presence flag.
    """
    out = np.zeros(N_FEATURES, np.float32)
    if image is None or not np.isfinite(image[[11, 12, 23, 24], :2]).all():
        return out
    hip = image[[23, 24], :2].mean(0)
    sh = image[[11, 12], :2].mean(0)
    torso = np.linalg.norm(sh - hip)
    if torso < 1e-4:
        return out
    pts = (image[list(JOINTS), :2] - hip) / torso
    vis = image[list(JOINTS), 3]
    out[:16] = np.nan_to_num(np.clip(pts, -4, 4)).ravel()
    out[16:24] = np.nan_to_num(vis)
    if world is not None and np.isfinite(world[:, :3]).all():
        w = world[:, :3]
        ang = [_angle(w[23], w[25], w[27]), _angle(w[24], w[26], w[28]),
               _angle(w[11], w[23], w[25]), _angle(w[12], w[24], w[26])]
        out[24:28] = np.nan_to_num(np.asarray(ang) / 180.0, nan=0.0)
    out[28] = 1.0
    return out


def mirror(feats):
    """Left/right mirror of a (..., N_FEATURES) feature array (augmentation)."""
    f = np.array(feats, copy=True)
    xy = f[..., :16].reshape(f.shape[:-1] + (8, 2))[..., list(_MIRROR), :]
    xy[..., 0] *= -1
    f[..., :16] = xy.reshape(f.shape[:-1] + (16,))
    f[..., 16:24] = f[..., 16:24][..., list(_MIRROR)]
    f[..., 24:28] = f[..., [25, 24, 27, 26]]
    return f
