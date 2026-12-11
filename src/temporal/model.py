"""Numpy-only inference for the temporal squat model + a streaming counter.

The model is a small MLP over a causal window of the last WINDOW frames
(resampled to 30 Hz). It outputs p(down): the probability the person is in
the lower half of a squat. A hysteresis state machine turns p(down) into
counts: a rep is counted only after a full stand -> down -> stand cycle.
Training happens offline (scripts/temporal/train_temporal.py); deployment
needs only numpy.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict
import json
from pathlib import Path

import numpy as np

from src.temporal.features import N_FEATURES, frame_features

FPS = 30.0
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = ROOT / "models" / "temporal_squat_mlp.npz"


class Resampler:
    """Turns irregular camera frames into a uniform 30 Hz feature stream."""

    def __init__(self, fps=FPS, hold_s=0.25):
        self.dt, self.hold_s = 1.0 / fps, hold_s
        self.next_t = None
        self.prev = None

    def push(self, t, f):
        seen = f[-1] > 0
        if self.next_t is None:
            self.next_t = t
        out = []
        while self.next_t <= t + 1e-9:
            g = self.next_t
            prev_seen = self.prev is not None and self.prev[1][-1] > 0
            if prev_seen and seen and t > self.prev[0]:
                a = (g - self.prev[0]) / (t - self.prev[0])
                fg = (1 - a) * self.prev[1] + a * f
            elif seen and abs(g - t) <= self.dt:
                fg = f
            elif prev_seen and g - self.prev[0] <= self.hold_s:
                fg = self.prev[1]
            else:
                fg = np.zeros(N_FEATURES, np.float32)
            out.append((g, fg.astype(np.float32)))
            self.next_t += self.dt
        self.prev = (t, f)
        return out


def grid_features(cache):
    """Offline: (grid_times, (T,N_FEATURES)) exactly as the live counter sees them."""
    r = Resampler()
    gs, fs = [], []
    for t, i, w in zip(cache["times"], cache["image_landmarks"], cache["world_landmarks"]):
        f = frame_features(None if not np.isfinite(i).all() else i,
                           None if not np.isfinite(w).all() else w)
        for g, fg in r.push(float(t), f):
            gs.append(g); fs.append(fg)
    return np.asarray(gs), np.asarray(fs, np.float32)


def windows(feats, window):
    """(T,F) -> (T, window*F) causal windows, zero-padded at the start."""
    T, F = feats.shape
    pad = np.vstack([np.zeros((window - 1, F), np.float32), feats])
    idx = np.arange(T)[:, None] + np.arange(window)[None]
    return pad[idx].reshape(T, window * F)


class WindowMLP:
    def __init__(self, path=DEFAULT_WEIGHTS):
        d = np.load(path, allow_pickle=False)
        self.window = int(d["window"])
        self.mean, self.std = d["mean"], d["std"]
        n = int(d["n_layers"])
        self.W = [d[f"W{i}"] for i in range(n)]
        self.b = [d[f"b{i}"] for i in range(n)]
        self.counter_params = json.loads(str(d["counter_params"]))

    def predict(self, X):
        """X: (N, window*N_FEATURES) -> p(down) (N,)"""
        h = (np.asarray(X, np.float32) - self.mean) / self.std
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if i < len(self.W) - 1:
                h = np.maximum(h, 0)
        return 1.0 / (1.0 + np.exp(-h[:, 0]))


@dataclass
class TemporalEvent:
    start_s: float
    end_s: float
    peak_p: float


class TemporalSquatCounter:
    """Streaming counter. Call update(t, image_landmarks, world_landmarks) per frame."""

    def __init__(self, model: WindowMLP | None = None, hi=None, lo=None,
                 min_down_s=None, max_gap_s=1.0):
        self.model = model or WindowMLP()
        cp = self.model.counter_params
        self.hi = cp["hi"] if hi is None else hi
        self.lo = cp["lo"] if lo is None else lo
        self.min_down_s = cp["min_down_s"] if min_down_s is None else min_down_s
        self.max_gap_s = max_gap_s
        self.buf = deque([np.zeros(N_FEATURES, np.float32)] * self.model.window,
                         maxlen=self.model.window)
        self.events: list[TemporalEvent] = []
        self.state = "up"
        self.p = 0.0
        self.resampler = Resampler()
        self.last_seen = None
        self.down_start = None
        self.peak = 0.0
        self.status = "Stand in view to begin"

    def _step(self, t, f):
        self.buf.append(f)
        x = np.concatenate(self.buf)[None]
        self.p = float(self.model.predict(x)[0])
        event = None
        if self.state == "up" and self.p >= self.hi:
            self.state, self.down_start, self.peak = "down", t, self.p
            self.status = "Squatting"
        elif self.state == "down":
            self.peak = max(self.peak, self.p)
            if self.p <= self.lo:
                if t - self.down_start >= self.min_down_s:
                    event = TemporalEvent(self.down_start, t, self.peak)
                    self.events.append(event)
                    self.status = "Rep counted"
                self.state = "up"
        return event

    def reset_cycle(self, message):
        self.state = "up"
        self.down_start = None
        self.status = message

    def update(self, t, image=None, world=None):
        """Feed one camera frame. Returns a TemporalEvent if a rep completed."""
        f = frame_features(image, world)
        seen = f[-1] > 0
        if seen:
            if self.last_seen is not None and t - self.last_seen > self.max_gap_s:
                # long dropout: abandon any half-finished rep, restart cleanly
                self.reset_cycle("Tracking lost - stand up to restart")
                self.buf.extend([np.zeros(N_FEATURES, np.float32)] * self.model.window)
            self.last_seen = t
            if self.state == "up" and self.status.startswith(("Stand in view", "Tracking lost")):
                self.status = "Tracking"
        elif self.last_seen is not None and t - self.last_seen > self.max_gap_s:
            self.status = "Tracking lost - step back into view"
        events = []
        for g, fg in self.resampler.push(t, f):
            ev = self._step(g, fg)
            if ev:
                events.append(ev)
        return events[-1] if events else None

    @property
    def count(self):
        return len(self.events)


def run_on_cache(cache, model, **kw):
    c = TemporalSquatCounter(model, **kw)
    img, wld = cache["image_landmarks"], cache["world_landmarks"]
    for t, i, w in zip(cache["times"], img, wld):
        c.update(float(t), None if not np.isfinite(i).all() else i,
                 None if not np.isfinite(w).all() else w)
    return [asdict(e) for e in c.events]
