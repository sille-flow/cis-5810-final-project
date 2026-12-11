"""Form verdicts for one rep: a fixed-threshold rule (D1) and a learned model (D2/D3).

The learned model is trained offline by scripts/form/train_form.py with
scikit-learn, then exported as a multinomial logistic regression in a small
.npz, so the live demo needs only numpy (same approach as the temporal
counter).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.form.features import FORM_FEATURES

ROOT = Path(__file__).resolve().parents[2]
FOREST_FORM_MODEL = ROOT / "models" / "form_forest.joblib"
LOGREG_FORM_MODEL = ROOT / "models" / "form_logreg.npz"
# The random forest scored best on held-out camera views; it needs
# scikit-learn at run time. The logistic regression is numpy-only.
DEFAULT_FORM_MODEL = FOREST_FORM_MODEL if FOREST_FORM_MODEL.is_file() else LOGREG_FORM_MODEL

LABELS = ("good", "shallow", "knee_cave", "forward_lean")
FEEDBACK = {
    "good": "Good rep",
    "shallow": "Go deeper",
    "knee_cave": "Push knees out",
    "forward_lean": "Keep chest up",
}

# D1: thresholds fixed before looking at our recordings. They are coaching
# heuristics, not validated clinical standards; MediaPipe's 3D angles are
# estimates, so a "parallel" squat typically reads ~90-110 deg at the knee.
RULE_THRESHOLDS = dict(
    shallow_knee_deg=110.0,   # knee angle at bottom above this -> not deep enough
    cave_ratio=0.80,          # knee/ankle separation fell below 80% of standing
    lean_torso_deg=50.0,      # torso more than 50 deg from vertical at the bottom
)


def rule_predict(x, thresholds=RULE_THRESHOLDS, labels=LABELS):
    """x: (len(FORM_FEATURES),) -> label. Priority: depth, knees, lean.

    Only faults listed in `labels` are checked, so a study that records just
    good / shallow / forward_lean never gets a knee_cave verdict.
    """
    f = dict(zip(FORM_FEATURES, x))
    if ("shallow" in labels and np.isfinite(f["knee_angle_bottom"])
            and f["knee_angle_bottom"] > thresholds["shallow_knee_deg"]):
        return "shallow"
    if ("knee_cave" in labels and np.isfinite(f["knee_width_rel"])
            and f["knee_width_rel"] < thresholds["cave_ratio"]):
        return "knee_cave"
    if ("forward_lean" in labels and np.isfinite(f["torso_incline_bottom"])
            and f["torso_incline_bottom"] > thresholds["lean_torso_deg"]):
        return "forward_lean"
    return "good"


class FormClassifier:
    """Per-rep form model: a scikit-learn forest (.joblib) or the numpy logistic regression (.npz)."""

    def __init__(self, path=DEFAULT_FORM_MODEL):
        path = Path(path)
        self.pipeline = None
        if path.suffix == ".joblib":
            import joblib
            bundle = joblib.load(path)
            if tuple(bundle["features"]) != FORM_FEATURES:
                raise ValueError("Form model was trained with a different feature list; retrain it.")
            self.pipeline, self.features = bundle["pipeline"], list(bundle["features"])
            self.classes = [str(c) for c in self.pipeline.classes_]
            self.meta = bundle.get("meta", {})
            return
        d = np.load(path, allow_pickle=False)
        self.features = [str(s) for s in d["features"]]
        if tuple(self.features) != FORM_FEATURES:
            raise ValueError("Form model was trained with a different feature list; retrain it.")
        self.classes = [str(s) for s in d["classes"]]
        self.fill, self.mean, self.scale = d["fill"], d["mean"], d["scale"]
        self.coef, self.intercept = d["coef"], d["intercept"]
        self.meta = json.loads(str(d["meta"]))

    def predict_proba(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        if self.pipeline is not None:
            return self.pipeline.predict_proba(X)
        X = np.where(np.isfinite(X), X, self.fill)
        z = ((X - self.mean) / self.scale) @ self.coef.T + self.intercept
        if z.shape[1] == 1:  # binary model: sklearn stores one column
            p1 = 1 / (1 + np.exp(-z[:, 0]))
            return np.stack([1 - p1, p1], 1)
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def predict(self, x):
        """One rep -> (label, probability, feedback text)."""
        p = self.predict_proba(x)[0]
        i = int(np.argmax(p))
        label = self.classes[i]
        return label, float(p[i]), FEEDBACK.get(label, "Needs work" if label == "bad" else label)
