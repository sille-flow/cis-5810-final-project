"""Tests for the per-rep form features, rule, and classifier pipeline.

Uses a synthetic 3D skeleton, so no video or MediaPipe is needed.
"""
import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.form.features import FORM_FEATURES, find_bottoms, rep_features
from src.form.model import FormClassifier, rule_predict

ROOT = Path(__file__).resolve().parents[1]


def skeleton(d, kmin=85.0, cave=0.0, lean=0.0, heel=0.0, stance=0.15):
    """One (33,4) world pose. d: 0 standing .. 1 bottom. y points down, z forward."""
    w = np.zeros((33, 4))
    w[:, 3] = 0.95
    knee_ang = 175.0 - d * (175.0 - kmin)
    shin = np.radians((180.0 - knee_ang) * 0.45)
    thigh = np.radians(180.0 - knee_ang) - shin
    torso = shin + np.radians(lean * d)
    for side, sx in ((0, -1), (1, 1)):
        ank = np.array([sx * stance, 0.8, 0.0])
        knee = ank + 0.42 * np.array([0, -np.cos(shin), np.sin(shin)])
        knee[0] = sx * stance * (1 - cave * d)
        hip = knee + 0.42 * np.array([0, -np.cos(thigh), -np.sin(thigh)])
        hip[0] = sx * 0.1
        sh = hip + 0.5 * np.array([0, -np.cos(torso), np.sin(torso)])
        sh[0] = sx * 0.18
        a, k, h, s = (27, 25, 23, 11) if side == 0 else (28, 26, 24, 12)
        w[a, :3], w[k, :3], w[h, :3], w[s, :3] = ank, knee, hip, sh
        w[29 + side, :3] = ank + [0, 0.05 - heel * d, -0.05]
        w[31 + side, :3] = ank + [0, 0.05, 0.15]
    return w


def synthetic_set(reps=8, fps=30.0, rep_s=2.0, pause_s=0.6, seed=0, noise=0.004, **form):
    rng = np.random.default_rng(seed)
    one = np.concatenate([np.zeros(int(pause_s * fps)), 0.5 * (1 - np.cos(np.linspace(0, 2 * np.pi, int(rep_s * fps))))])
    d = np.concatenate([np.tile(one, reps), np.zeros(int(pause_s * fps))])
    world = np.stack([skeleton(x, **form) for x in d])
    world[..., :3] += rng.normal(0, noise, world[..., :3].shape)
    return np.arange(len(d)) / fps, world


FORMS = {
    "good": dict(kmin=85),
    "shallow": dict(kmin=130),
    "knee_cave": dict(kmin=88, cave=0.6),
    "forward_lean": dict(kmin=90, lean=45),
}


class FeatureTests(unittest.TestCase):
    def feats(self, label):
        t, w = synthetic_set(**FORMS[label])
        b = find_bottoms(t, w)
        self.assertEqual(len(b), 8, label)
        X = np.array([rep_features(t, w, x) for x in b])
        return dict(zip(FORM_FEATURES, np.nanmean(X, 0)))

    def test_features_separate_the_faults(self):
        good, shallow, cave, lean = (self.feats(k) for k in FORMS)
        self.assertGreater(shallow["knee_angle_bottom"], good["knee_angle_bottom"] + 25)
        self.assertLess(shallow["hip_drop"], good["hip_drop"])
        self.assertLess(cave["knee_width_rel"], 0.7)
        self.assertAlmostEqual(good["knee_width_rel"], 1.0, delta=0.08)
        self.assertGreater(lean["torso_incline_bottom"], good["torso_incline_bottom"] + 25)
        self.assertGreater(good["coverage"], 0.95)

    def test_shallow_set_is_still_segmented(self):
        t, w = synthetic_set(**FORMS["shallow"])
        self.assertEqual(len(find_bottoms(t, w)), 8)

    def test_missing_pose_gives_nan_not_crash(self):
        t, w = synthetic_set(reps=2)
        w[:, :, :] = np.nan
        x = rep_features(t, w, 1.5)
        self.assertEqual(x.shape, (len(FORM_FEATURES),))
        self.assertEqual(x[FORM_FEATURES.index("coverage")], 0.0)

    def test_rule_labels_clear_cases(self):
        for label in FORMS:
            t, w = synthetic_set(**FORMS[label])
            preds = [rule_predict(rep_features(t, w, b)) for b in find_bottoms(t, w)]
            self.assertEqual(max(set(preds), key=preds.count), label)


class ThreeLabelTest(unittest.TestCase):
    def test_rule_never_says_knee_cave_when_not_studied(self):
        t, w = synthetic_set(**FORMS["knee_cave"])
        labels = ("good", "shallow", "forward_lean")
        preds = {rule_predict(rep_features(t, w, b), labels=labels) for b in find_bottoms(t, w)}
        self.assertNotIn("knee_cave", preds)


class SideViewTest(unittest.TestCase):
    def test_hidden_far_leg_still_counts(self):
        t, w = synthetic_set(**FORMS["good"])
        w[:, [25, 27, 29, 31], 3] = 0.35  # far leg occluded, as MediaPipe reports in side view
        b = find_bottoms(t, w)
        self.assertEqual(len(b), 8)
        x = dict(zip(FORM_FEATURES, rep_features(t, w, b[2])))
        self.assertGreater(x["coverage"], 0.95)
        self.assertLess(x["knee_angle_bottom"], 100)


class LayoutTest(unittest.TestCase):
    def test_view_label_layout_without_person_folder(self):
        sys.path.insert(0, str(ROOT / "scripts/form"))
        from extract_rep_features import discover
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "side" / "good").mkdir(parents=True)
            (root / "side" / "good" / "a.mp4").write_bytes(b"")
            (root / "front" / "knee_cave").mkdir(parents=True)
            (root / "front" / "knee_cave" / "b.MOV").write_bytes(b"")
            (root / "ellis" / "side" / "good").mkdir(parents=True)
            (root / "ellis" / "side" / "good" / "old.mp4").write_bytes(b"")  # old layout: skipped
            rows = sorted(discover(root), key=lambda r: r["video"])
        self.assertEqual([(r["view"], r["label"], r["person"]) for r in rows],
                         [("front", "knee_cave", "all"), ("side", "good", "all")])


class PipelineTest(unittest.TestCase):
    def test_train_form_end_to_end(self):
        try:
            import sklearn  # noqa: F401
        except ImportError:
            self.skipTest("scikit-learn not installed")
        rows = []
        seed = 0
        for person, scale in (("all", 1.0), ("all", 1.1)):
            for view in ("side", "front", "oblique"):
                for label, form in FORMS.items():
                    if label == "knee_cave":  # mirror the 3-label study
                        continue
                    seed += 1
                    form = dict(form, stance=0.15 * scale)
                    t, w = synthetic_set(seed=seed, noise=0.01, **form)
                    for i, b in enumerate(find_bottoms(t, w)):
                        r = dict(video_id=f"{view}_{label}_{scale}", person=person, view=view, label=label,
                                 rep=i, bottom_s=b)
                        r.update(zip(FORM_FEATURES, rep_features(t, w, b)))
                        rows.append(r)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with (tmp / "rep_features.csv").open("w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
            subprocess.run([sys.executable, str(ROOT / "scripts/form/train_form.py"),
                            "--features", str(tmp / "rep_features.csv"), "--out", str(tmp / "out"),
                            "--models-dir", str(tmp / "models")], check=True, capture_output=True)
            import json
            m = json.loads((tmp / "out" / "metrics.json").read_text())
            self.assertNotIn("person", m["protocols"])
            self.assertEqual(m["results"]["view/fault/logreg"]["classes"], ["good", "shallow", "forward_lean"])
            for name in ("metrics.json", "summary.md", "predictions.csv", "feature_importance.csv"):
                self.assertTrue((tmp / "out" / name).is_file(), name)
            clf = FormClassifier(tmp / "models" / "form_logreg.npz")
            t, w = synthetic_set(seed=999, **FORMS["shallow"])
            label, p, msg = clf.predict(rep_features(t, w, find_bottoms(t, w)[3]))
            self.assertEqual(label, "shallow")
            self.assertEqual(msg, "Go deeper")
            forest = FormClassifier(tmp / "models" / "form_forest.joblib")
            self.assertEqual(forest.predict(rep_features(t, w, find_bottoms(t, w)[3]))[0], "shallow")
            binary = FormClassifier(tmp / "models" / "form_logreg_binary.npz")
            self.assertEqual(set(binary.classes), {"good", "bad"})


if __name__ == "__main__":
    unittest.main()
