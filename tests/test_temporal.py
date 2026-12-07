import unittest
from pathlib import Path

import numpy as np

from src.temporal.features import N_FEATURES, frame_features, mirror
from src.temporal.model import Resampler, TemporalSquatCounter, windows, DEFAULT_WEIGHTS


def fake_pose(knee_bend=0.0, x0=0.5):
    img = np.zeros((33, 4))
    img[:, 3] = 0.9
    pts = {11: (x0 - .05, .3), 12: (x0 + .05, .3), 23: (x0 - .04, .55), 24: (x0 + .04, .55),
           25: (x0 - .04 - knee_bend, .7), 26: (x0 + .04 + knee_bend, .7), 27: (x0 - .04, .85), 28: (x0 + .04, .85)}
    for k, (x, y) in pts.items():
        img[k, :2] = (x, y)
    return img


class FeatureTests(unittest.TestCase):
    def test_missing_pose_is_zero_with_flag_off(self):
        f = frame_features(None)
        self.assertEqual(f.shape, (N_FEATURES,))
        self.assertEqual(f[-1], 0)

    def test_mirror_is_an_involution(self):
        f = frame_features(fake_pose(0.03), fake_pose(0.03))
        np.testing.assert_allclose(mirror(mirror(f)), f, atol=1e-6)

    def test_translation_invariant(self):
        a = frame_features(fake_pose(x0=0.4))
        b = frame_features(fake_pose(x0=0.6))
        np.testing.assert_allclose(a, b, atol=1e-5)


class ResamplerTests(unittest.TestCase):
    def test_uniform_grid_from_irregular_frames(self):
        r = Resampler()
        f = frame_features(fake_pose())
        grid = []
        for t in [0.0, 0.05, 0.07, 0.2, 0.31]:
            grid += [g for g, _ in r.push(t, f)]
        np.testing.assert_allclose(np.diff(grid), 1 / 30, atol=1e-9)
        self.assertLessEqual(grid[-1], 0.31)

    def test_windows_are_causal(self):
        F = np.arange(5, dtype=np.float32)[:, None]
        W = windows(F, 3)
        np.testing.assert_array_equal(W[0], [0, 0, 0])
        np.testing.assert_array_equal(W[4], [2, 3, 4])


class _StubModel:
    window = 2
    counter_params = dict(hi=0.7, lo=0.3, min_down_s=0.2)

    def __init__(self):
        self.p = 0.0

    def predict(self, X):
        return np.array([self.p])


class CounterTests(unittest.TestCase):
    def run_profile(self, profile, dt=1 / 30):
        m = _StubModel()
        c = TemporalSquatCounter(m)
        img = fake_pose()
        for i, p in enumerate(profile):
            m.p = p
            c.update(i * dt, img, None)
        return c

    def test_full_cycle_counts_once(self):
        c = self.run_profile([0.1] * 10 + [0.9] * 15 + [0.1] * 10)
        self.assertEqual(c.count, 1)

    def test_brief_spike_ignored(self):
        c = self.run_profile([0.1] * 10 + [0.9] * 3 + [0.1] * 10)
        self.assertEqual(c.count, 0)

    def test_hovering_between_thresholds_does_not_double_count(self):
        c = self.run_profile([0.1] * 5 + [0.9] * 10 + [0.5, 0.75, 0.5, 0.8] * 5 + [0.1] * 5)
        self.assertEqual(c.count, 1)

    @unittest.skipUnless(DEFAULT_WEIGHTS.exists(), "trained weights not present")
    def test_shipped_weights_load(self):
        from src.temporal.model import WindowMLP
        m = WindowMLP()
        X = np.zeros((2, m.window * N_FEATURES), np.float32)
        p = m.predict(X)
        self.assertTrue(np.all((p >= 0) & (p <= 1)))


if __name__ == "__main__":
    unittest.main()
