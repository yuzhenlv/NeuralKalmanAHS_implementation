import unittest

import numpy as np

from src.models.kalman import update
from src.simulation.loop import simulate


class CoreTests(unittest.TestCase):
    def test_complex_gain(self):
        e, w, p, k = update(3+1j, 1j, 1, 2, 2, 0.1, 1, 0.5)
        self.assertAlmostEqual(k, -0.5j)
        self.assertAlmostEqual(e, 3)
        self.assertAlmostEqual(w, 1-1.5j)
        self.assertAlmostEqual(p, 1.6)

    def test_reconstruction(self):
        signal = np.random.default_rng(7).normal(size=256)
        output, feedback = simulate(signal, [0], 39, 2, 32, lambda y: y)
        np.testing.assert_allclose(output[32:], signal[:-32], atol=1e-12)
        self.assertFalse(feedback.any())

    def test_feedback_timing(self):
        signal = np.zeros(256)
        signal[0] = 1
        output, feedback = simulate(signal, [0.2, -0.1], 39, 2, 32, lambda y: y)
        expected = np.zeros_like(signal)
        expected[39:] = 2 * np.convolve(output, [0.2, -0.1])[:len(signal)-39]
        np.testing.assert_allclose(feedback, expected, atol=1e-12)
        self.assertAlmostEqual(feedback[71], 0.4)

    def test_reject_algebraic_loop(self):
        with self.assertRaises(ValueError):
            simulate(np.zeros(32), [1], 0, 1, 32, lambda y: y)
