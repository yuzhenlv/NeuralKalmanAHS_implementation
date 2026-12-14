import numpy as np


def debug_scene(samples, seed):
    dry = np.random.default_rng(seed).normal(0, 0.02, samples)
    near = np.array([1.0, 0.0, 0.15])
    feedback = np.array([0.2, 0.0, -0.04])
    return np.convolve(dry, near)[:samples], feedback
