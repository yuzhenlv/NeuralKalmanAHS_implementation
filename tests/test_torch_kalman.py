import unittest

import numpy as np
import torch

from src.models.kalman import update, update_torch


DENOMINATOR_FLOOR = 1e-12


def _complex_normal(rng, shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def _torch_inputs(values, dtype):
    complex_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64
    y, reference, weight, variance, observation, process = values
    return (
        torch.tensor(y, dtype=complex_dtype),
        torch.tensor(reference, dtype=complex_dtype),
        torch.tensor(weight, dtype=complex_dtype),
        torch.tensor(variance, dtype=dtype),
        torch.tensor(observation, dtype=dtype),
        torch.tensor(process, dtype=dtype),
    )


def _numpy_outputs(values, transition, alpha):
    return update(*values, transition, alpha)


def _maximum_errors(tensor_outputs, numpy_outputs):
    names = ("E", "W_next", "P_next", "K")
    return {
        name: float(np.max(np.abs(tensor.detach().cpu().numpy() - expected)))
        for name, tensor, expected in zip(names, tensor_outputs, numpy_outputs)
    }


def multiframe_alignment_errors(dtype):
    """Return per-output maximum error for a fixed two-recording, five-frame case."""
    rng = np.random.default_rng(20261115)
    batch, bins, frames = 2, 7, 5
    transition, alpha = 0.9999, 0.5
    reference = _complex_normal(rng, (batch, bins))
    weight = _complex_normal(rng, (batch, bins))
    variance = rng.uniform(0.1, 2.0, size=(batch, bins))
    maximum = {name: 0.0 for name in ("E", "W_next", "P_next", "K")}

    for _ in range(frames):
        values = (
            _complex_normal(rng, (batch, bins)),
            reference,
            weight,
            variance,
            rng.uniform(1e-3, 1.0, size=(batch, bins)),
            rng.uniform(1e-5, 1e-2, size=(batch, bins)),
        )
        expected = _numpy_outputs(values, transition, alpha)
        actual = update_torch(*_torch_inputs(values, dtype), transition, alpha)
        errors = _maximum_errors(actual, expected)
        maximum = {name: max(maximum[name], errors[name]) for name in maximum}
        reference, weight, variance, _ = expected

    return maximum


class TorchKalmanTests(unittest.TestCase):
    def assert_matches_numpy(self, values, transition=0.9999, alpha=0.5, dtype=torch.float64,
                             atol=1e-10):
        expected = _numpy_outputs(values, transition, alpha)
        actual = update_torch(*_torch_inputs(values, dtype), transition, alpha)
        errors = _maximum_errors(actual, expected)
        self.assertLessEqual(max(errors.values()), atol, errors)
        return actual

    def test_fixed_complex_example(self):
        values = (
            np.array([[3 + 1j]]),
            np.array([[1j]]),
            np.array([[1 + 0j]]),
            np.array([[2.0]]),
            np.array([[2.0]]),
            np.array([[0.1]]),
        )
        residual, next_weight, next_variance, gain = self.assert_matches_numpy(
            values, transition=1.0, alpha=0.5
        )
        self.assertAlmostEqual(residual.item(), 3 + 0j)
        self.assertAlmostEqual(gain.item(), -0.5j)
        self.assertAlmostEqual(next_weight.item(), 1 - 1.5j)
        self.assertAlmostEqual(next_variance.item(), 1.6)

    def test_zero_reference(self):
        values = (
            np.array([[1 + 2j, -3 + 4j, 2 - 1j], [-1j, 5 + 0j, -2 - 3j]]),
            np.zeros((2, 3), dtype=np.complex128),
            np.array([[1 - 1j, 2j, -3 + 2j], [0.5j, 2 - 2j, 1 + 4j]]),
            np.full((2, 3), 0.75),
            np.full((2, 3), 0.2),
            np.full((2, 3), 0.01),
        )
        residual, next_weight, next_variance, gain = self.assert_matches_numpy(values)
        np.testing.assert_allclose(residual.numpy(), values[0], atol=1e-12)
        np.testing.assert_allclose(gain.numpy(), 0, atol=1e-12)
        np.testing.assert_allclose(next_weight.numpy(), 0.9999 * values[2], atol=1e-12)
        np.testing.assert_allclose(next_variance.numpy(), 0.9999 ** 2 * values[3] + values[5], atol=1e-12)

    def test_weak_reference_uses_denominator_floor(self):
        values = (
            np.array([[2 + 3j, -4 + 1j], [1 - 2j, -3 - 4j]]),
            np.array([[1e-8 + 1e-8j, -2e-8j], [3e-8, -1e-8 + 2e-8j]]),
            np.array([[1 - 2j, 2 + 1j], [-1j, 3 - 2j]]),
            np.full((2, 2), 0.5),
            np.full((2, 2), 1e-16),
            np.full((2, 2), 1e-4),
        )
        raw_denominator = values[3] * np.abs(values[1]) ** 2 + values[4]
        self.assertLess(float(raw_denominator.max()), DENOMINATOR_FLOOR)
        self.assert_matches_numpy(values)

    def test_two_recordings_over_multiple_frames_float64(self):
        errors = multiframe_alignment_errors(torch.float64)
        self.assertLessEqual(max(errors.values()), 1e-10, errors)

    def test_two_recordings_over_multiple_frames_float32(self):
        errors = multiframe_alignment_errors(torch.float32)
        self.assertLessEqual(max(errors.values()), 1e-5, errors)


if __name__ == "__main__":
    unittest.main()
