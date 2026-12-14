import unittest

import numpy as np
import torch

from src.simulation.loop import simulate
from src.simulation.torch_loop import simulate_torch


def identity(spectrum):
    return spectrum


class TorchStreamLoopTests(unittest.TestCase):
    def assert_tensor_matches_numpy(self, actual, expected, atol=1e-10):
        np.testing.assert_allclose(actual.detach().cpu().numpy(), expected, atol=atol, rtol=atol)

    def test_nonintegral_delay_matches_numpy_common_region(self):
        hop, delay, gain = 32, 39, 2.0
        target = np.random.default_rng(31).normal(size=256)
        rir = np.array([0.2, -0.1])
        expected_output, expected_feedback = simulate(target, rir, delay, gain, hop, lambda spectrum: spectrum)

        result = simulate_torch(
            torch.tensor(target, dtype=torch.float64).unsqueeze(0),
            torch.tensor(rir, dtype=torch.float64),
            delay,
            gain,
            hop,
            identity,
        )

        self.assert_tensor_matches_numpy(result.output[0, :target.size], expected_output)
        self.assert_tensor_matches_numpy(result.feedback[0, :target.size], expected_feedback)

    def test_impulse_first_return_is_2464(self):
        hop, delay = 64, 2400
        target = torch.zeros((1, 2560), dtype=torch.float64)
        target[0, 0] = 1.0
        result = simulate_torch(
            target,
            torch.tensor([0.2, 0.0, -0.04], dtype=torch.float64),
            delay,
            2.0,
            hop,
            identity,
        )
        first = int(torch.nonzero(result.feedback[0].abs() > 1e-12, as_tuple=False)[0].item())
        self.assertEqual(first, 2464)

    def test_variable_lengths_short_tail_and_zero_feedback_reconstruct(self):
        hop = 32
        rng = np.random.default_rng(47)
        target = torch.tensor(rng.normal(size=(2, 101)), dtype=torch.float64)
        lengths = torch.tensor([101, 63])
        target[1, 63:] = 100.0  # Invalid padding must not leak into the shorter recording.

        result = simulate_torch(
            target,
            torch.zeros(1, dtype=torch.float64),
            39,
            2.0,
            hop,
            identity,
            lengths=lengths,
        )

        for batch_index, length in enumerate(lengths.tolist()):
            self.assert_tensor_matches_numpy(
                result.output[batch_index, hop:hop + length],
                target[batch_index, :length].numpy(),
            )
            self.assert_tensor_matches_numpy(result.feedback[batch_index, :length], np.zeros(length))
        np.testing.assert_array_equal(result.output_lengths.numpy(), np.array([133, 95]))
        np.testing.assert_array_equal(result.feedback_lengths.numpy(), lengths.numpy())

    def test_chunked_input_matches_whole_sentence(self):
        hop = 32
        target = torch.tensor(np.random.default_rng(71).normal(size=(1, 197)), dtype=torch.float64)
        rir = torch.tensor([0.3, -0.1, 0.05], dtype=torch.float64)
        whole = simulate_torch(target, rir, 39, 1.5, hop, identity)
        chunked = simulate_torch(
            target,
            rir,
            39,
            1.5,
            hop,
            identity,
            chunk_sizes=(17, 53, 4, 96, 27),
        )
        self.assert_tensor_matches_numpy(chunked.output, whole.output.detach().numpy())
        self.assert_tensor_matches_numpy(chunked.feedback, whole.feedback.detach().numpy())

    def test_feedback_path_is_differentiable(self):
        target = torch.linspace(-0.5, 0.5, 160, dtype=torch.float64).unsqueeze(0).requires_grad_()
        gain = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
        result = simulate_torch(
            target,
            torch.tensor([0.4, -0.1], dtype=torch.float64),
            32,
            gain,
            32,
            identity,
        )
        loss = result.feedback[:, 64:].square().mean() + result.output[:, 64:].square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(target.grad).all())
        self.assertGreater(float(target.grad.abs().max()), 0.0)
        self.assertTrue(torch.isfinite(gain.grad))
        self.assertGreater(float(gain.grad.abs()), 0.0)

    def test_first_three_frames_match_numpy_trace(self):
        hop, delay = 8, 8
        target = np.linspace(-0.3, 0.6, 24)
        rir = np.array([0.25, -0.1])
        expected_output, expected_feedback = simulate(target, rir, delay, 1.5, hop, lambda spectrum: spectrum)
        result = simulate_torch(
            torch.tensor(target, dtype=torch.float64).unsqueeze(0),
            torch.tensor(rir, dtype=torch.float64),
            delay,
            1.5,
            hop,
            identity,
        )
        self.assert_tensor_matches_numpy(result.output[0, :3 * hop], expected_output[:3 * hop])
        self.assert_tensor_matches_numpy(result.feedback[0, :3 * hop], expected_feedback[:3 * hop])


if __name__ == "__main__":
    unittest.main()
