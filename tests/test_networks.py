import unittest

import torch

from src.models.networks import ObservationCovNet, ProcessCovNet, ReferenceNet


def complex_normal(generator, shape, dtype=torch.float64):
    real = torch.randn(shape, generator=generator, dtype=dtype)
    imaginary = torch.randn(shape, generator=generator, dtype=dtype)
    return torch.complex(real, imaginary)


class NetworkTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261115)
        self.reference = ReferenceNet().double().eval()
        self.observation = ObservationCovNet().double().eval()
        self.process = ProcessCovNet().double().eval()
        self.generator = torch.Generator().manual_seed(23)

    def assert_sigmoid_output(self, value):
        self.assertTrue(torch.isfinite(value).all())
        self.assertTrue(torch.all(value >= 0))
        self.assertTrue(torch.all(value <= 1))

    def test_batched_multiframe_shapes_and_ranges(self):
        batch, bins, frames = 2, 65, 4
        reference_state = None
        observation_state = None
        process_state = None
        for _ in range(frames):
            microphone = complex_normal(self.generator, (batch, bins))
            residual = complex_normal(self.generator, (batch, bins))
            old_weight = complex_normal(self.generator, (batch, bins))
            mask, reference_state = self.reference(microphone, residual, reference_state)
            observation, observation_state = self.observation(residual.abs(), observation_state)
            process, process_state = self.process(old_weight.abs(), process_state)
            self.assertEqual(mask.shape, (batch, bins))
            self.assertEqual(observation.shape, (batch, bins))
            self.assertEqual(process.shape, (batch, bins))
            self.assert_sigmoid_output(mask)
            self.assert_sigmoid_output(observation)
            self.assert_sigmoid_output(process)
            self.assertEqual(reference_state[0].shape, (2, batch, 300))
            self.assertEqual(reference_state[1].shape, (2, batch, 300))
            self.assertEqual(observation_state[0].shape, (batch, 65))
            self.assertEqual(observation_state[1].shape, (batch, 65))
            self.assertEqual(process_state[0].shape, (batch, 65))
            self.assertEqual(process_state[1].shape, (batch, 65))
            torch.testing.assert_close(ReferenceNet.masked_reference(microphone, mask), microphone * mask)

    def test_covariance_branches_do_not_share_parameters(self):
        observation_ids = {id(parameter) for parameter in self.observation.parameters()}
        process_ids = {id(parameter) for parameter in self.process.parameters()}
        self.assertTrue(observation_ids.isdisjoint(process_ids))

    def test_single_sentence_matches_its_batched_result(self):
        reference_batch = reference_single = None
        observation_state_batch = observation_state_single = None
        process_state_batch = process_state_single = None
        for _ in range(3):
            microphone = complex_normal(self.generator, (2, 65))
            residual = complex_normal(self.generator, (2, 65))
            old_weight = complex_normal(self.generator, (2, 65))
            mask_batch, reference_batch = self.reference(microphone, residual, reference_batch)
            mask_single, reference_single = self.reference(microphone[:1], residual[:1], reference_single)
            observation_batch, observation_state_batch = self.observation(
                residual.abs(), observation_state_batch
            )
            observation_single, observation_state_single = self.observation(
                residual[:1].abs(), observation_state_single
            )
            process_batch, process_state_batch = self.process(old_weight.abs(), process_state_batch)
            process_single, process_state_single = self.process(old_weight[:1].abs(), process_state_single)

            torch.testing.assert_close(mask_batch[:1], mask_single)
            torch.testing.assert_close(reference_batch[0][:, :1], reference_single[0])
            torch.testing.assert_close(reference_batch[1][:, :1], reference_single[1])
            torch.testing.assert_close(observation_batch[:1], observation_single)
            torch.testing.assert_close(observation_state_batch[0][:1], observation_state_single[0])
            torch.testing.assert_close(observation_state_batch[1][:1], observation_state_single[1])
            torch.testing.assert_close(process_batch[:1], process_single)
            torch.testing.assert_close(process_state_batch[0][:1], process_state_single[0])
            torch.testing.assert_close(process_state_batch[1][:1], process_state_single[1])

    def test_inactive_recording_keeps_recurrent_state(self):
        microphone = complex_normal(self.generator, (2, 65))
        residual = complex_normal(self.generator, (2, 65))
        old_weight = complex_normal(self.generator, (2, 65))
        active = torch.tensor([True, False])
        reference_initial = self.reference.initial_state(2, device=microphone.device, dtype=torch.float64)
        observation_initial = self.observation.initial_state(2, device=microphone.device, dtype=torch.float64)
        process_initial = self.process.initial_state(2, device=microphone.device, dtype=torch.float64)
        _, reference_next = self.reference(microphone, residual, reference_initial, active=active)
        _, observation_next = self.observation(residual.abs(), observation_initial, active=active)
        _, process_next = self.process(old_weight.abs(), process_initial, active=active)

        for initial, next_state in (
            (reference_initial, reference_next),
            (observation_initial, observation_next),
            (process_initial, process_next),
        ):
            torch.testing.assert_close(next_state[0][..., 1, :] if next_state[0].ndim == 3 else next_state[0][1],
                                       initial[0][..., 1, :] if initial[0].ndim == 3 else initial[0][1])
            torch.testing.assert_close(next_state[1][..., 1, :] if next_state[1].ndim == 3 else next_state[1][1],
                                       initial[1][..., 1, :] if initial[1].ndim == 3 else initial[1][1])


if __name__ == "__main__":
    unittest.main()
