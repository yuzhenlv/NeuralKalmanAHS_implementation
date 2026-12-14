from dataclasses import fields, replace
import unittest

import numpy as np
import torch

from src.audio.torch_stream import TorchStream
from src.debug_processor import FixedBranch, three_frame_audit
from src.models.kalman import Kalman
from src.models.processor import Processor, ProcessorConfig
from src.simulation.torch_loop import simulate_torch


VARIANTS = ("kf", "reference_only", "covariance_only", "full")
INDICES = ("algorithm3_cache", "equation12_current")


class ProcessorTests(unittest.TestCase):
    def setUp(self):
        self.generator = torch.Generator().manual_seed(41)

    def spectra(self, frames=6, batch=2, bins=65):
        return torch.complex(torch.randn(frames, batch, bins, generator=self.generator, dtype=torch.float64),
                             torch.randn(frames, batch, bins, generator=self.generator, dtype=torch.float64))

    def assert_state_close(self, left, right):
        for field in fields(left):
            a, b = getattr(left, field.name), getattr(right, field.name)
            if a is None:
                self.assertIsNone(b)
            elif isinstance(a, tuple):
                for x, y in zip(a, b):
                    torch.testing.assert_close(x, y, atol=1e-12, rtol=1e-12)
            else:
                torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)

    def test_three_frame_oracle_both_indices_and_precisions(self):
        for dtype, tolerance in ((torch.float64, 1e-10), (torch.float32, 1e-5)):
            for index in INDICES:
                report = three_frame_audit(index, dtype)
                self.assertLessEqual(max(report["max_errors"].values()), tolerance, report["max_errors"])
                for m, row in enumerate(report["frames"]):
                    self.assertEqual(row["trace"]["frame_read"], [m])
                    self.assertEqual(row["trace"]["frame_written"], [m+1])
                    for old, new in zip(row["trace"]["recurrent_read"], row["trace"]["recurrent_written"]):
                        for j in (0, 1):
                            np.testing.assert_array_equal(np.asarray(old[j]), m * (j+1))
                            np.testing.assert_array_equal(np.asarray(new[j]), (m+1) * (j+1))

    def test_legacy_kf_matches_numpy_including_variance_caches(self):
        c = ProcessorConfig(variant="kf", traditional_reference="previous_residual")
        model = Processor(c).double()
        state = model.initial_state(2)
        refs = [Kalman(65, c.transition, c.alpha, c.smoothing) for _ in range(2)]
        for y in self.spectra():
            actual, state = model.step(y, state)
            for b, ref in enumerate(refs):
                np.testing.assert_allclose(actual[b].numpy(), ref.step(y[b].numpy()), atol=1e-10)
                for key in ("weight", "variance", "observation", "process", "reference"):
                    np.testing.assert_allclose(getattr(state, key)[b].numpy(), getattr(ref, key), atol=1e-10)

    def test_all_variants_use_correct_sources_and_branches(self):
        y, x = self.spectra(), self.spectra()
        for variant in VARIANTS:
            for index in INDICES:
                model = Processor(ProcessorConfig(variant=variant, reference_index=index)).double()
                state = model.initial_state(2)
                self.assertEqual(model.reference_net is not None, variant in ("reference_only", "full"))
                self.assertEqual(model.observation_net is not None, variant in ("covariance_only", "full"))
                for m in range(4):
                    e, nxt, trace = model.step_with_trace(y[m], state, playback_reference=x[m])
                    if not model.learn_reference:
                        torch.testing.assert_close(trace["reference_used"], x[m])
                    if not model.learn_covariance:
                        c = model.config
                        torch.testing.assert_close(nxt.observation, c.smoothing*state.observation + (1-c.smoothing)*e.abs().square())
                        torch.testing.assert_close(nxt.process, c.smoothing*state.process + (1-c.smoothing)*(1-c.transition**2)*state.weight.abs().square())
                    self.assertTrue(torch.isfinite(e).all())
                    self.assertTrue((nxt.variance >= 0).all())
                    state = nxt

    def test_future_perturbation_preserves_past_outputs_all_modes(self):
        y, x = self.spectra(), self.spectra()
        for variant in VARIANTS:
            for index in INDICES:
                model = Processor(ProcessorConfig(variant=variant, reference_index=index)).double()
                def run(values):
                    state = model.initial_state(2)
                    outputs = []
                    for m, frame in enumerate(values):
                        e, state = model.step(frame, state, playback_reference=x[m])
                        outputs.append(e)
                    return torch.stack(outputs)
                with torch.no_grad():
                    first = run(y)
                    changed = y.clone()
                    changed[3:] += 9 + 7j
                    second = run(changed)
                torch.testing.assert_close(first[:3], second[:3], atol=0, rtol=0)
                self.assertGreater((first[3:] - second[3:]).abs().max().item(), 0)

    def test_batch_reset_and_inactive_state_match_independent_sentences(self):
        y, x = self.spectra(), self.spectra()
        for index in INDICES:
            model = Processor(ProcessorConfig(reference_index=index)).double()
            state, singles = model.initial_state(2), [model.initial_state(1), model.initial_state(1)]
            first_state = model.initial_state(2)
            with torch.no_grad():
                for m in range(5):
                    old = state
                    frame = y[m].clone()
                    active = torch.tensor([True, m < 2])
                    if m >= 2:
                        frame[1] = complex(float("nan"), 0)
                    e, state = model.step(frame, state, active=active)
                    for b in range(2):
                        if active[b]:
                            single_e, singles[b] = model.step(y[m, b:b+1], singles[b])
                            torch.testing.assert_close(e[b:b+1], single_e, atol=1e-12, rtol=1e-12)
                        else:
                            torch.testing.assert_close(e[b], torch.zeros_like(e[b]))
                        torch.testing.assert_close(state.weight[b:b+1], singles[b].weight, atol=1e-12, rtol=1e-12)
                        torch.testing.assert_close(state.variance[b:b+1], singles[b].variance, atol=1e-12, rtol=1e-12)
                    if m >= 2:
                        for field in fields(state):
                            a, b = getattr(old, field.name), getattr(state, field.name)
                            if isinstance(a, tuple):
                                for aa, bb in zip(a, b):
                                    torch.testing.assert_close(aa.select(1 if aa.ndim == 3 else 0, 1), bb.select(1 if bb.ndim == 3 else 0, 1), atol=0, rtol=0)
                            elif a is not None:
                                torch.testing.assert_close(a[1], b[1], atol=0, rtol=0)
            self.assert_state_close(first_state, model.initial_state(2))
            self.assertEqual(first_state.frame.tolist(), [0, 0])

    def test_playback_reference_gain_delay_and_first_three_frames(self):
        for delay in (8, 11):
            hop, gain = 8, 1.7
            target = torch.randn(2, 41, generator=self.generator, dtype=torch.float64)
            records = []
            def capture(y, *, playback_reference, active):
                records.append((playback_reference.clone(), active.clone()))
                return y
            result = simulate_torch(target, [0.2, -0.1], delay, gain, hop, capture,
                                    lengths=[41, 19], step_with_context=True)
            expected_x = torch.zeros_like(result.playback)
            expected_x[:, delay:] = gain * result.output[:, :expected_x.shape[1]-delay]
            torch.testing.assert_close(result.playback, expected_x, atol=1e-12, rtol=1e-12)
            analyser = TorchStream(hop)
            state = analyser.initial_state(2, device=target.device, dtype=target.dtype)
            for m, (spectrum, active) in enumerate(records):
                expected, state = analyser.analyse(expected_x[:, m*hop:(m+1)*hop], state)
                torch.testing.assert_close(spectrum, expected, atol=1e-12, rtol=1e-12)
                self.assertEqual(active[1].item(), m < 4)
            self.assertGreater(len(records), 3)

    def test_closed_loop_all_variants_and_full_gradients(self):
        target = 0.05 * torch.randn(2, 91, generator=self.generator, dtype=torch.float64)
        for variant in VARIANTS:
            model = Processor(ProcessorConfig(variant=variant, bins=9)).double()
            state = model.initial_state(2)
            def process(y, **context):
                nonlocal state
                e, state = model.step(y, state, **context)
                return e
            result = simulate_torch(target, [0.2, -0.1], 11, 1.5, 8, process,
                                    lengths=[91, 59], step_with_context=True)
            self.assertTrue(torch.isfinite(result.output).all())
            self.assertEqual(state.frame.tolist(), [13, 9])
            if variant == "full":
                result.output[:, 8:67].square().mean().backward()
                for branch in (model.reference_net, model.observation_net, model.process_net):
                    gradients = [p.grad for p in branch.parameters()]
                    self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
                    self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0)

    def test_configuration_and_input_guards(self):
        config = ProcessorConfig.from_json("configs/processor.json")
        self.assertEqual(ProcessorConfig(**config.to_dict()), config)
        for kwargs in (dict(variant="bad"), dict(denominator_floor=0), dict(smoothing=2),
                       dict(spectrum_normalization="log"), dict(spectrum_scale=0)):
            with self.assertRaises(ValueError):
                ProcessorConfig(**kwargs)
        model = Processor(replace(config, variant="kf")).double()
        state = model.initial_state(2)
        with self.assertRaises(ValueError):
            model.step(self.spectra()[0], state)
        with self.assertRaises(ValueError):
            model.step(self.spectra()[0].to(torch.complex64), state)
        with self.assertRaises(ValueError):
            shared = FixedBranch(0.3)
            Processor(config, observation_net=shared, process_net=shared)

    def test_float32_backpropagates_through_prior_frames_both_indices(self):
        for index in INDICES:
            model = Processor(ProcessorConfig(reference_index=index))
            y = self.spectra().to(torch.complex64).requires_grad_()
            state = model.initial_state(2)
            for frame in y:
                e, state = model.step(frame, state)
            e.abs().square().mean().backward()
            self.assertTrue(torch.isfinite(y.grad).all())
            self.assertGreater(y.grad[0].abs().max().item(), 0)
            for branch in (model.reference_net, model.observation_net, model.process_net):
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in branch.parameters()))
                self.assertGreater(sum(p.grad.abs().sum().item() for p in branch.parameters()), 0)

    def test_seed_is_reproducible_and_scale_factors_are_explicit(self):
        before = torch.get_rng_state().clone()
        a = Processor(ProcessorConfig())
        b = Processor(ProcessorConfig())
        torch.testing.assert_close(before, torch.get_rng_state(), atol=0, rtol=0)
        for x, y in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
        scaled = Processor(ProcessorConfig(observation_scale=2, process_scale=3),
                           observation_net=FixedBranch(0.3), process_net=FixedBranch(0.02)).double()
        _, state = scaled.step(self.spectra()[0], scaled.initial_state(2))
        torch.testing.assert_close(state.observation, torch.full_like(state.observation, 0.6))
        torch.testing.assert_close(state.process, torch.full_like(state.process, 0.06))

    def test_global_spectrum_scale_preserves_physical_kalman_output(self):
        scale = 7.0
        raw_config = ProcessorConfig(variant="kf", traditional_reference="aligned_playback")
        normalized_config = replace(raw_config, spectrum_normalization="global", spectrum_scale=scale)
        raw_model, normalized_model = Processor(raw_config).double(), Processor(normalized_config).double()
        normalized_model.load_state_dict(raw_model.state_dict())
        raw_state, normalized_state = raw_model.initial_state(2), normalized_model.initial_state(2)
        y, x = self.spectra(), self.spectra()
        for frame in range(y.shape[0]):
            raw_e, raw_state = raw_model.step(y[frame], raw_state, playback_reference=x[frame])
            normalized_e, normalized_state = normalized_model.step(
                y[frame], normalized_state, playback_reference=x[frame])
            torch.testing.assert_close(normalized_e, raw_e, atol=1e-10, rtol=1e-10)
            for name in ("weight", "variance", "process"):
                torch.testing.assert_close(getattr(normalized_state, name), getattr(raw_state, name),
                                           atol=1e-10, rtol=1e-10)
            for name in ("reference", "previous_residual"):
                torch.testing.assert_close(getattr(normalized_state, name)*scale, getattr(raw_state, name),
                                           atol=1e-10, rtol=1e-10)
            torch.testing.assert_close(normalized_state.observation*scale**2, raw_state.observation,
                                       atol=1e-10, rtol=1e-10)


if __name__ == "__main__":
    unittest.main()
