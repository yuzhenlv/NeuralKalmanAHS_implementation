import io
import json
import unittest
from dataclasses import replace

import torch

from main import (DetectorConfig, HowlingDetected, MicrophoneDetector, minimum_training_samples,
                  prefix_terms, train_epoch, validate)
from src.data.manifest import Scene
from src.models.processor import Processor, ProcessorConfig
from src.training import objective, run_batch


class FormalTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.config = ProcessorConfig(bins=9, reference_hidden=5, covariance_hidden=4, seed=42)
        self.model = Processor(self.config).double()
        self.scene = Scene("first", torch.linspace(-.06, .07, 183, dtype=torch.float64),
                           torch.tensor([.12], dtype=torch.float64), 17, 1.3, 64)

    @staticmethod
    def oscillation(amplitudes):
        # Exact zeros every eight samples prevent the old 100-sample rule firing.
        cycle = torch.sin(torch.arange(16, dtype=torch.float64)*torch.pi/8)
        cycle[::8] = 0
        return torch.cat([a*cycle.repeat(20) for a in amplitudes])

    def test_energy_growth_detects_zero_crossings_independent_of_chunk_boundaries(self):
        signal = self.oscillation([.5, 1., 2., 4.])
        for chunk in (1, 64, 73, len(signal)):
            detector = MicrophoneDetector()
            with self.subTest(chunk=chunk), self.assertRaises(HowlingDetected) as caught:
                for start in range(0, len(signal), chunk):
                    detector(start, signal[None, start:start+chunk])
            event = caught.exception
            self.assertEqual((event.reason, event.sample), ("energy_growth", 1279))
            self.assertEqual(event.metrics["growth_steps"], 3)
            self.assertAlmostEqual(event.metrics["rms"], 4/2**.5)

    def test_energy_requires_sustained_growth_and_level_floor(self):
        for amplitudes in ([4.]*6, [8., 4., 2., 1.], [1., 2., 4., 2., 4., 8.],
                           [.01, .02, .04, .08], [0., 0., 0., 0.]):
            detector = MicrophoneDetector()
            signal = self.oscillation(amplitudes)
            for start in range(0, len(signal), 73):
                detector(start, signal[None, start:start+73])

    def test_detector_reports_first_event_and_observes_only_completed_windows(self):
        signal = self.oscillation([.5, 1., 2., 4.])
        detector = MicrophoneDetector()
        detector(0, signal[None, :-1])
        with self.assertRaises(HowlingDetected) as caught:
            detector(len(signal)-1, signal[None, -1:])
        self.assertEqual(caught.exception.sample, 1279)
        # Both rules fire in one callback; report the earliest sample.
        signal[:100] = 2
        with self.assertRaises(HowlingDetected) as caught:
            MicrophoneDetector()(0, signal[None])
        self.assertEqual((caught.exception.reason, caught.exception.sample), ("amplitude", 99))

    def test_detector_configuration_and_stream_guards(self):
        for kwargs in (dict(window_ms=0), dict(growth_db=float("nan")),
                       dict(growth_steps=0), dict(growth_steps=1.5), dict(min_rms=-1)):
            with self.assertRaises(ValueError):
                DetectorConfig(**kwargs)
        with self.assertRaises(ValueError):
            MicrophoneDetector()(1, torch.zeros(1, 8))
        with self.assertRaises(FloatingPointError):
            MicrophoneDetector()(0, torch.tensor([[float("nan")]]))

    def test_minimum_length_tracks_nonzero_branch_dependencies(self):
        for config in (replace(self.config, variant="kf"), replace(self.config, transition=0)):
            with self.assertRaisesRegex(ValueError, "no trainable influence"):
                minimum_training_samples(config, 8, 17)
        generator = torch.Generator().manual_seed(97)
        signal = .1*torch.randn(256, generator=generator, dtype=torch.float64)
        configs = [replace(self.config, variant=variant, reference_index=index)
                   for variant in ("full", "reference_only", "covariance_only")
                   for index in ("algorithm3_cache", "equation12_current")]
        configs += [replace(self.config, variant="reference_only", initial_weight_real=.2),
                    replace(self.config, variant="reference_only", initial_reference_real=.1),
                    replace(self.config, variant="covariance_only", traditional_reference="previous_residual")]
        for config in configs:
            for delay in (8, 11, 17):
                with self.subTest(variant=config.variant, index=config.reference_index, delay=delay,
                                  reference=config.traditional_reference, weight=config.initial_weight_real):
                    model = Processor(config).double()
                    minimum = minimum_training_samples(config, 8, delay)
                    all_reached = []
                    for length in (minimum-8, minimum):
                        scene = replace(self.scene, target=signal[:length], delay=delay)
                        if length < 16:
                            with self.assertRaisesRegex(ValueError, "complete target window"):
                                run_batch(model, [scene], 8, diagnostics=False)
                            all_reached.append(False)
                            continue
                        n, c, _, _ = run_batch(model, [scene], 8, diagnostics=False)
                        model.zero_grad(set_to_none=True)
                        (n/c).backward()
                        norms = []
                        for branch in (model.reference_net, model.observation_net, model.process_net):
                            if branch is not None:
                                norms.append(sum(p.grad.abs().sum().item() for p in branch.parameters()
                                                 if p.grad is not None))
                                self.assertTrue(all(torch.isfinite(p.grad).all() for p in branch.parameters()
                                                    if p.grad is not None))
                        # WOLA's mathematically silent startup can leave FFT
                        # roundoff, which must not count as usable excitation.
                        all_reached.append(all(norm > 1e-14 for norm in norms))
                    self.assertEqual(all_reached, [False, True])

    def test_short_prefixes_skip_before_backward_and_log_dependency_limit(self):
        model = Processor(ProcessorConfig(reference_hidden=5, covariance_hidden=4)).double()
        for onset, retained in ((29, 128), (93, 192)):
            target = torch.zeros(400, dtype=torch.float64)
            target[onset:] = 2
            scene = replace(self.scene, target=target, feedback_ir=torch.zeros(1, dtype=torch.float64),
                            delay=64, sample_rate=16000)
            self.assertEqual(prefix_terms(model, scene, 64, "prefix"), (None, 0, retained, onset+99))
        short = replace(self.scene, target=self.scene.target[:16])
        for policy in ("prefix", "full"):
            self.assertEqual(prefix_terms(self.model, short, 8, policy), (None, 0, 16, None))
        scenes = [short, self.scene]
        class Scenes:
            def load_scene(self, entry, **kwargs):
                return scenes[entry["index"]]
        entries = [dict(id=s.id, index=i, target_samples=len(s.target)) for i, s in enumerate(scenes)]
        log = io.StringIO()
        cfg = dict(device="cpu", hop=8, batch_size=2, training_policy="full")
        step, metrics = train_epoch(self.model, torch.optim.Adam(self.model.parameters()),
                                   Scenes(), entries, cfg, 0, log, {})
        self.assertEqual((step, metrics["skipped_sentences"]), (1, 1))
        row = json.loads(log.getvalue())["entries"][0]
        self.assertEqual((row["minimum_training_samples"], row["used_samples"]), (32, 0))
        self.assertEqual(row["skip_reason"], "insufficient_dependency_frames")
        log = io.StringIO()
        with self.assertRaisesRegex(RuntimeError, "dependency-eligible"):
            train_epoch(self.model, torch.optim.Adam(self.model.parameters()), Scenes(), entries[:1],
                        cfg, 0, log, {})
        self.assertEqual(json.loads(log.getvalue())["step"], 0)

    def test_energy_trigger_integrates_with_prefix_replay_and_validation(self):
        model = Processor(ProcessorConfig(reference_hidden=5, covariance_hidden=4)).double()
        scene = replace(self.scene, target=self.oscillation([.5, 1., 2., 4., 8.]),
                        feedback_ir=torch.zeros(1, dtype=torch.float64), delay=64, sample_rate=16000)
        event = {}
        n, c, length, sample = prefix_terms(model, scene, 64, "prefix", event_details=event)
        self.assertEqual((length, sample, event["reason"]), (1216, 1279, "energy_growth"))
        ref, count, _, _ = run_batch(model, [replace(scene, target=scene.target[:length])], 64, diagnostics=False)
        torch.testing.assert_close(n, ref)
        self.assertEqual(c, count)
        class Scenes:
            def load_scene(self, entry, **kwargs):
                return scene
        log = io.StringIO()
        result = validate(model, Scenes(), [scene], dict(hop=64, device="cpu"), log)
        self.assertEqual(result["failure_rate"], 1)
        self.assertEqual(json.loads(log.getvalue())["trigger_reason"], "energy_growth")
        # The same configurable rule is used by training and validation, and
        # its reason is available in the training log as well.
        log = io.StringIO()
        entry = dict(id=scene.id, target_samples=len(scene.target))
        cfg = dict(hop=64, device="cpu", batch_size=1, training_policy="prefix",
                   detector=dict(window_ms=20., growth_db=1., growth_steps=1, min_rms=.1))
        train_epoch(model, torch.optim.Adam(model.parameters()), Scenes(), [entry], cfg, 0, log, {})
        row = json.loads(log.getvalue())["entries"][0]
        self.assertEqual((row["trigger_sample"], row["trigger"]["reason"]), (639, "energy_growth"))
        log = io.StringIO()
        validate(model, Scenes(), [entry], cfg, log)
        self.assertEqual(json.loads(log.getvalue())["trigger_sample"], 639)
        # Full-sentence baseline is still explicit and has no prefix detector.
        _, _, length, event = prefix_terms(model, scene, 64, "full")
        self.assertEqual((length, event), (len(scene.target), None))

    def test_detector_crosses_hop_boundary_and_resets_at_equality(self):
        monitor = MicrophoneDetector()
        monitor(0, torch.full((1, 64), 2.))
        monitor(64, torch.tensor([[1., -2., 2.]]))
        monitor(67, torch.full((1, 64), -2.))
        with self.assertRaises(HowlingDetected) as caught:
            monitor(131, torch.full((1, 64), 2.))
        self.assertEqual(caught.exception.sample, 164)

    def test_triggered_prefix_replays_causal_target_and_short_prefix_is_skipped(self):
        target = torch.zeros(300, dtype=torch.float64)
        target[128:] = 2
        s = replace(self.scene, target=target, feedback_ir=self.scene.feedback_ir*0)
        n, c, length, event = prefix_terms(self.model, s, 8, "prefix")
        self.assertEqual((length, event), (224, 227))
        ref, count, _, _ = run_batch(self.model, [replace(s, target=target[:224])], 8, diagnostics=False)
        torch.testing.assert_close(n, ref)
        self.assertEqual(c, count)
        # At the production hop the first possible event leaves only one complete hop.
        model = Processor(ProcessorConfig(bins=65, reference_hidden=4, covariance_hidden=4)).double()
        self.assertEqual(prefix_terms(model, replace(s, delay=64, target=target*0+2), 64, "prefix"),
                         (None, 0, 64, 99))

    def test_batch_update_is_weighted_by_valid_points_with_mixed_external_conditions(self):
        scenes = [self.scene, replace(self.scene, id="second", gain=.8, delay=19, target=self.scene.target[:-19])]
        class Scenes:
            def load_scene(self, entry, **kwargs):
                return scenes[entry["index"]]
        entries = [dict(id=s.id, index=i, target_samples=len(s.target)) for i,s in enumerate(scenes)]
        other = Processor(self.config).double()
        left = torch.optim.Adam(self.model.parameters(), lr=.001)
        right = torch.optim.Adam(other.parameters(), lr=.001)
        cfg = dict(device="cpu", hop=8, batch_size=2, training_policy="prefix")
        step, metrics = train_epoch(self.model, left, Scenes(), entries, cfg, 0, io.StringIO(), {})
        loss, _ = objective(other, scenes, 8, diagnostics=False)
        loss.backward()
        right.step()
        self.assertEqual(step, 1)
        self.assertAlmostEqual(metrics["loss"], loss.item())
        for a, b in zip(self.model.parameters(), other.parameters()):
            torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-10)

    def test_validation_counts_failed_sentences_and_excludes_observation_from_loss(self):
        clean = self.scene
        loud = replace(clean, id="failed", target=clean.target*0+2, feedback_ir=clean.feedback_ir*0)
        class Scenes:
            def load_scene(self, entry, **kwargs):
                return entry
        log = io.StringIO()
        metrics = validate(self.model, Scenes(), [loud, clean], dict(hop=8, device="cpu"), log)
        n, c, _, _ = run_batch(self.model, [clean], 8, diagnostics=False)
        self.assertEqual(metrics["failed"], 1)
        self.assertEqual(metrics["successful_points"], c)
        self.assertAlmostEqual(metrics["loss"], n.item()/c)
        self.assertEqual(json.loads(log.getvalue().splitlines()[0])["trigger_sample"], 99)
