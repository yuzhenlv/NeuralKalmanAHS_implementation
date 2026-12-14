from dataclasses import replace
import json
from pathlib import Path
import random
import tempfile
import unittest
import wave

import numpy as np
import torch

from src.data.make_smoke import make_smoke
from src.data.manifest import Manifest, Scene, SPEAKER_DISJOINT, STRATIFIED, load_signal
from src.data.synthesize import convert_ir, split_speakers, stratify_utterances
from src.models.processor import Processor, ProcessorConfig
from src.simulation.torch_loop import simulate_torch
from src.train import save_checkpoint, restore_checkpoint
from src.training import (target_spectra, full_window_mask, magnitude_terms, objective,
                          run_batch, branch_gradients, feedback_gradient_check)


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.path = make_smoke(self.folder/"fixture", samples=1600, delay=64)

    def write(self, doc):
        self.path.write_text(json.dumps(doc), encoding="utf-8")

    def test_full_near_convolution_and_explicit_scales(self):
        doc = json.loads(self.path.read_text())
        doc["entries"][0].update(dry_scale=0.5, near_scale=2.0, feedback_scale=0.25)
        self.write(doc)
        manifest = Manifest(self.path)
        first = manifest.scenes("train", dtype=torch.float64)[0]
        dry = np.load(self.path.parent/"0-dry.npy").astype(float)
        near = np.load(self.path.parent/"0-near_rir.npy").astype(float)
        expected = np.convolve(0.5*dry, 2*near, mode="full")
        np.testing.assert_allclose(first.target.numpy(), expected, atol=1e-14)
        self.assertEqual(first.target.numel(), len(dry)+len(near)-1)
        np.testing.assert_array_equal(first.feedback_ir.numpy(), np.load(self.path.parent/"0-feedback_rir.npy")*0.25)

    def test_split_speaker_room_and_content_leakage_rejected(self):
        original = json.loads(self.path.read_text())
        for field in ("speaker_id", "room_id", "dry"):
            doc = json.loads(json.dumps(original))
            doc["entries"][2][field] = doc["entries"][0][field]
            self.write(doc)
            with self.assertRaisesRegex(ValueError, "leakage"):
                Manifest(self.path)

    def test_stratified_policy_allows_only_speaker_overlap(self):
        doc = json.loads(self.path.read_text())
        doc.update(scope="real_data", speech_split_policy=STRATIFIED)
        for e in doc["entries"]:
            e.update(speaker_id="shared", utterance_id=e["dry"]["id"], source_sha256=e["dry"]["sha256"])
        self.write(doc)
        Manifest(self.path)
        for field in ("utterance_id", "source_sha256", "dry", "room_id"):
            with self.subTest(field=field):
                saved = doc["entries"][2][field]
                doc["entries"][2][field] = doc["entries"][0][field]
                self.write(doc)
                with self.assertRaisesRegex(ValueError, "leakage"):
                    Manifest(self.path)
                doc["entries"][2][field] = saved

    def test_speaker_disjoint_policy_rejects_speaker_overlap(self):
        doc = json.loads(self.path.read_text())
        doc.update(scope="real_data", speech_split_policy=SPEAKER_DISJOINT)
        for i, entry in enumerate(doc["entries"]):
            entry.update(speaker_id=f"speaker-{entry['split']}", utterance_id=entry["id"],
                         source_sha256=f"{i+1:064x}")
        self.write(doc)
        Manifest(self.path)
        doc["entries"][2]["speaker_id"] = doc["entries"][0]["speaker_id"]
        self.write(doc)
        with self.assertRaisesRegex(ValueError, "Split leakage: speaker_id"):
            Manifest(self.path)

    def test_stratified_allocation_is_replayable_and_covers_each_speaker(self):
        def samples():
            return [dict(id=f"{s}-{i}", speaker_id=s, split="train", sha256=f"raw-{s}-{i}",
                         dry={"sha256": f"crop-{s}-{i}"}) for s in ("a", "b") for i in range(26)]
        a, b = samples(), samples()[::-1]
        stratify_utterances(a, 42)
        stratify_utterances(b, 42)
        self.assertEqual(a, b[::-1])
        for s in ("a", "b"):
            group = [r for r in a if r["speaker_id"] == s]
            self.assertEqual({r["split"] for r in group}, {"train", "test", "validation"})
            self.assertEqual(sum(r["split"] == "train" for r in group), 21)
        self.assertEqual(sum(r["split"] == "test" for r in a), 5)
        self.assertEqual(sum(r["split"] == "validation" for r in a), 5)

    def test_speaker_disjoint_allocation_is_deterministic_and_grouped(self):
        def samples():
            return [dict(id=f"{s}-{i}", speaker_id=f"S{s:04}", split="train",
                         dry={"sha256": f"crop-{s}-{i}"})
                    for s in range(14) for i in range(2 + s % 4)]
        first, second = samples(), samples()[::-1]
        split_speakers(first, 42)
        split_speakers(second, 42)
        owners = {r["speaker_id"]: r["split"] for r in first}
        self.assertEqual(owners, {r["speaker_id"]: r["split"] for r in second})
        self.assertEqual({sum(split == owner for owner in owners.values())
                          for split in ("train", "validation", "test")}, {2, 10})
        for speaker in owners:
            self.assertEqual({r["split"] for r in first if r["speaker_id"] == speaker},
                             {owners[speaker]})

    def test_rir_length_tracks_rt60_and_retains_late_reflection(self):
        raw = np.zeros(48000)
        raw[480] = 1.0
        raw[15000] = 0.5
        converted, qc = convert_ir(raw, 0.2)
        self.assertEqual(qc["retained_samples"], 19680)
        self.assertEqual(converted.size, (qc["retained_samples"] + 2)//3)
        self.assertGreater(qc["tail_after_rt60_seconds"], 0.199)
        self.assertGreater(np.max(np.abs(converted[4997:5004])), 0.1)

    def test_hash_sample_rate_license_and_duplicate_ids_rejected(self):
        original = json.loads(self.path.read_text())
        for field, value in (("sha256", "0"*64), ("sample_rate", 8000), ("license", "")):
            doc = json.loads(json.dumps(original))
            doc["entries"][0]["dry"][field] = value
            self.write(doc)
            with self.assertRaises(ValueError):
                Manifest(self.path)
        original["entries"][1]["id"] = original["entries"][0]["id"]
        self.write(original)
        with self.assertRaises(ValueError):
            Manifest(self.path)

    def test_generator_repeatability_and_pcm16_loading(self):
        other = make_smoke(self.folder/"repeat", samples=1600, delay=64)
        self.assertEqual(self.path.read_bytes(), other.read_bytes())
        path = self.folder/"mono.wav"
        samples = np.array([-32768, -123, 0, 1000, 32767], dtype="<i2")
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(samples.tobytes())
        np.testing.assert_array_equal(load_signal(path, 16000), samples.astype(float)/32768)
        with self.assertRaises(ValueError):
            load_signal(path, 8000)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.config = ProcessorConfig(bins=9, reference_hidden=6, covariance_hidden=5, seed=37)
        generator = torch.Generator().manual_seed(13)
        self.scenes = [Scene(f"test-{i}", torch.randn(n, generator=generator, dtype=torch.float64)*0.04,
                             torch.tensor([.3, -.05, .02], dtype=torch.float64), 11, 1.5, 16000)
                       for i, n in enumerate((193, 149))]

    def test_first_three_target_frames_and_loss_mask(self):
        target = torch.arange(42, dtype=torch.float64).reshape(2, 21)
        lengths = torch.tensor([21, 11])
        actual = target_spectra(target, lengths, 8, 4)
        padded = torch.nn.functional.pad(target[0], (8, 11))
        window = torch.hann_window(16, periodic=True, dtype=torch.float64).sqrt()
        for m in range(3):
            expected = torch.fft.rfft(padded[m*8:m*8+16]*window)
            torch.testing.assert_close(actual[0, m], expected, atol=1e-12, rtol=1e-12)
        self.assertEqual(full_window_mask(lengths, 4, 8).tolist(),
                         [[False, True, False, False], [False, False, False, False]])
        E = actual.clone()
        E[0, 1] *= 1.5
        total, count = magnitude_terms(E, actual, lengths, 8)
        self.assertEqual(count, 9)
        torch.testing.assert_close(total, actual[0, 1].abs().sum()*0.5)

    def test_loss_excludes_nan_padding_and_flush_and_has_no_empty_division(self):
        target = torch.ones(2, 5, 9, dtype=torch.complex128)
        E = torch.full_like(target, complex(float("nan"), 0))
        valid = full_window_mask(torch.tensor([25, 16]), 5, 8)
        E[valid] = 2
        total, count = magnitude_terms(E, target, torch.tensor([25, 16]), 8)
        self.assertEqual(count, 27)
        self.assertEqual(total.item()/count, 1)
        with self.assertRaises(ValueError):
            magnitude_terms(E, target, torch.tensor([7, 8]), 8)

    def test_batched_loss_and_gradients_match_weighted_independent_sentences(self):
        batched, independent = Processor(self.config).double(), Processor(self.config).double()
        loss, _ = objective(batched, self.scenes, 8)
        loss.backward()
        totals, count = [], 0
        for scene in self.scenes:
            total, size, _, _ = run_batch(independent, [scene], 8, diagnostics=False)
            totals.append(total)
            count += size
        reference = sum(totals)/count
        reference.backward()
        torch.testing.assert_close(loss, reference, atol=1e-12, rtol=1e-12)
        for a, b in zip(batched.parameters(), independent.parameters()):
            torch.testing.assert_close(a.grad, b.grad, atol=1e-11, rtol=1e-9)

    def test_mixed_gain_delay_groups_use_all_examples(self):
        scenes = [self.scenes[0], replace(self.scenes[1], delay=17, gain=2)]
        model = Processor(self.config).double()
        loss, reports = objective(model, scenes, 8)
        self.assertEqual(len(reports), 2)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(value > 0 for value in branch_gradients(model).values()))

    def test_no_valid_window_in_one_batch_member_is_rejected_early(self):
        model = Processor(self.config).double()
        short = replace(self.scenes[1], target=self.scenes[1].target[:7])
        with self.assertRaisesRegex(ValueError, "Each sentence"):
            run_batch(model, [self.scenes[0], short], 8)

    def test_physical_feedback_gradient_matches_finite_difference(self):
        report = feedback_gradient_check()
        self.assertLess(report["feedback_on"]["relative_error"], 1e-3)
        self.assertEqual(report["feedback_off"]["autograd"], 0)

    def test_playback_intervention_has_only_delayed_acoustic_effect(self):
        target = torch.zeros(1, 64, dtype=torch.float64)
        perturbation = torch.zeros_like(target)
        perturbation[0, 3] = 1
        result = simulate_torch(target, [.3, -.1], 11, 2., 8, lambda y: y,
                                playback_perturbation=perturbation)
        self.assertEqual(result.output[0, 3].item(), 0)
        self.assertAlmostEqual(result.playback[0, 14].item(), 2.)
        self.assertAlmostEqual(result.feedback[0, 14].item(), .6)
        self.assertAlmostEqual(result.feedback[0, 15].item(), -.2)
        self.assertAlmostEqual(result.output[0, 22].item(), .6)
        self.assertLess(result.output[0, :22].abs().max().item(), 1e-12)

    def test_nan_padding_does_not_contaminate_audio_or_spectra(self):
        target = torch.randn(2, 35, dtype=torch.float64)
        target[1, 19:] = float("nan")
        result = simulate_torch(target, [0.], 11, 1.5, 8, lambda y: y, lengths=[35, 19])
        self.assertTrue(torch.isfinite(result.output).all())
        torch.testing.assert_close(result.output[1, 8:27], target[1, :19], atol=1e-12, rtol=1e-12)
        with self.assertRaises(TypeError):
            simulate_torch(target, [0.], 11, 1.5, 8, lambda y: y, lengths=[35.0, 19.5])

    def test_checkpoint_restores_exact_next_update_and_rejects_changed_manifest(self):
        model = Processor(self.config).double()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        def update(m, opt):
            opt.zero_grad(set_to_none=True)
            loss, _ = objective(m, self.scenes, 8, diagnostics=False)
            loss.backward()
            opt.step()
        update(model, optimizer)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"model.pt"
            save_checkpoint(path, model, optimizer, 1, "fixture-hash", {"steps": 2}, [s.id for s in self.scenes])
            expected_rng = (torch.rand(3), np.random.rand(3), random.random())
            clone = Processor(self.config).double()
            clone_optimizer = torch.optim.Adam(clone.parameters(), lr=0.1)
            step = restore_checkpoint(path, clone, clone_optimizer, "fixture-hash", {"steps": 3}, [s.id for s in self.scenes])
            self.assertEqual(step, 1)
            torch.testing.assert_close(torch.rand(3), expected_rng[0], atol=0, rtol=0)
            np.testing.assert_array_equal(np.random.rand(3), expected_rng[1])
            self.assertEqual(random.random(), expected_rng[2])
            update(model, optimizer)
            update(clone, clone_optimizer)
            for a, b in zip(model.parameters(), clone.parameters()):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            with self.assertRaises(ValueError):
                restore_checkpoint(path, clone, clone_optimizer, "changed", {"steps": 3}, [s.id for s in self.scenes])
            save_checkpoint(path, model, optimizer, 2, "fixture-hash", {"steps": 3},
                            [s.id for s in self.scenes], resumable=False)
            with self.assertRaisesRegex(ValueError, "failure diagnostic"):
                restore_checkpoint(path, clone, clone_optimizer, "fixture-hash", {"steps": 3}, [s.id for s in self.scenes])


if __name__ == "__main__":
    unittest.main()
