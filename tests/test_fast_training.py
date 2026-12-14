import copy
import io
import json
import unittest
from dataclasses import replace

import torch

from main import (DetectorConfig, HowlingDetected, MicrophoneDetector,
                  minimum_training_samples, prefix_terms, train_epoch, validate)
from src.data.manifest import Scene
from src.fast_training import DeviceDetector, run_parallel
from src.models.processor import Processor, ProcessorConfig
from src.training import magnitude_terms, run_batch, target_spectra


class ParallelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        self.model = Processor(ProcessorConfig(bins=9, reference_hidden=5, covariance_hidden=4)).double()
        generator = torch.Generator().manual_seed(91)
        self.scenes = [Scene(str(i), torch.randn(n, generator=generator, dtype=torch.float64)*.06,
                      torch.tensor([.1, -.03, .01][:i+1], dtype=torch.float64), d, g, 64)
                      for i, (n, d, g) in enumerate(((153, 8, 1.2), (109, 17, 2.), (191, 23, .9)))]

    def test_device_detector_matches_reference_boundaries(self):
        generator = torch.Generator().manual_seed(44)
        cycle = torch.sin(torch.arange(16, dtype=torch.float64)*torch.pi/8)
        cycle[::8] = 0
        growth = torch.cat([a*cycle.repeat(20) for a in (.5, 1., 2., 4., 8.)])
        amplitude = torch.zeros_like(growth)
        amplitude[93:240] = 2
        noise = torch.randn(len(growth), generator=generator, dtype=torch.float64)*.03
        signals = torch.stack((growth, amplitude, noise))
        lengths = torch.tensor([len(growth), len(growth)-17, len(growth)-41])
        for width in (1, 64, 73, 321, len(growth)):
            detector = DeviceDetector(3, 16000, DetectorConfig(), device='cpu')
            for start in range(0, signals.shape[1], width):
                detector.observe(start, signals[:, start:start+width], lengths)
            events = detector.records()
            for i in range(3):
                reference = MicrophoneDetector()
                expected = None
                try:
                    for start in range(0, int(lengths[i]), width):
                        reference(start, signals[i:i+1, start:min(start+width, int(lengths[i]))])
                except HowlingDetected as exc:
                    expected = exc
                if expected is None:
                    self.assertIsNone(events[i])
                else:
                    self.assertEqual((events[i]['sample'], events[i]['reason']), (expected.sample, expected.reason))
                    for key, value in expected.metrics.items():
                        self.assertAlmostEqual(events[i]['metrics'][key], value, places=11)

    def compare_batch(self, model, scenes, policy, detector=DetectorConfig()):
        reference_model = copy.deepcopy(model)
        minima = [minimum_training_samples(model.config, 8, s.delay) for s in scenes]
        result = run_parallel(model, scenes, 8, minimum=minima,
                              detector_config=detector if policy == 'prefix' else None, trace=True)
        expected = []
        for i, scene in enumerate(scenes):
            details = {}
            n, count, length, event = prefix_terms(reference_model, scene, 8, policy,
                                                  detector_config=detector, event_details=details)
            self.assertEqual((result.counts[i], result.retained[i]), (count, length))
            self.assertEqual(result.events[i]['sample'] if result.events[i] else None, event)
            if count:
                torch.testing.assert_close(result.numerators[i], n, rtol=1e-9, atol=1e-11)
                expected.append(n)
            # Compare first three complete state-read/write traces to the serial path.
            rows = []
            original = reference_model.step_with_trace
            def capture(*args, **kwargs):
                out = original(*args, **kwargs)
                if len(rows) < 3:
                    rows.append({k: v.detach().clone() for k,v in out[2].items() if isinstance(v, torch.Tensor)})
                return out
            reference_model.step_with_trace = capture
            run_batch(reference_model, [scene], 8, diagnostics=False)
            reference_model.step_with_trace = original
            for actual, ref in zip(result.first_three, rows):
                for key in ref:
                    torch.testing.assert_close(actual[key][i:i+1], ref[key], rtol=1e-10, atol=1e-12)
        if expected:
            (sum(expected)/sum(result.counts)).backward()
            (result.numerators.sum()/sum(result.counts)).backward()
            for a, b in zip(model.parameters(), reference_model.parameters()):
                torch.testing.assert_close(a.grad, b.grad, rtol=2e-8, atol=1e-11)
        return result

    def test_heterogeneous_batch_loss_gradients_and_first_three(self):
        for index in ('algorithm3_cache', 'equation12_current'):
            for variant in ('full', 'reference_only', 'covariance_only'):
                with self.subTest(index=index, variant=variant):
                    model = Processor(replace(self.model.config, reference_index=index, variant=variant)).double()
                    self.compare_batch(model, self.scenes, 'full')

    def test_triggered_prefix_no_replay_matches_gradients(self):
        target = torch.zeros(260, dtype=torch.float64)
        target[35:] = 2
        trigger = replace(self.scenes[0], target=target, feedback_ir=torch.zeros(1, dtype=torch.float64))
        # Very high energy floor isolates amplitude run crossing many hop boundaries.
        result = self.compare_batch(self.model, [trigger, self.scenes[1]], 'prefix', DetectorConfig(min_rms=100))
        self.assertEqual(result.events[0]['sample'], 134)
        self.assertEqual(result.retained[0], 128)

    def test_tail_trigger_cannot_extend_target_loss(self):
        # First return starts after the entire target. Its trigger must still
        # be observed, but only complete windows inside the target have labels.
        scene = replace(self.scenes[0], target=torch.full((135,), .5, dtype=torch.float64),
                        feedback_ir=torch.ones(1, dtype=torch.float64), delay=240, gain=20.)
        result = run_parallel(self.model, [scene], 8, minimum=[16],
                              detector_config=DetectorConfig(min_rms=100), observation_samples=400)
        self.assertGreater(result.events[0]['sample'], len(scene.target))
        self.assertEqual((result.retained[0], result.counts[0]), (135, (135//8-1)*9))

    def test_complex_auxiliary_loss_matches_serial_gradient(self):
        reference=copy.deepcopy(self.model)
        outputs=[]
        original=reference.step_with_trace
        def capture(*args,**kwargs):
            result=original(*args,**kwargs)
            outputs.append(result[0])
            return result
        reference.step_with_trace=capture
        expected=[]
        counts=[]
        for scene in self.scenes:
            outputs.clear()
            run_batch(reference,[scene],8,diagnostics=False)
            e=torch.stack(outputs,1)
            lengths=torch.tensor([scene.target.numel()])
            target=target_spectra(scene.target[None],lengths,8,len(outputs))
            numerator,count=magnitude_terms(e,target,lengths,8,complex_weight=.17)
            expected.append(numerator)
            counts.append(count)
        actual=run_parallel(self.model,self.scenes,8,minimum=[16]*len(counts),complex_weight=.17)
        self.assertEqual(actual.counts,counts)
        torch.testing.assert_close(actual.numerators,torch.stack(expected))
        (sum(expected)/sum(counts)).backward()
        (actual.numerators.sum()/sum(counts)).backward()
        for a,b in zip(self.model.parameters(),reference.parameters()):
            torch.testing.assert_close(a.grad,b.grad,rtol=2e-8,atol=1e-11)

    def test_energy_prefix_loss_and_gradient(self):
        cycle = torch.sin(torch.arange(16, dtype=torch.float64)*torch.pi/8)
        cycle[::8] = 0
        target = torch.cat([a*cycle.repeat(2) for a in (.5, 1., 2., 4., 8.)])
        scene = replace(self.scenes[0], target=target, feedback_ir=torch.zeros(1, dtype=torch.float64))
        result = self.compare_batch(self.model, [scene, self.scenes[1]], 'prefix', DetectorConfig(window_ms=500))
        self.assertEqual(result.events[0]['reason'], 'energy_growth')
        self.assertEqual(result.events[0]['sample'], 127)

    def test_validation_and_optimizer_update_match(self):
        scenes = self.scenes
        class Manifest:
            def load_scene(self, entry, **kwargs):
                return scenes[entry['index']]
        entries = [dict(id=s.id, index=i, target_samples=len(s.target)) for i,s in enumerate(scenes)]
        cfg = dict(hop=8, batch_size=3, device='cpu', training_policy='prefix', max_grad_norm=.01)
        models = [copy.deepcopy(self.model), copy.deepcopy(self.model)]
        results, logs = [], []
        for model, engine in zip(models, ('legacy', 'parallel')):
            log = io.StringIO()
            results.append(train_epoch(model, torch.optim.Adam(model.parameters()), Manifest(), entries,
                                       cfg, 0, log, {}, engine=engine))
            logs.append(json.loads(log.getvalue()))
        self.assertEqual(results[0][0], results[1][0])
        self.assertAlmostEqual(results[0][1]['loss'], results[1][1]['loss'], places=12)
        for a,b in zip(models[0].parameters(), models[1].parameters()):
            torch.testing.assert_close(a,b,rtol=1e-8,atol=1e-10)
        logs = []
        for engine in ('legacy','parallel'):
            log = io.StringIO()
            validate(self.model, Manifest(), entries, cfg, log, engine=engine)
            logs.append([json.loads(r) for r in log.getvalue().splitlines()])
        for a,b in zip(*logs):
            self.assertFalse(a['failed'])
            self.assertFalse(b['failed'])
            for key in ('loss','audio_rmse','tail_rms','common_prefix_loss'):
                self.assertAlmostEqual(a[key],b[key],places=11)

    def test_mixed_validation_failures_and_late_trigger(self):
        loud = replace(self.scenes[0], target=torch.full((183,),2.,dtype=torch.float64),
                       feedback_ir=torch.zeros(1,dtype=torch.float64))
        clean = self.scenes[1]
        class Manifest:
            def load_scene(self, entry, **kwargs):
                return entry
        logs = []
        for engine in ('legacy','parallel'):
            log = io.StringIO()
            report = validate(self.model, Manifest(), [loud,clean], dict(hop=8,device='cpu'),log,engine=engine)
            self.assertEqual(report['failed'],1)
            logs.append([json.loads(line) for line in log.getvalue().splitlines()])
        self.assertEqual(logs[1][0]['trigger_sample'],99)
        for key in ('loss','audio_rmse','tail_rms','common_prefix_loss'):
            self.assertAlmostEqual(logs[0][1][key],logs[1][1][key],places=11)
        # Event at last sample of a partial hop, then an independently short skip.
        target = torch.zeros(137,dtype=torch.float64)
        target[37:] = 2
        scene = replace(loud,target=target)
        result = run_parallel(self.model,[scene],8,minimum=[32],detector_config=DetectorConfig(min_rms=100))
        self.assertEqual(result.events[0]['sample'],136)
        self.assertEqual(result.retained,[136])
        self.assertEqual(result.counts,[(136//8-1)*9])

    def test_checkpoint_backend_switch_preserves_optimizer(self):
        import tempfile
        from pathlib import Path
        from src.train import save_checkpoint, restore_checkpoint
        scenes = self.scenes
        class Manifest:
            def load_scene(self,entry,**kwargs):
                return scenes[entry['index']]
        entries = [dict(id=s.id,index=i,target_samples=len(s.target)) for i,s in enumerate(scenes)]
        cfg = dict(hop=8,batch_size=3,device='cpu',training_policy='prefix')
        optimizer = torch.optim.Adam(self.model.parameters())
        train_epoch(self.model,optimizer,Manifest(),entries,cfg,0,io.StringIO(),{},engine='legacy')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'checkpoint.pt'
            save_checkpoint(path,self.model,optimizer,1,'manifest-hash',cfg,[],progress=dict(next_epoch=1))
            resumed = copy.deepcopy(self.model)
            resumed_optimizer = torch.optim.Adam(resumed.parameters())
            step = restore_checkpoint(path,resumed,resumed_optimizer,'manifest-hash',cfg,[])
            self.assertEqual(step,1)
            train_epoch(self.model,optimizer,Manifest(),entries,cfg,step,io.StringIO(),{},engine='legacy')
            train_epoch(resumed,resumed_optimizer,Manifest(),entries,cfg,step,io.StringIO(),{},engine='parallel')
            for a,b in zip(self.model.parameters(),resumed.parameters()):
                torch.testing.assert_close(a,b,rtol=1e-8,atol=1e-10)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_float32_mixed_prefix_gradients(self):
        import os
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        model = self.model.float().cuda()
        reference = copy.deepcopy(model)
        scenes = [replace(s, target=s.target.float().cuda(), feedback_ir=s.feedback_ir.float().cuda())
                  for s in self.scenes]
        target = torch.zeros(260, device='cuda')
        target[35:] = 2
        scenes[0] = replace(scenes[0], target=target, feedback_ir=torch.zeros(1, device='cuda'))
        config = DetectorConfig(min_rms=100)
        result = run_parallel(model, scenes, 8, minimum=[32]*3, detector_config=config)
        terms = []
        for i,s in enumerate(scenes):
            n,c,length,event = prefix_terms(reference,s,8,'prefix',detector_config=config)
            self.assertEqual((c,length,event),(result.counts[i],result.retained[i],
                result.events[i]['sample'] if result.events[i] else None))
            torch.testing.assert_close(result.numerators[i], n, rtol=2e-5, atol=2e-6)
            terms.append(n)
        (sum(terms)/sum(result.counts)).backward()
        (result.numerators.sum()/sum(result.counts)).backward()
        for a,b in zip(model.parameters(),reference.parameters()):
            torch.testing.assert_close(a.grad,b.grad,rtol=3e-4,atol=2e-6)

    def test_short_skip_and_nonfinite_failure(self):
        short = replace(self.scenes[0], target=self.scenes[0].target[:16])
        result = run_parallel(self.model, [short], 8, minimum=[32], detector_config=DetectorConfig())
        self.assertEqual(result.counts, [0])
        bad = replace(self.scenes[0], target=torch.full((80,), float('nan'), dtype=torch.float64))
        with self.assertRaises(FloatingPointError):
            run_parallel(self.model, [bad], 8, minimum=[32], detector_config=DetectorConfig())


if __name__ == '__main__':
    unittest.main()
