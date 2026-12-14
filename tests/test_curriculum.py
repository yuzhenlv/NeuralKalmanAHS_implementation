import unittest
from types import SimpleNamespace
import torch
from src.curriculum import parse_gains,next_stage,TrainingGain
from src.data.manifest import Scene
from src.optimization import audio_quality


class CurriculumTests(unittest.TestCase):
    def test_monotone_schedule_reaches_original_gain(self):
        gains=parse_gains('0.1,0.2,0.4,0.7,1')
        good=dict(triggers=0,sentences=100,retained_sample_fraction=1.,skipped_sentences=0)
        stage=0
        for _ in range(9): stage=next_stage(stage,gains,good)
        self.assertEqual(gains[stage],1)
        for bad in (dict(good,triggers=2),dict(good,retained_sample_fraction=.98),dict(good,skipped_sentences=1)):
            self.assertEqual(next_stage(0,gains,bad),0)
        for invalid in ('0.1,0.5','0.5,0.2,1','0,1','nan,1','1,1'):
            with self.assertRaises(ValueError):parse_gains(invalid)

    def test_only_training_gain_changes(self):
        scene=Scene('id',torch.ones(256),torch.ones(8),64,2.5,16000)
        manifest=SimpleNamespace(load_scene=lambda e,**kw:scene)
        trained=TrainingGain(manifest,.2).load_scene({})
        self.assertEqual(trained.gain,.5)
        self.assertEqual(manifest.load_scene({}).gain,2.5)
        self.assertIs(trained.target,scene.target)
        self.assertIs(trained.feedback_ir,scene.feedback_ir)

    def test_silence_cannot_look_like_audio_reconstruction(self):
        target=torch.ones(32)
        silent=audio_quality(torch.zeros(32),target)
        exact=audio_quality(target,target)
        self.assertEqual(silent['normalized_audio_rmse'],1.)
        self.assertEqual(exact['normalized_audio_rmse'],0.)
        self.assertEqual(exact['output_level_db'],0.)
        self.assertLess(silent['output_level_db'],-100)

    def test_muted_checkpoint_is_ineligible_even_with_zero_failures(self):
        from src.optimization import eligible_checkpoint
        metrics=dict(successful_points=100,mean_normalized_audio_rmse=.999,mean_output_level_db=-40)
        self.assertFalse(eligible_checkpoint(metrics))
        self.assertTrue(eligible_checkpoint(dict(metrics,mean_normalized_audio_rmse=.5,mean_output_level_db=-2)))
        self.assertFalse(eligible_checkpoint(dict(metrics,mean_normalized_audio_rmse=1.2,mean_output_level_db=0)))

    def test_checkpoint_roundtrip_preserves_curriculum_stage(self):
        import tempfile
        from pathlib import Path
        from src.models.processor import Processor,ProcessorConfig
        from src.train import save_checkpoint,restore_checkpoint
        model=Processor(ProcessorConfig(bins=9,reference_hidden=5,covariance_hidden=4))
        optimizer=torch.optim.Adam(model.parameters())
        config=dict(gain_curriculum=[.1,.2,1.],curriculum_policy='training_99pct_v1')
        progress=dict(next_epoch=3,gain_stage=1,last_training_gain_multiplier=.1)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'checkpoint.pt'
            save_checkpoint(path,model,optimizer,3,'hash',config,[],progress=progress)
            self.assertEqual(restore_checkpoint(path,model,optimizer,'hash',config,[]),3)
            loaded=torch.load(path,weights_only=True)['progress']
            self.assertEqual(loaded,progress)
            self.assertEqual(config['gain_curriculum'][loaded['gain_stage']],.2)
