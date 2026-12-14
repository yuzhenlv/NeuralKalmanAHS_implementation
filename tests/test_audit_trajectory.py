import unittest
from dataclasses import replace
import numpy as np
import torch
from src.audit_trajectory import record_trajectory,summarize
from src.data.manifest import Scene
from src.models.processor import Processor,ProcessorConfig
from src.training import run_batch


class TrajectoryAuditTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.model=Processor(ProcessorConfig(bins=9,reference_hidden=5,covariance_hidden=4,
                          spectrum_normalization='global',spectrum_scale=.95)).double()
        self.scene=Scene('audit',torch.randn(193,generator=torch.Generator().manual_seed(7),dtype=torch.float64)*.02,
                         torch.tensor([.1,-.03,.01],dtype=torch.float64),19,1.2,64)

    def test_observer_preserves_output_and_first_three_state_trajectory(self):
        records=[];original=self.model.step_with_trace
        def capture(*args,**kwargs):
            result=original(*args,**kwargs)
            if len(records)<3:records.append({k:v.detach().clone() for k,v in result[2].items() if isinstance(v,torch.Tensor)})
            return result
        self.model.step_with_trace=capture
        with torch.no_grad():_,_,_,reference=run_batch(self.model,[self.scene],8,diagnostics=False)
        self.model.step_with_trace=original
        arrays,info=record_trajectory(self.model,self.scene,8,observation_samples=0)
        torch.testing.assert_close(torch.from_numpy(arrays['output_wave']),reference.output[0,:len(arrays['output_wave'])])
        for m in range(3):
            for key,trace in [('W','weight_read'),('P','variance_read'),('K','gain'),('W_next','weight_written'),('P_next','variance_written')]:
                torch.testing.assert_close(torch.from_numpy(arrays[key][m:m+1]),records[m][trace])
        self.assertLess(info['feedback_convolution_max_error'],1e-14)
        report=summarize(arrays,self.model.config,8,64)
        self.assertLess(report['residual_identity_max_error'],1e-14)
        self.assertLess(report['weight_update_max_error'],1e-13)
        self.assertLess(report['cached_reference_relative_error'],1e-14)
        self.assertTrue(report['frame_indices_match'])
        self.assertIsNotNone(report['normalized_audio_rmse'])

    def test_zero_feedback_and_repeatability(self):
        scene=replace(self.scene,feedback_ir=torch.zeros_like(self.scene.feedback_ir))
        first,a=record_trajectory(self.model,scene,8,observation_samples=0)
        second,b=record_trajectory(self.model,scene,8,observation_samples=0)
        self.assertEqual(a,b)
        for key in first:np.testing.assert_array_equal(first[key],second[key])
        np.testing.assert_array_equal(first['feedback_wave'],0)
        self.assertIsNone(summarize(first,self.model.config,8,64)['first_feedback_sample'])

    def test_trigger_hop_observed_but_never_processed(self):
        scene=replace(self.scene,target=torch.full((200,),2.,dtype=torch.float64),feedback_ir=torch.zeros_like(self.scene.feedback_ir))
        arrays,info=record_trajectory(self.model,scene,8,observation_samples=0)
        self.assertEqual(info['event']['sample'],99)
        self.assertEqual(info['processed_frames'],12)
        self.assertEqual(info['observed_samples'],104)
        self.assertEqual(len(arrays['Y']),12)
        report=summarize(arrays,self.model.config,8,64,failed=True)
        self.assertIsNone(report['normalized_audio_rmse'])

    def test_long_ir_feedback_matches_independent_convolution(self):
        generator=torch.Generator().manual_seed(21)
        rir=torch.randn(97,generator=generator,dtype=torch.float64)*.005
        rir[86]=.1
        scene=replace(self.scene,feedback_ir=rir)
        _,info=record_trajectory(self.model,scene,8,observation_samples=0)
        self.assertLess(info['feedback_convolution_max_error'],1e-14)
