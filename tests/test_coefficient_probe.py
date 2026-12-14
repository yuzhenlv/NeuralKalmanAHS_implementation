import unittest

import numpy as np
import torch

from src.coefficient_probe import fit_real_coefficient,offline_controls,reconstruct,replay_kf
from src.data.manifest import Scene
from src.models.processor import Processor,ProcessorConfig
from src.offline_pretraining import prepare_fixed_input


class CoefficientProbeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.backends.mkldnn.enabled=False
        generator=torch.Generator().manual_seed(94)
        self.scene=Scene('scalar',torch.randn(1403,generator=generator,dtype=torch.float64)*.1,
                         torch.tensor([-.7],dtype=torch.float64),83,1.8,16000)
        self.batch=prepare_fixed_input([self.scene],64)

    def test_known_and_fitted_coefficients_reconstruct_spectra_and_waveform(self):
        metrics,_,_=offline_controls(self.batch,-.7)
        for name in ('known','supervised_fit'):
            self.assertLess(metrics[name]['heldout']['residual_ratio'],1e-12)
            self.assertAlmostEqual(metrics[name]['coefficient'],-.7,places=13)
        output=reconstruct(self.batch.microphone[0]+.7*self.batch.playback[0])
        torch.testing.assert_close(output[64:64+1403],self.scene.target,atol=1e-12,rtol=1e-12)
        self.assertLess(metrics['fit_bias_identity']['error'],1e-12)

    def test_fitting_uses_only_first_half(self):
        before,_,heldout=offline_controls(self.batch,-.7)
        self.batch.microphone[:,heldout]+=2.
        after,_,_=offline_controls(self.batch,-.7)
        self.assertEqual(before['supervised_fit']['coefficient'],after['supervised_fit']['coefficient'])
        self.assertGreater(after['supervised_fit']['heldout']['residual_ratio'],
                           before['supervised_fit']['heldout']['residual_ratio']+.1)
        with self.assertRaises(ValueError):
            fit_real_coefficient(torch.zeros(3,dtype=torch.complex128),torch.ones(3))

    def test_trace_first_three_against_independent_numpy_and_update_decomposition(self):
        config=ProcessorConfig(variant='covariance_only',bins=65,covariance_hidden=3,
            spectrum_normalization='global',spectrum_scale=.73,initial_weight_real=-.7)
        model=Processor(config).double().eval()
        output,trace=replay_kf(model,self.batch,-.7)
        self.assertLess(np.max(abs(trace['identity_error'])),1e-12)
        # First three calls independently check residual read-before-write.
        state=model.initial_state(1)
        for m in range(3):
            y=self.batch.microphone[:,m]
            x=self.batch.playback[:,m]/config.spectrum_scale
            e,next_state,t=model.step_with_trace(y,state,
                playback_reference=self.batch.playback[:,m],active=torch.tensor([True]))
            w=state.weight.detach().numpy()
            r=x.numpy()
            residual=y.numpy()/config.spectrum_scale-r*w
            denominator=state.variance.detach().numpy()*abs(r)**2+state.observation.detach().numpy()
            gain=state.variance.detach().numpy()*r.conj()/np.maximum(denominator,config.denominator_floor/config.spectrum_scale**2)
            expected=config.transition*(w+gain*residual)
            np.testing.assert_allclose(trace['E'][m],residual[0]*config.spectrum_scale,atol=1e-12)
            np.testing.assert_allclose(trace['W_next'][m],expected[0],atol=1e-12)
            state=next_state
        self.assertTrue(torch.isfinite(output).all())
