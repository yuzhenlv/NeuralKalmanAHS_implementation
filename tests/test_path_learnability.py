import copy
from dataclasses import replace
import io
import unittest

import numpy as np
from scipy.signal import fftconvolve
import torch

from src.data.manifest import Scene
from src.models.processor import Processor,ProcessorConfig
from src.offline_pretraining import prepare_fixed_input
from src.path_learnability import complex_terms,path_variant,update


class PathLearnabilityTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.backends.mkldnn.enabled=False
        generator=torch.Generator().manual_seed(19)
        self.scene=Scene('probe',torch.randn(333,generator=generator,dtype=torch.float64)*.03,
                         torch.tensor([0.,.1,-.4,.06],dtype=torch.float64),71,1.7,16000)

    def test_pulse_energy_and_delay_separated_without_changing_source(self):
        s=self.scene
        n=len(s.target)-s.delay-64
        original=fftconvolve(s.target.numpy(),s.feedback_ir.numpy())[:n]
        for arm,index in [('short_zero',0),('short_peak',2)]:
            new,metadata=path_variant(s,arm)
            actual=fftconvolve(new.target.numpy(),new.feedback_ir.numpy())[:n]
            self.assertAlmostEqual(np.dot(original,original),np.dot(actual,actual),places=14)
            self.assertEqual(metadata['impulse_index'],index)
            self.assertEqual(int(new.feedback_ir.abs().argmax()),index)
            self.assertEqual((new.gain,new.delay),(s.gain,s.delay))
            self.assertIs(new.target,s.target)
        self.assertIs(path_variant(s,'long')[0],s)
        torch.testing.assert_close(s.feedback_ir,torch.tensor([0.,.1,-.4,.06],dtype=torch.float64))

    def test_complex_mask_rejects_start_and_incomplete_tail(self):
        batch=prepare_fixed_input([self.scene],64)
        output=batch.target.clone().requires_grad_()
        error=output+1.
        numerator,count=complex_terms(error,batch)
        self.assertEqual(count,(333//64-1)*65)
        self.assertEqual(float(numerator.detach()),count)
        gradient,=torch.autograd.grad(numerator,output)
        self.assertTrue(torch.all(gradient[:,0]==0))
        self.assertTrue(torch.all(gradient[:,5:]==0))

    def test_checkpoint_restores_next_update_exactly(self):
        cfg=ProcessorConfig(variant='covariance_only',bins=65,covariance_hidden=3,seed=51)
        first=Processor(cfg).double()
        optimizer=torch.optim.Adam(first.parameters(),lr=1e-4)
        batch=prepare_fixed_input([self.scene],64)
        log=update(first,optimizer,batch)
        self.assertEqual(set(log['gradients']),{'observation_net','process_net'})
        self.assertTrue(all(v>0 for v in log['gradients'].values()))
        state=io.BytesIO()
        torch.save(dict(model=first.state_dict(),optimizer=optimizer.state_dict()),state)
        state.seek(0)
        restored=torch.load(state,weights_only=True)
        second=Processor(cfg).double()
        second.load_state_dict(restored['model'])
        other=torch.optim.Adam(second.parameters(),lr=1e-4)
        other.load_state_dict(restored['optimizer'])
        a=update(first,optimizer,batch)
        b=update(second,other,batch)
        self.assertEqual(a,b)
        for x,y in zip(first.parameters(),second.parameters()):
            torch.testing.assert_close(x,y,rtol=0,atol=0)

    def test_silent_source_is_rejected(self):
        scene=replace(self.scene,target=self.scene.target*0)
        with self.assertRaises(ValueError):
            path_variant(scene,'short_peak')
