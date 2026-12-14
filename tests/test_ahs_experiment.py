import unittest
import numpy as np
import torch
from scipy.signal import sosfilt

from src.ahs_experiment import SOS, levels, scenario, make_schedule
from src.data.manifest import Scene
from src.data.synthesize import convert_ir
from src.tail_diagnostics import tail_metrics
from src.training import magnitude_terms


class ReviewTests(unittest.TestCase):
    def test_complex_term_detects_wrong_sign_excludes_start_and_padding(self):
        s=torch.ones(1,4,3,dtype=torch.complex128)
        e=(-s).requires_grad_()
        length=torch.tensor([5])  # H=2: only frame 1 ends inside this target
        magnitude,count=magnitude_terms(e,s,length,2,complex_weight=0.)
        expected=(e[:,1].abs()-s[:,1].abs()).abs().sum()
        self.assertEqual(count,3)
        torch.testing.assert_close(magnitude,expected)
        torch.testing.assert_close(torch.autograd.grad(magnitude,e)[0],torch.autograd.grad(expected,e)[0])
        combined,_=magnitude_terms(e,s,length,2,complex_weight=.5)
        self.assertEqual(float(combined.detach()),3.)
        gradient,=torch.autograd.grad(combined,e)
        self.assertTrue(torch.all(gradient[:,[0,2,3]]==0))

    def test_unit_gain_and_delay_for_three_resampling_phases(self):
        frequencies = np.array([125,1000,3000,6000])
        for pos in (900,901,902):
            raw=np.zeros(48000)
            raw[pos]=1
            h,_=convert_ir(raw,.1)
            measured=np.exp(-2j*np.pi*frequencies[:,None]*np.arange(len(h))/16000)@h
            np.testing.assert_allclose(measured,np.exp(-2j*np.pi*frequencies*pos/48000),atol=.004)

    def test_hp_cascade_and_gain(self):
        rng=np.random.default_rng(104)
        x,h=rng.normal(size=501),rng.normal(size=75)
        scene=Scene('control',torch.tensor(x),torch.tensor(h),71,2.,16000)
        filtered=scenario(scene,'H')
        reference=sosfilt(SOS,np.pad(np.convolve(x,h),(0,1000)))
        actual=np.convolve(x,filtered.feedback_ir)
        stop=len(filtered.feedback_ir)
        np.testing.assert_allclose(actual[:stop],reference[:stop],atol=1e-10)
        # The series FIR deliberately discards the IIR tail after 1000 zeros.
        omitted=sosfilt(SOS,np.pad(h,(0,2000)))[stop:]
        self.assertLess(np.abs(actual[stop:]-reference[stop:]).max(),
                        abs(x).max()*abs(omitted).sum()+1e-12)
        self.assertIs(filtered.target,scene.target)
        self.assertEqual((filtered.gain,filtered.delay),(2.,71))
        one=levels(x,h,71,1.)
        low=levels(x,h,71,.2)
        for key in ('F','delta'):
            self.assertAlmostEqual(low[key]-one[key],20*np.log10(.2))

    def test_matched_schedule(self):
        cohort=[dict(id=str(i),F1=0.,delta1=i-8,gain=2.4) for i in range(16)]
        a=make_schedule(cohort,20261201)
        self.assertEqual(a,make_schedule(cohort,20261201))
        self.assertNotEqual(a,make_schedule(cohort,20261202))
        for batch in a:
            self.assertEqual(set(e['slot'] for e in batch),set(range(4)))
            for e in batch:
                self.assertLessEqual(e['actual'],3)
                self.assertGreaterEqual(e['actual'],.1)
                if e['q'] is None:
                    self.assertEqual(e['actual'],2.4)
                elif not e['clipped']:
                    self.assertAlmostEqual(e['delta'],e['q'])

    def test_tail_controls(self):
        t=np.arange(32000)/16000
        target=np.sin(2*np.pi*220*t[:16000])
        for tail,expected in [(t*0,False),(np.sin(2*np.pi*1000*t)*.2,True),
                              (np.exp(-15*t)*np.sin(2*np.pi*220*t),False)]:
            output=np.r_[target,tail]
            result=tail_metrics(output,np.r_[target*0,tail],target)
            self.assertEqual(result['sustained_candidate'],expected)

