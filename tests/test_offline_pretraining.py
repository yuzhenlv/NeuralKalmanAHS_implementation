import unittest
from dataclasses import replace
import torch
from src.data.manifest import Scene
from src.models.processor import Processor,ProcessorConfig
from src.offline_pretraining import prepare_fixed_input,run_fixed_input
from src.simulation.torch_loop import simulate_torch
from src.training import target_spectra


class OfflinePretrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.hop=8
        gen=torch.Generator().manual_seed(42)
        self.scene=Scene('fixed',torch.randn(193,generator=gen,dtype=torch.float64)*.02,
            torch.randn(97,generator=gen,dtype=torch.float64)*.01,19,1.7,16000)
        self.model=Processor(ProcessorConfig(bins=9,reference_hidden=5,covariance_hidden=4,
            spectrum_normalization='global',spectrum_scale=.95)).double()

    def test_teacher_matches_independent_perfect_output_loop_and_first_three_frames(self):
        batch=prepare_fixed_input([self.scene],8);ys=[];xs=[]
        def perfect(y,*,playback_reference,active):
            ys.append(y);xs.append(playback_reference)
            return batch.target[:,len(ys)-1]
        simulate_torch(self.scene.target[None],self.scene.feedback_ir,self.scene.delay,self.scene.gain,8,
            perfect,step_with_context=True)
        torch.testing.assert_close(batch.microphone,torch.stack(ys,1),rtol=1e-12,atol=1e-14)
        torch.testing.assert_close(batch.playback,torch.stack(xs,1),rtol=1e-12,atol=1e-14)
        _,_,output,records=run_fixed_input(self.model,batch,trace=True)
        state=self.model.initial_state(1)
        for m in range(3):
            e,state,t=self.model.step_with_trace(ys[m],state,playback_reference=xs[m])
            torch.testing.assert_close(e,output[:,m])
            for key in ('frame_read','frame_written','reference_used','weight_read','weight_written','variance_read','variance_written','gain'):
                torch.testing.assert_close(t[key],records[m][key])

    def test_zero_feedback_and_latency(self):
        zero=prepare_fixed_input([replace(self.scene,feedback_ir=torch.zeros_like(self.scene.feedback_ir))],8)
        torch.testing.assert_close(zero.microphone,zero.target,rtol=0,atol=0)
        impulse=torch.zeros(193,dtype=torch.float64);impulse[0]=1
        s=replace(self.scene,target=impulse,feedback_ir=torch.tensor([1.],dtype=torch.float64))
        b=prepare_fixed_input([s],8)
        source=impulse.clone();source[s.delay+8]+=s.gain
        expected=target_spectra(source[None],torch.tensor([193]),8,b.target.shape[1])
        torch.testing.assert_close(b.microphone,expected,rtol=1e-12,atol=1e-14)

    def test_heterogeneous_batch_matches_individual_and_repeat(self):
        scenes=[self.scene,replace(self.scene,id='short',target=self.scene.target[:101],delay=25,gain=.7)]
        b=prepare_fixed_input(scenes,8)
        n,c,out,_=run_fixed_input(self.model,b)
        total=0;count=0
        for i,s in enumerate(scenes):
            sn,sc,so,_=run_fixed_input(self.model,prepare_fixed_input([s],8))
            total=total+sn;count+=sc
            torch.testing.assert_close(out[i,:so.shape[1]],so[0])
        torch.testing.assert_close(n,total);self.assertEqual(c,count)
        _,_,repeat,_=run_fixed_input(self.model,b)
        torch.testing.assert_close(out,repeat,rtol=0,atol=0)

    def test_all_branches_receive_gradients_and_inputs_are_fixed(self):
        b=prepare_fixed_input([self.scene],8);saved=b.microphone.clone()
        n,c,_,_=run_fixed_input(self.model,b);(n/c).backward()
        for net in (self.model.reference_net,self.model.observation_net,self.model.process_net):
            grads=[p.grad for p in net.parameters() if p.grad is not None]
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            self.assertGreater(sum(g.abs().sum().item() for g in grads),0)
        torch.optim.SGD(self.model.parameters(),lr=.1).step()
        torch.testing.assert_close(b.microphone,saved,rtol=0,atol=0)
        self.assertFalse(b.microphone.requires_grad)
