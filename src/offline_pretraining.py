"""Engineering teacher-forced input for NeuralKalmanAHS, not HybridAHS v1.

Only the physical playback is replaced by delayed target speech. The processor,
its recurrent states and its magnitude objective remain unchanged. H samples of
WOLA latency are retained in addition to the external delay.
"""
from dataclasses import dataclass
import numpy as np
from scipy.signal import fftconvolve
import torch
from src.training import magnitude_terms


@dataclass
class FixedInput:
    microphone: torch.Tensor
    playback: torch.Tensor
    target: torch.Tensor
    lengths: torch.Tensor
    hop: int


@torch.no_grad()
def prepare_fixed_input(scenes, hop):
    if not scenes or any(len(s.target)<2*hop or s.delay<hop for s in scenes):
        raise ValueError('nonempty scenes with valid lengths and causal delays required')
    lengths=torch.tensor([len(s.target) for s in scenes],device=scenes[0].target.device)
    frames=(max(len(s.target) for s in scenes)+hop-1)//hop+1
    microphones=[];playbacks=[];targets=[]
    for s in scenes:
        target=s.target.detach().cpu().double().numpy()
        source=np.pad(target,(0,frames*hop-len(target)))
        playback=np.pad(target*s.gain,(s.delay+hop,0))[:len(source)]
        playback=np.pad(playback,(0,len(source)-len(playback)))
        feedback=fftconvolve(playback,s.feedback_ir.detach().cpu().double().numpy())[:len(source)]
        targets.append(s.target.new_tensor(source))
        microphones.append(s.target.new_tensor(source+feedback))
        playbacks.append(s.target.new_tensor(playback))
    window=torch.sqrt(torch.hann_window(2*hop,device=lengths.device,dtype=scenes[0].target.dtype))
    def spectra(rows):
        padded=torch.nn.functional.pad(torch.stack(rows),(hop,0))
        return torch.fft.rfft(padded.unfold(1,2*hop,hop)*window,dim=-1)
    return FixedInput(spectra(microphones),spectra(playbacks),spectra(targets),lengths,hop)


def run_fixed_input(model, batch, *, trace=False):
    state=model.initial_state(len(batch.lengths));outputs=[];records=[]
    for m in range(batch.target.shape[1]):
        active=m<(batch.lengths+batch.hop-1)//batch.hop+1
        if trace:
            e,state,details=model.step_with_trace(batch.microphone[:,m],state,
                playback_reference=batch.playback[:,m],active=active)
            if m<3:records.append(details)
        else:
            e,state=model.step(batch.microphone[:,m],state,
                playback_reference=batch.playback[:,m],active=active)
        outputs.append(e)
    output=torch.stack(outputs,1)
    if not torch.isfinite(output).all():raise FloatingPointError('nonfinite fixed-input output')
    numerator,count=magnitude_terms(output,batch.target,batch.lengths,batch.hop)
    return numerator,count,output,records
