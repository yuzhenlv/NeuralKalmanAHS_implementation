"""Read-only frame audit using the existing simulator and processor.

True feedback is used only for diagnostics, never fed into the model. The
zero-feedback counterfactual keeps the same target, weights and external gain.
"""
import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.signal import fftconvolve
import torch

from main import MicrophoneDetector, HowlingDetected
from src.audio.torch_stream import TorchStream
from src.data.manifest import Manifest, sha256
from src.models.processor import Processor, ProcessorConfig
from src.optimization import audio_quality
from src.simulation.torch_loop import simulate_torch
from src.training import target_spectra


@torch.no_grad()
def record_trajectory(model, scene, hop=64, observation_samples=32000):
    model.eval()
    device=scene.target.device
    n=len(scene.target)
    source=torch.nn.functional.pad(scene.target[None],(0,observation_samples))
    frames=(source.shape[1]+hop-1)//hop+1
    S=target_spectra(scene.target[None],torch.tensor([n],device=device),hop,frames)
    state=model.initial_state(1)
    stream=TorchStream(hop)
    synthesis=stream.initial_state(1,device=device,dtype=scene.target.dtype)
    detector=MicrophoneDetector(scene.sample_rate)
    microphones=[]; outputs=[]; traces=[]; event=None
    def observe(start,block):
        microphones.append(block.detach().clone())
        detector(start,block)
    def step(y,*,playback_reference,active):
        nonlocal state,synthesis
        m=len(traces);old=state
        e,state,t=model.step_with_trace(y,state,playback_reference=playback_reference,active=active)
        scale=model.config.spectrum_scale
        estimate=t['reference_used']*old.weight*scale
        row=dict(Y=y,S=S[:,m],B=y-S[:,m],E=e,X=playback_reference,
                 R=t['reference_used']*scale,W=old.weight,W_next=state.weight,
                 P=old.variance,P_next=state.variance,
                 observation=old.observation,process=old.process,K=t['gain'],
                 estimate=estimate,mask=t['mask'],
                 frame_read=old.frame,frame_written=state.frame)
        traces.append({k:v.detach().clone() for k,v in row.items() if v is not None})
        # Independent synthesis observer, never used by simulate_torch itself.
        output,synthesis=stream.synthesise(e,synthesis);outputs.append(output.detach())
        if not torch.isfinite(e).all():raise FloatingPointError('non-finite processor output')
        return e
    try:
        simulate_torch(source,scene.feedback_ir,scene.delay,scene.gain,hop,step,
                       step_with_context=True,observe_microphone=observe)
    except HowlingDetected as exc:
        event=dict(sample=exc.sample,reason=exc.reason,metrics=exc.metrics)
    if not traces:raise ValueError('no processed frames before trigger')
    arrays={k:torch.cat([r[k] for r in traces],0).cpu().numpy() for k in traces[0]}
    mic=torch.cat(microphones,1)[0].cpu().numpy()
    target=scene.target.cpu().numpy()
    physical_source=np.pad(target,(0,max(0,len(mic)-len(target))))[:len(mic)]
    observed=mic-physical_source
    output=torch.cat(outputs,1)[0].cpu().numpy()
    playback=np.pad(output*scene.gain,(scene.delay,0))
    independent=fftconvolve(playback.astype(np.float64),scene.feedback_ir.cpu().double().numpy())[:len(mic)]
    if len(independent)<len(mic):independent=np.pad(independent,(0,len(mic)-len(independent)))
    physical_error=float(np.max(np.abs(observed-independent)))
    peak=float(np.max(np.abs(observed)))
    arrays.update(microphone=mic,feedback_wave=observed,output_wave=output,target_wave=target)
    return arrays,dict(event=event,processed_frames=len(traces),observed_samples=len(mic),
        feedback_convolution_max_error=physical_error,
        feedback_convolution_relative_error=physical_error/max(peak,1e-20))


def summarize(arrays,config,hop=64,rate=16000,*,failed=False):
    Y,E,B,C=(arrays[k] for k in ('Y','E','B','estimate'))
    power=lambda x: np.mean(np.abs(x.astype(np.complex128))**2,axis=1)
    yp,ep,bp,cp=(power(x) for x in (Y,E,B,C))
    energy_db=10*np.log10(np.maximum(ep,1e-30)/np.maximum(yp,1e-30))
    correlation=np.real(np.sum(C*np.conj(B),axis=1))/np.maximum(np.sqrt(np.sum(abs(C)**2,axis=1)*np.sum(abs(B)**2,axis=1)),1e-20)
    R=arrays['R']/config.spectrum_scale
    denominator=arrays['P']*abs(R)**2+arrays['observation']
    floor=config.denominator_floor/config.spectrum_scale**2
    amplification=np.flatnonzero((energy_db>3)&(yp>1e-4))
    # Operational signal thresholds for locating frames, not paper parameters.
    feedback=np.flatnonzero(np.abs(arrays['feedback_wave'])>1e-7)
    def row(m):
        dominant=int(np.argmax(abs(B[m])))
        return dict(frame=int(m),end_seconds=(int(m)+1)*hop/rate,
            microphone_spectral_rms=float(yp[m]**.5),feedback_spectral_rms=float(bp[m]**.5),
            estimate_spectral_rms=float(cp[m]**.5),output_spectral_rms=float(ep[m]**.5),
            output_over_microphone_db=float(energy_db[m]),estimate_feedback_cosine=float(correlation[m]),
            W_max=float(abs(arrays['W'][m]).max()),P_max=float(arrays['P'][m].max()),
            observation_min=float(arrays['observation'][m].min()),observation_median=float(np.median(arrays['observation'][m])),
            process_median=float(np.median(arrays['process'][m])),K_max=float(abs(arrays['K'][m]).max()),
            denominator_min=float(denominator[m].min()),
            mask_saturated_fraction=float(np.mean((arrays['mask'][m]<.01)|(arrays['mask'][m]>.99))) if 'mask' in arrays else None,
            dominant_feedback_bin=dominant,dominant_frequency_hz=dominant*rate/(2*hop),
            dominant_estimate_feedback_phase_degrees=float(np.angle(C[m,dominant]*np.conj(B[m,dominant]),deg=True)))
    first=int(amplification[0]) if len(amplification) else None
    quality=dict(normalized_audio_rmse=None,output_level_db=None)
    target=arrays['target_wave']
    aligned=arrays['output_wave'][hop:hop+len(target)]
    if not failed and len(aligned)==len(target):
        quality=audio_quality(torch.from_numpy(aligned).double(),torch.from_numpy(target).double())
    def relative_error(actual,expected):
        return float(abs(actual-expected).max()/max(float(abs(actual).max()),float(abs(expected).max()),1e-20))
    expected_variance=config.transition**2*(1-config.alpha*(arrays['K']*R).real)*arrays['P']+arrays['process']
    expected_weight=config.transition*(arrays['W']+arrays['K']*E/config.spectrum_scale)
    cached_error=None
    if config.reference_index=='algorithm3_cache' and 'mask' in arrays and len(Y)>1:
        cached_error=relative_error(arrays['R'][1:],arrays['mask'][:-1]*Y[:-1])
    snapshots=set(range(min(3,len(Y))))
    for center in ([first] if first is not None else [])+[len(Y)-1]+([int(feedback[0]//hop)] if len(feedback) else []):
        snapshots.update(range(max(0,center-2),min(len(Y),center+3)))
    return dict(failed=failed,**quality,
        first_feedback_sample=int(feedback[0]) if len(feedback) else None,
        first_amplification_frame=first,amplifying_frame_fraction=float(np.mean((energy_db>3)&(yp>1e-4))),
        minimum_denominator=float(denominator.min()),denominator_floor=floor,
        floor_hit_count=int(np.sum(denominator<=floor)),minimum_P=float(arrays['P'].min()),
        residual_identity_max_error=float(abs(E-(Y-C)).max()),
        residual_identity_relative_error=relative_error(E,Y-C),
        covariance_update_max_error=float(abs(arrays['P_next']-expected_variance).max()),
        covariance_update_relative_error=relative_error(arrays['P_next'],expected_variance),
        weight_update_max_error=float(abs(arrays['W_next']-expected_weight).max()),
        weight_update_relative_error=relative_error(arrays['W_next'],expected_weight),
        cached_reference_relative_error=cached_error,
        frame_indices_match=bool(np.array_equal(arrays['frame_read'],np.arange(len(Y))) and
                                np.array_equal(arrays['frame_written'],np.arange(1,len(Y)+1))),
        selected_frames=[row(m) for m in sorted(snapshots)])


def resummarize(folder):
    """Recompute scalar diagnostics from saved arrays without replaying audio."""
    path=folder/'report.json'
    report=json.loads(path.read_text())
    config=ProcessorConfig(**report['processor'])
    for case in report['cases']:
        with np.load(folder/(case['mode']+'.npz')) as arrays:
            case.update(summarize(arrays,config,failed=case['event'] is not None))
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--resummarize',action='store_true',help='recompute scalar report from existing arrays; no GPU or model replay')
    p.add_argument('--process-scale-multiplier',type=float,default=1.,help='diagnostic counterfactual only; does not retrain weights')
    p.add_argument('--checkpoint',type=Path,default=Path('experiments/formal-curriculum-v1/epoch-0015/checkpoint.pt'))
    p.add_argument('--pilot',type=Path,default=Path('experiments/2026-12-10-next-step/fine/report.json'))
    p.add_argument('--dataset',type=Path,default=Path('data/aishell1_speaker_disjoint_v1'))
    a=p.parse_args()
    if a.resummarize:
        resummarize(a.output)
        return
    if not math.isfinite(a.process_scale_multiplier) or a.process_scale_multiplier<=0:p.error('positive finite multiplier required')
    a.output.mkdir(parents=True,exist_ok=False)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    snapshot=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    config=ProcessorConfig(**snapshot['processor_config'])
    config=replace(config,process_scale=config.process_scale*a.process_scale_multiplier)
    model=Processor(config).to(a.device)
    model.load_state_dict(snapshot['model'])
    pilot=json.loads(a.pilot.read_text())
    evaluation=next(e for e in pilot['evaluations'] if e['label']=='validation-before' and e['gain_multiplier']==.4)
    selected=[r['id'] for r in evaluation['rows'] if r['failed']]+[next(r['id'] for r in evaluation['rows'] if not r['failed'])]
    path=a.dataset/'fixed-evaluation.json'
    entries={e['id']:e for e in json.loads(path.read_text())['entries'] if e['split']=='validation'}
    reader=SimpleNamespace(path=path,sample_rate=16000)
    report=dict(checkpoint=str(a.checkpoint),checkpoint_sha256=sha256(a.checkpoint),processor=config.to_dict(),
        scope='fixed failure cohort plus one control; read-only trajectory audit',
        process_scale_multiplier=a.process_scale_multiplier,
        intervention='none' if a.process_scale_multiplier==1 else 'inference-only process covariance scaling, not retrained ablation',
        frame_convention='zero-based m covers [(m-1)H,(m+1)H); trigger hop is observed but not processed',
        thresholds=dict(first_feedback_absolute=1e-7,amplification_db=3,minimum_microphone_spectral_power=1e-4),cases=[])
    for identity in selected:
        entry=entries[identity]
        for role in ('dry','near_rir','feedback_rir'):
            if sha256(a.dataset/entry[role]['path'])!=entry[role]['sha256']:raise ValueError('asset hash mismatch')
        original=Manifest.load_scene(reader,entry,device=a.device)
        for multiplier,zero in ((.4,False),(.4,True),(1.,False)):
            scene=replace(original,gain=original.gain*multiplier,
                feedback_ir=torch.zeros_like(original.feedback_ir) if zero else original.feedback_ir)
            arrays,basic=record_trajectory(model,scene)
            summary=summarize(arrays,config,failed=basic['event'] is not None)
            name=f'{identity}-gain{multiplier:g}-'+('zero' if zero else 'feedback')
            np.savez_compressed(a.output/(name+'.npz'),**arrays)
            row=dict(id=identity,mode=name,gain=scene.gain,gain_multiplier=multiplier,zero_feedback=zero,
                delay=scene.delay,rir_samples=len(scene.feedback_ir),target_samples=len(scene.target),
                **basic,**summary)
            report['cases'].append(row)
            (a.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
            print(name,'event',basic['event'],'first amplification',summary['first_amplification_frame'],flush=True)
    (a.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
