"""Bounded fixed-scene engineering experiments; never reads the test split."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from main import DetectorConfig, minimum_training_samples
from src.data.manifest import Manifest, sha256
from src.fast_training import run_parallel
from src.models.processor import Processor, ProcessorConfig
from src.optimization import guard_gradients


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=Path('data/aishell1_speaker_disjoint_v1'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--steps',type=int,default=8)
    parser.add_argument('--sentences',type=int,default=2)
    parser.add_argument('--max-grad-norm',type=float,default=10.)
    args=parser.parse_args()
    if args.steps<1 or args.sentences<1: parser.error('positive steps and sentences required')
    args.output.mkdir(parents=True,exist_ok=False)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    assets=json.loads((args.dataset/'assets.json').read_text())
    config=replace(ProcessorConfig.from_json('configs/processor.json'),seed=20261201,
                   spectrum_scale=assets['config']['spectrum_scale'])
    def load(name,split):
        path=args.dataset/name
        entries=[e for e in json.loads(path.read_text())['entries'] if e['split']==split][:args.sentences]
        # Read only selected scenes, not an expensive full-manifest verification.
        # Verify every selected input hash explicitly before loading.
        for e in entries:
            for role in ('dry','near_rir','feedback_rir'):
                if sha256(path.parent/e[role]['path'])!=e[role]['sha256']: raise ValueError('asset hash mismatch')
        reader=SimpleNamespace(path=path,sample_rate=16000)
        return [Manifest.load_scene(reader,e,device=args.device) for e in entries]
    training=load('manifest.json','train'); validation=load('fixed-evaluation.json','validation')
    report=dict(scope='engineering pilot, not paper protocol or full validation',seed=config.seed,
                processor=config.to_dict(),dataset=str(args.dataset),manifest_sha256=sha256(args.dataset/'manifest.json'),
                training_ids=[s.id for s in training],validation_ids=[s.id for s in validation],
                max_grad_norm=args.max_grad_norm,lr=1e-4,fit_gain_multiplier=.1,fit=[],evaluations=[])
    def save():
        (args.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    def evaluate(model,scenes,label):
        model.eval()
        with torch.no_grad():
            result=run_parallel(model,scenes,64,minimum=[128]*len(scenes),
                                detector_config=DetectorConfig(),observation_samples=32000,allow_nonfinite=True)
            failed=[bool(e) or b for e,b in zip(result.events,result.bad)]
            fractions=[min(len(s.target),e['sample']//64*64)/len(s.target) if e else (0. if b else 1.)
                       for s,e,b in zip(scenes,result.events,result.bad)]
            events=result.events
            # Fixed 0.5-second target prefix, independent of model-triggered truncation.
            common=[replace(s,target=s.target[:8000]) for s in scenes]
            fixed=run_parallel(model,common,64,minimum=[128]*len(scenes),detector_config=DetectorConfig(),allow_nonfinite=True)
            losses=[float(n)/c if c and not e and not b else None for n,c,e,b in
                    zip(fixed.numerators.cpu(),fixed.counts,fixed.events,fixed.bad)]
        row=dict(label=label,failed=sum(failed),sentences=len(scenes),events=events,
                 completed_target_fraction=fractions,common_prefix_samples=8000,common_prefix_losses=losses,
                 common_prefix_scored=sum(v is not None for v in losses))
        report['evaluations'].append(row);save();print(label,'failures',sum(failed),flush=True)
    model=Processor(config).to(args.device)
    for multiplier in (.1,.2,.5,1.):
        evaluate(model,[replace(s,gain=s.gain*multiplier) for s in validation],f'initial/gain-{multiplier}')
    fitting=[replace(s,gain=s.gain*.1) for s in training]
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
    for step in range(args.steps+1):
        model.train();optimizer.zero_grad(set_to_none=True)
        result=run_parallel(model,fitting,64,minimum=[minimum_training_samples(config,64,s.delay) for s in fitting],detector_config=DetectorConfig())
        if not sum(result.counts):raise RuntimeError('no usable training prefix')
        loss=result.numerators.sum()/sum(result.counts)
        row=dict(step=step,loss=loss.item(),triggered=sum(e is not None for e in result.events))
        if step<args.steps:
            loss.backward();row['gradient_guard']=guard_gradients(model,args.max_grad_norm);optimizer.step()
        report['fit'].append(row);save();print('fit',row,flush=True)
        del result,loss
    torch.save(dict(model=model.state_dict(),processor_config=config.to_dict(),scope=report['scope']),args.output/'pilot-weights.pt')
    for multiplier in (.1,.2,.5,1.):
        evaluate(model,[replace(s,gain=s.gain*multiplier) for s in validation],f'fitted/gain-{multiplier}')
    # One factor at a time, same fitted weights. These are inference sensitivity
    # checks, not independently retrained ablations or validated replacements.
    raw=Processor(replace(config,spectrum_normalization='none',spectrum_scale=1.)).to(args.device)
    raw.load_state_dict(model.state_dict());evaluate(raw,validation,'sensitivity/no-normalization')
    current=Processor(replace(config,reference_index='equation12_current')).to(args.device)
    current.load_state_dict(model.state_dict());evaluate(current,validation,'sensitivity/current-reference')
    evaluate(model,[replace(s,feedback_ir=s.feedback_ir[:1366]) for s in validation],
             'sensitivity/feedback-rir-1366-samples-target-unchanged')
    save()


if __name__=='__main__': main()
