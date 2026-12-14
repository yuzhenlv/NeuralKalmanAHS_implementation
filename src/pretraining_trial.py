"""Matched-update fixed-input pretraining versus direct closed-loop training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import torch
from main import DetectorConfig,minimum_training_samples
from src.data.manifest import Manifest,sha256
from src.models.processor import Processor,ProcessorConfig
from src.fast_training import run_parallel
from src.offline_pretraining import prepare_fixed_input,run_fixed_input
from src.optimization import guard_gradients,audio_quality
from src.selection import quality_summary


def parameter_hash(model):
    h=hashlib.sha256()
    for name,p in model.state_dict().items():
        h.update(name.encode());h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=['direct','pretrained'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--steps',type=int,default=40)
    p.add_argument('--pretrain-steps',type=int,default=20)
    p.add_argument('--pilot',type=Path,default=Path('experiments/2026-12-10-next-step/fine/report.json'))
    p.add_argument('--dataset',type=Path,default=Path('data/aishell1_speaker_disjoint_v1'))
    a=p.parse_args()
    if not 0<a.pretrain_steps<a.steps:p.error('require 0 < pretrain-steps < steps')
    a.output.mkdir(parents=True,exist_ok=False)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    pilot=json.loads(a.pilot.read_text());config=ProcessorConfig(**pilot['processor'])
    model=Processor(config).to(a.device)  # Both arms start from the same fresh seed.
    def load(file,ids,split):
        path=a.dataset/file
        entries={e['id']:e for e in json.loads(path.read_text())['entries'] if e['split']==split}
        reader=SimpleNamespace(path=path,sample_rate=16000)
        result=[]
        for identity in ids:
            entry=entries[identity]
            for role in ('dry','near_rir','feedback_rir'):
                if sha256(a.dataset/entry[role]['path'])!=entry[role]['sha256']:raise ValueError('asset hash mismatch')
            result.append(Manifest.load_scene(reader,entry,device=a.device))
        return result
    train=load('manifest-epoch-0015.json',pilot['train_ids'][:4],'train')
    validation=load('fixed-evaluation.json',pilot['validation_ids'],'validation')
    fixed=prepare_fixed_input(train,64)
    report=dict(arm=a.arm,scope='single-seed engineering initialization pilot, 4 fixed train / 8 fixed validation; not HybridAHS v1 reproduction',
        processor=config.to_dict(),initial_parameter_sha256=parameter_hash(model),
        train_ids=[s.id for s in train],validation_ids=[s.id for s in validation],
        steps=a.steps,phase_boundary=a.pretrain_steps,
        settings=dict(gain_multiplier=1,lr=1e-4,max_grad_norm=10,loss='magnitude_MAE',
            optimizer='Adam; reset at phase boundary in BOTH arms to isolate weight initialization',
            teacher='target playback delayed by external delay + H; fixed input, no feedback of model output',
            supervision='offline full valid windows; closed loop detector prefix; equal updates, not equal supervised points or wall time',
            validation='closed loop, original gain, whole target plus 2 s observation',
            detector=vars(DetectorConfig())),
        source_sha256={str(f):sha256(f) for f in [Path(__file__),Path('src/offline_pretraining.py'),Path('src/fast_training.py'),Path('src/models/processor.py')]},
        data_sha256={name:sha256(a.dataset/name) for name in ['manifest-epoch-0015.json','fixed-evaluation.json']},
        training=[],evaluations=[])
    def save():
        (a.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    @torch.no_grad()
    def evaluate(step):
        model.eval()
        n,c,_,_=run_fixed_input(model,fixed)
        report.setdefault('fixed_input_evaluations',[]).append(dict(step=step,loss=n.item()/c))
        for name,scenes in [('train',train),('validation',validation)]:
            rows=[]
            for offset in range(0,len(scenes),4):
                batch=scenes[offset:offset+4]
                r=run_parallel(model,batch,64,minimum=[128]*len(batch),detector_config=DetectorConfig(),observation_samples=32000,allow_nonfinite=True)
                for i,s in enumerate(batch):
                    failed=r.bad[i] or r.events[i] is not None
                    event=r.events[i]
                    row=dict(id=s.id,failed=failed,event=event,nonfinite=r.bad[i],
                        retained_fraction=min(r.retained[i],len(s.target))/len(s.target),common_prefix_loss=r.common_prefix_losses[i])
                    if not failed:row.update(audio_quality(r.output[i,64:64+len(s.target)],s.target))
                    rows.append(row)
            record=dict(step=step,split=name,failed=sum(r['failed'] for r in rows),
                completed_target_fraction=sum(r['retained_fraction'] for r in rows)/len(rows),**quality_summary(rows),rows=rows)
            report['evaluations'].append(record);save()
            print('evaluation',step,name,'failed',record['failed'],'qualified',record['audio_qualified_sentences'],flush=True)
    start=time.monotonic();evaluate(0)
    opt=torch.optim.Adam(model.parameters(),lr=1e-4)
    try:
        for step in range(a.steps):
            if step==a.pretrain_steps:opt=torch.optim.Adam(model.parameters(),lr=1e-4)
            model.train();opt.zero_grad(set_to_none=True);tick=time.monotonic()
            offline=a.arm=='pretrained' and step<a.pretrain_steps
            if offline:
                n,c,E,_=run_fixed_input(model,fixed)
                loss=n/c;retained=1.;triggers=0
                del E,n
            else:
                r=run_parallel(model,train,64,minimum=[minimum_training_samples(config,64,s.delay) for s in train],detector_config=DetectorConfig())
                c=sum(r.counts)
                if not c:raise RuntimeError('no eligible prefix')
                loss=r.numerators.sum()/c;retained=sum(r.retained)/sum(len(s.target) for s in train)
                triggers=sum(e is not None for e in r.events)
                del r
            loss.backward();guard=guard_gradients(model,10)
            branch_norms={name:sum(float(p.grad.detach().double().square().sum()) for p in net.parameters() if p.grad is not None)**.5
                for name,net in [('reference',model.reference_net),('observation',model.observation_net),('process',model.process_net)]}
            opt.step()
            if not all(p.isfinite().all() for p in model.parameters()):raise FloatingPointError('nonfinite parameter')
            row=dict(step=step+1,phase='fixed_input' if offline else 'closed_loop',loss=loss.item(),points=c,
                retained_fraction=retained,triggered=triggers,guard=guard,branch_grad_norms=branch_norms,seconds=time.monotonic()-tick)
            report['training'].append(row);save();print(row,flush=True);del loss
            if step+1 in (a.pretrain_steps,a.steps):
                evaluate(step+1)
                torch.save(dict(model=model.state_dict(),processor_config=config.to_dict(),step=step+1),a.output/f'weights-{step+1:04d}.pt')
    except Exception as error:
        report['failure']=repr(error);save();raise
    report.update(seconds=time.monotonic()-start,final_parameter_sha256=parameter_hash(model),completed=True)
    save()


if __name__=='__main__':main()
