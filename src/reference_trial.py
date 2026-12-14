"""Independent original-gain reference-index trials; no test-set access."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace
import torch
from main import DetectorConfig, minimum_training_samples
from src.data.manifest import Manifest, sha256
from src.fast_training import run_parallel
from src.models.processor import Processor, ProcessorConfig
from src.optimization import guard_gradients


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',choices=['algorithm3_cache','equation12_current'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=12)
    p.add_argument('--sentences',type=int,default=4)
    p.add_argument('--validation-sentences',type=int,default=8)
    p.add_argument('--dataset',type=Path,default=Path('data/aishell1_speaker_disjoint_v1'))
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    if min(a.steps,a.sentences,a.validation_sentences)<1:p.error('positive sizes required')
    a.output.mkdir(parents=True,exist_ok=False)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    config=replace(ProcessorConfig.from_json('configs/processor.json'),reference_index=a.index,seed=20261201,
        spectrum_scale=json.loads((a.dataset/'assets.json').read_text())['config']['spectrum_scale'])
    def load(file,split,n):
        path=a.dataset/file
        es=[e for e in json.loads(path.read_text())['entries'] if e['split']==split][:n]
        for e in es:
            for role in ('dry','near_rir','feedback_rir'):
                if sha256(path.parent/e[role]['path'])!=e[role]['sha256']:raise ValueError('asset changed')
        reader=SimpleNamespace(path=path,sample_rate=16000)
        return [Manifest.load_scene(reader,e,device=a.device) for e in es]
    train=load('manifest.json','train',a.sentences)
    validation=load('fixed-evaluation.json','validation',a.validation_sentences)
    model=Processor(config).to(a.device)
    opt=torch.optim.Adam(model.parameters(),lr=1e-4)
    report=dict(scope='small original-gain trial, not full-data convergence',processor=config.to_dict(),
        train_ids=[s.id for s in train],validation_ids=[s.id for s in validation],
        gain_multiplier=1,lr=1e-4,max_grad_norm=10,steps=[],evaluations=[],
        manifest_sha256=sha256(a.dataset/'manifest.json'))
    def save(): (a.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    @torch.no_grad()
    def evaluate(scenes,label):
        model.eval(); rows=[]
        for offset in range(0,len(scenes),4):
            batch=scenes[offset:offset+4]
            r=run_parallel(model,batch,64,minimum=[128]*len(batch),detector_config=DetectorConfig(),
                observation_samples=32000,allow_nonfinite=True)
            for i,s in enumerate(batch):
                failed=r.events[i] is not None or r.bad[i]
                row=dict(id=s.id,failed=failed,event=r.events[i],common_prefix_loss=r.common_prefix_losses[i])
                if not failed:
                    length=len(s.target); target=s.target.double(); y=r.output[i,64:64+length].double()
                    energy=target.square().mean()
                    row.update(loss=r.numerators[i].item()/r.counts[i],
                        normalized_rmse=((y-target).square().mean()/energy).sqrt().item(),
                        output_db=10*torch.log10(y.square().mean().clamp_min(1e-30)/energy).item())
                rows.append(row)
        report['evaluations'].append(dict(label=label,failed=sum(r['failed'] for r in rows),rows=rows));save()
        print(label,'failed',sum(r['failed'] for r in rows),'/',len(rows),flush=True)
    evaluate(train,'train-before');evaluate(validation,'validation-before')
    for step in range(a.steps):
        model.train();opt.zero_grad(set_to_none=True)
        r=run_parallel(model,train,64,minimum=[minimum_training_samples(config,64,s.delay) for s in train],detector_config=DetectorConfig())
        if not sum(r.counts):raise RuntimeError('no eligible prefix')
        loss=r.numerators.sum()/sum(r.counts);loss.backward()
        guard=guard_gradients(model,10);opt.step()
        if not all(torch.isfinite(v).all() for v in model.parameters()):raise FloatingPointError('nonfinite parameter')
        row=dict(step=step+1,loss=loss.item(),triggered=sum(e is not None for e in r.events),
            retained_fraction=sum(min(n,len(s.target)) for n,s in zip(r.retained,train))/sum(len(s.target) for s in train),guard=guard)
        report['steps'].append(row);save();print(row,flush=True)
        del r,loss
    evaluate(train,'train-after');evaluate(validation,'validation-after')
    torch.save(dict(model=model.state_dict(),processor_config=config.to_dict(),scope=report['scope']),a.output/'weights.pt')
    save()


if __name__=='__main__':main()
