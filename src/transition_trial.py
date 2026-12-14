"""Matched-budget coarse/fine gain transitions with a fixed easy-scene rehearsal."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace
import torch
from main import DetectorConfig,minimum_training_samples
from src.data.manifest import Manifest,sha256
from src.models.processor import Processor,ProcessorConfig
from src.fast_training import run_parallel
from src.optimization import guard_gradients,audio_quality
from src.selection import quality_summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=['coarse','fine'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--run',type=Path,default=Path('experiments/formal-curriculum-v1'))
    p.add_argument('--device',default='cuda')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    snap=json.loads((a.run/'config.json').read_text());data=Path(snap['dataset'])
    checkpoint=a.run/'epoch-0015/checkpoint.pt'
    config=ProcessorConfig(**snap['processor']);model=Processor(config).to(a.device)
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['model'])
    opt=torch.optim.Adam(model.parameters(),lr=1e-4)
    train_log=[e for line in (a.run/'epoch-0015/train.jsonl').read_text().splitlines() for e in json.loads(line)['entries']]
    val_log=[json.loads(line) for line in (a.run/'epoch-0015/validation.jsonl').read_text().splitlines()]
    def select(file,split,logs,failed):
        entries={e['id']:e for e in json.loads((data/file).read_text())['entries'] if e['split']==split}
        picked=[];used=set()
        for category in (False,True):
            count=0
            for row in logs:
                e=entries[row['id']]
                if failed(row)!=category or e['room_id'] in used:continue
                picked.append(e);used.add(e['room_id']);count+=1
                if count==4:break
            if count!=4:raise ValueError('need four distinct-room examples per category')
        # Every alternating batch contains two previously successful and two failed scenes.
        picked=[picked[i] for i in (0,1,4,5,2,3,6,7)]
        for e in picked:
            for role in ('dry','near_rir','feedback_rir'):
                if sha256(data/e[role]['path'])!=e[role]['sha256']:raise ValueError('asset hash mismatch')
        reader=SimpleNamespace(path=data/file,sample_rate=16000)
        return [Manifest.load_scene(reader,e,device=a.device) for e in picked]
    train=select('manifest-epoch-0015.json','train',train_log,lambda e:e['trigger_sample'] is not None)
    val=select('fixed-evaluation.json','validation',val_log,lambda e:e['failed'])
    schedule=[.2]*5+[.4]*5 if a.arm=='coarse' else [.2,.2,.25,.25,.3,.3,.35,.35,.4,.4]
    report=dict(arm=a.arm,scope='stratified diagnostic cohort, not population performance or overfit acceptance',
        checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),processor=config.to_dict(),
        optimizer='fresh Adam, lr=1e-4, norm clip=10',steps=10,gain_schedule=schedule,
        rehearsal='one of four batch scenes at multiplier .1; identical rotating slot in both arms',
        train_ids=[s.id for s in train],validation_ids=[s.id for s in val],training=[],evaluations=[])
    def save():
        (a.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    @torch.no_grad()
    def evaluate(scenes,gain,label):
        model.eval();rows=[]
        for offset in range(0,len(scenes),4):
            batch=[replace(s,gain=s.gain*gain) for s in scenes[offset:offset+4]]
            result=run_parallel(model,batch,64,minimum=[128]*len(batch),detector_config=DetectorConfig(),
                               observation_samples=32000,allow_nonfinite=True)
            for i,s in enumerate(batch):
                row=dict(id=s.id,failed=result.bad[i] or result.events[i] is not None,event=result.events[i],
                         common_prefix_loss=result.common_prefix_losses[i])
                if not row['failed']:
                    row.update(audio_quality(result.output[i,64:64+len(s.target)],s.target))
                    row['loss']=result.numerators[i].item()/result.counts[i]
                rows.append(row)
        record=dict(label=label,gain_multiplier=gain,failed=sum(r['failed'] for r in rows),
                    **quality_summary(rows),rows=rows)
        report['evaluations'].append(record);save()
        print(label,gain,'failed',record['failed'],'qualified',record['audio_qualified_sentences'],flush=True)
    for gain in (.2,.4,1.):evaluate(val,gain,'validation-before')
    for step,gain in enumerate(schedule):
        model.train();opt.zero_grad(set_to_none=True)
        offset=(step%2)*4
        batch=[replace(s,gain=s.gain*(.1 if i==(step//2)%4 else gain)) for i,s in enumerate(train[offset:offset+4])]
        result=run_parallel(model,batch,64,minimum=[minimum_training_samples(config,64,s.delay) for s in batch],detector_config=DetectorConfig())
        if not sum(result.counts):raise RuntimeError('no eligible prefix')
        loss=result.numerators.sum()/sum(result.counts);loss.backward()
        guard=guard_gradients(model,10);opt.step()
        if not all(p.isfinite().all() for p in model.parameters()):raise FloatingPointError('nonfinite parameter')
        row=dict(step=step+1,gain_multiplier=gain,loss=loss.item(),triggered=sum(e is not None for e in result.events),
                 retained_fraction=sum(result.retained)/sum(len(s.target) for s in batch),guard=guard)
        report['training'].append(row);save();print(row,flush=True)
        del loss,result
    evaluate(train,.4,'train-after')
    for gain in (.2,.4,1.):evaluate(val,gain,'validation-after')
    torch.save(dict(model=model.state_dict(),processor_config=config.to_dict(),scope=report['scope']),a.output/'weights.pt')
    save()


if __name__=='__main__':main()
