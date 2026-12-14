"""Read-only data and checkpoint experiments on the December 13 review protocol."""
import argparse
import csv
import hashlib
import json
import platform
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.io import loadmat
from scipy.signal import butter, fftconvolve, sosfilt, sosfreqz

from main import DetectorConfig
from src.data.manifest import Manifest, load_signal, sha256
from src.data.synthesize import PATHS, convert_ir, impulse_check
from src.fast_training import run_parallel
from src.models.processor import Processor, ProcessorConfig
from src.offline_pretraining import prepare_fixed_input, run_fixed_input
from src.optimization import audio_quality
from src.reassess_run import reassess
from src.selection import audio_qualified, quality_summary
from src.tail_diagnostics import tail_metrics

SEED = 20261201
FILES = {'train': 'manifest-epoch-0015.json', 'validation': 'fixed-evaluation.json'}
SOS = butter(2, 80, fs=16000, btype='highpass', output='sos')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def levels(target, h, delay, gain):
    n, d = len(target), delay + 64
    if n <= 2*d or gain <= 0:
        raise ValueError('scene has no measurable second return')
    first = fftconvolve(target, h)[:n-d]
    second = fftconvolve(first, h)[:n-2*d]
    energies = np.array([np.sum(x*x) for x in (target, first, second)])
    if not np.isfinite(energies).all() or energies.min() <= 1e-24:
        raise ValueError('unscorable bypass energy')
    f, delta = 10*np.log10(energies[1:]/energies[:-1])
    shift = 20*np.log10(gain)
    return dict(F1=f, delta1=delta, F=f+shift, delta=delta+shift)


def prepare(a):
    baseline = reassess(a.run)
    rows = baseline['epochs']
    assert [r['epoch'] for r in rows] == list(range(16)) and baseline['best_epoch'] == 9
    for ep, complete, qualified in [(9, 68, 51), (15, 77, 49)]:
        r = rows[ep]
        assert (r['audio_total_sentences'], round(1000*(1-r['failure_rate'])),
                r['audio_qualified_sentences']) == (1000, complete, qualified)
    save(a.out/'rerank.json', baseline)
    hist = read(a.run/'config.json')
    assets = read(a.dataset/'assets.json')
    metrics = read(a.run/'epoch-0015/metrics.json')
    names = ['assets.json','manifest.json',FILES['train'],FILES['validation']]
    expected = [hist['config']['assets_sha256'], hist['config']['manifest_sha256'],
                metrics['epoch_manifest_sha256'], hist['config']['validation_sha256']]
    hashes = {n:sha256(a.dataset/n) for n in names}
    assert list(hashes.values()) == expected
    assert hist['processor']['spectrum_normalization'] == 'global'
    assert hist['processor']['spectrum_scale'] == assets['config']['spectrum_scale']
    splits = {}
    for split in ('train','validation','test'):
        speech = [s for s in assets['speech'] if s['split']==split and 'dry' in s]
        rooms = [r for r in assets['irs'] if r['split']==split]
        splits[split] = {k:set(s[k] for s in speech) for k in ('speaker_id','sha256','id')}
        splits[split]['room_id'] = {r['room_id'] for r in rooms}
    for i,x in enumerate(splits):
        for y in list(splits)[i+1:]:
            assert all(splits[x][k].isdisjoint(splits[y][k]) for k in splits[x])
    checks = dict(sha256=hashes, split_counts={s:{k:len(v) for k,v in cols.items()} for s,cols in splits.items()},
                  scale=hist['processor']['spectrum_scale'], impulse=impulse_check(), target_checks=[])
    save(a.out/'data_checks.json', checks)
    source = {p.as_posix():sha256(p) for p in [Path('main.py'), *Path('src').rglob('*.py')]}
    previous = {k.split('NeuralKalmanAHS_implementation/')[-1]:v for k,v in hist['source_sha256'].items()}
    save(a.out/'run.json', dict(torch=torch.__version__, python=platform.python_version(), device='cpu',
         cuda_available=torch.cuda.is_available(), seed=SEED, source=source, dataset_hashes=hashes,
         history_source_changes=[k for k,v in previous.items() if source.get(k)!=v],
         checkpoints={str(ep):sha256(a.run/f'epoch-{ep:04}/checkpoint.pt') for ep in (9,15)}))
    cache = {}
    cohorts = {}
    populations = {}
    for split, name in FILES.items():
        entries = [e for e in read(a.dataset/name)['entries'] if e['split']==split]
        extremes = {e['id'] for e in (min(entries,key=lambda e:e['target_samples']),max(entries,key=lambda e:e['target_samples']))}
        panel = []
        for e in entries:
            values = {}
            for role in ('dry','near_rir','feedback_rir'):
                asset = e[role]
                path = a.dataset/asset['path']
                if path not in cache:
                    cache[path] = sha256(path)
                if cache[path] != asset['sha256']:
                    raise ValueError(f'asset digest mismatch: {path}')
                values[role] = load_signal(path,16000)
            s = fftconvolve(values['dry']*e['dry_scale'], values['near_rir']*e['near_scale'])
            h = values['feedback_rir']*e['feedback_scale']
            if e['id'] in extremes:
                actual = load_scene(a,name,e,dtype=torch.float64)
                assert len(s)==e['target_samples'] and np.allclose(actual.target.numpy(),s,atol=1e-10)
                np.testing.assert_array_equal(actual.feedback_ir.numpy(),h)
                checks['target_checks'].append(dict(id=e['id'], length=len(s),peak=float(abs(s).max()),
                         max_error=float(abs(s-actual.target.numpy()).max())))
            item = {k:e[k] for k in ('id','ir_id','room_id','speaker_id','gain','delay_samples')}
            item.update(levels(s,h,e['delay_samples'],e['gain']),path_sha256=e['feedback_rir']['sha256'])
            item['stratum'] = int(np.searchsorted([0,3,9],item['delta'],side='right'))
            panel.append(item)
        panel.sort(key=lambda e:hashlib.sha256(f"{SEED}{split}{e['id']}".encode()).digest())
        chosen = []
        for b in range(4):
            group = [e for e in panel if e['stratum']==b]
            unique = {e['room_id']:e for e in reversed(group)}
            diverse = sorted(unique.values(),key=lambda e:hashlib.sha256(f"{SEED}{split}{e['id']}".encode()).digest())
            wanted = 4 if split=='train' else 8
            chosen.extend((diverse+[e for e in group if e not in diverse])[:wanted])
        assert len(chosen)==(16 if split=='train' else 32)
        cohorts[split] = chosen
        populations[split]=panel
        save(a.out/'data_checks.json',checks)
    save(a.out/'cohorts.json',cohorts)
    save(a.out/'bypass.json',populations)
    freq = np.fft.rfftfreq(65536,1/16000)
    _, hp = sosfreqz(SOS,worN=freq,fs=16000)
    rir_rows=[]
    for ir in assets['irs']:
        if ir['split']=='test':
            continue
        mat = loadmat(a.dataset.parent/'RIR1201'/ir['file'],simplify_cells=True)
        for role, field in PATHS.items():
            raw = mat[field]
            converted,q = convert_ir(raw,ir['target_rt60'])
            cached = np.load(a.dataset/ir[role]['path'])
            response = np.abs(np.fft.rfft(cached,65536))
            row = {k:ir[k] for k in ('id','split','generator','rt_bin','distance_band')}
            row.update(role=role,peak_hz=freq[response.argmax()],cache_error=float(abs(converted-cached).max()),
                       hp_peak_reduction_db=20*np.log10(response.max()/(response*abs(hp)).max()))
            for lo,hi in [(0,80),(80,125),(125,6000),(6000,8001)]:
                row[f'peak_{lo}_{hi}_db']=20*np.log10(response[(freq>=lo)&(freq<hi)].max())
            row.update({k:q[k] for k in ('retained_samples','max_error_db','p95_error_db','worst_frequency_hz')})
            rir_rows.append(row)
    with (a.out/'rir_rows.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,rir_rows[0]);w.writeheader();w.writerows(rir_rows)


def load_scene(a,name,e,**kwargs):
    return Manifest.load_scene(SimpleNamespace(path=a.dataset/name,sample_rate=16000),e,**kwargs)


def load_model(a,ep):
    cfg = ProcessorConfig(**read(a.run/'config.json')['processor'])
    ck = torch.load(a.run/f'epoch-{ep:04}/checkpoint.pt',map_location='cpu',weights_only=True)
    assert ck['processor_config']==cfg.to_dict()
    model=Processor(cfg)
    model.load_state_dict(ck['model'])
    return model.eval()


class Bypass(Processor):
    """Identity spectra with the same WOLA, delay, FIR and event policy."""
    def step_with_trace(self,y,state,*,playback_reference,active):
        return torch.where(active[:,None],y,0),state,{'gain':torch.zeros_like(y)}


def scores(result, scenes, tag):
    rows=[]
    for i,s in enumerate(scenes):
        event=result.events[i]
        n=len(s.target)
        bad=result.bad[i]
        failed=bool(event or bad)
        row=dict(id=s.id,group=tag,gain=s.gain,target_samples=n,failed=failed,
                 trigger_sample=event['sample'] if event else None,nonfinite=bad,
                 reason=event['reason'] if event else None,tail_failure=bool(event and event['sample']>=n),
                 points=result.counts[i],retained=result.retained[i],prefix_loss=result.common_prefix_losses[i],
                 duration_fraction=0 if bad else event['sample']/(n+32000) if event else 1,
                 tail_db=None,feedback_rms=None)
        if not failed:
            out=result.output[i,64:]
            row.update(audio_quality(out[:n],s.target))
            row.update(tail_metrics(out.detach().numpy(),result.feedback[i].detach().numpy(),s.target.numpy()))
            row['feedback_rms']=float(result.feedback[i,n:n+32000].double().square().mean().sqrt())
        rows.append(row)
    return rows


def panel_scenes(a,split):
    name=FILES[split]
    entries={e['id']:e for e in read(a.dataset/name)['entries'] if e['split']==split}
    return [load_scene(a,name,entries[c['id']]) for c in read(a.out/'cohorts.json')[split]]


def scenario(s,tag):
    if tag=='Z':
        return replace(s,gain=0.,feedback_ir=torch.zeros_like(s.feedback_ir[:1]))
    if tag=='R02':
        return replace(s,gain=.2*s.gain)
    if tag=='H':
        h=sosfilt(SOS,np.pad(s.feedback_ir.double().numpy(),(0,2000)))
        if abs(h[-1000:]).max()>1e-10:
            raise ValueError('HP80 tail insufficient')
        return replace(s,feedback_ir=s.feedback_ir.new_tensor(h[:-1000].copy()))
    return s


@torch.no_grad()
def evaluate(model,scenes,tag):
    batch=[scenario(s,tag) for s in scenes]
    r=run_parallel(model,batch,64,minimum=[128]*len(batch),detector_config=DetectorConfig(),
                   observation_samples=32000,allow_nonfinite=True)
    return scores(r,batch,tag)


@torch.no_grad()
def fixed_metrics(model,scenes):
    fixed=prepare_fixed_input(scenes,64)
    _,_,output,_=run_fixed_input(model,fixed)
    rows=[]
    for i,s in enumerate(scenes):
        ix=slice(1,len(s.target)//64)
        y=fixed.microphone[i,ix]; target=fixed.target[i,ix]
        truth=y-target; estimate=y-output[i,ix]
        norm=torch.linalg.vector_norm
        rows.append(dict(id=s.id,group='F',residual=float(norm(truth-estimate)/norm(truth)),
                         amplitude=float(norm(estimate)/norm(truth)),
                         cosine=float((estimate.conj()*truth).real.sum()/(norm(estimate)*norm(truth)))))
    return rows


def replay(a):
    scenes=panel_scenes(a,'validation')
    folder=a.out/'replay'
    folder.mkdir(exist_ok=True)
    for ep in (9,15,'bypass'):
        model=load_model(a,ep) if ep!='bypass' else Bypass(ProcessorConfig(bins=65)).eval()
        for mode in (('R','H','R02','Z','F') if ep!='bypass' else ('R','H','R02')):
            for j in range(0,len(scenes),4):
                path=folder/f'{ep}-{mode}-{j:02}.json'
                if path.exists():
                    continue
                batch=scenes[j:j+4]
                rows=fixed_metrics(model,batch) if mode=='F' else evaluate(model,batch,mode)
                save(path,[dict(r,epoch=ep) for r in rows])
            print('replayed',ep,mode,flush=True)


def make_schedule(cohort,seed):
    rng=np.random.default_rng(seed)
    groups=[]
    for cycle in range(10):
        order=rng.permutation(len(cohort))
        for offset in range(0,16,4):
            slots=[]
            for j,idx in enumerate(order[offset:offset+4]):
                scene=cohort[idx]
                slot=(j+cycle)%4
                q=float(rng.uniform(*[(-9,-3),(-3,0),(0,3)][slot])) if slot<3 else None
                req=10**((q-scene['delta1'])/20) if q is not None else scene['gain']
                actual=float(np.clip(req,.1,3)) if q is not None else req
                slots.append(dict(id=scene['id'],slot=slot,q=q,requested=req,actual=actual,
                    clipped=req!=actual,delta=scene['delta1']+20*np.log10(actual),
                    F=scene['F1']+20*np.log10(actual)))
            groups.append(slots)
    return groups


def pilot(a):
    from main import minimum_training_samples
    from src.optimization import guard_gradients
    from src.training import branch_gradients
    torch.backends.mkldnn.enabled=False
    cohort=read(a.out/'cohorts.json')['train']
    scenes=panel_scenes(a,'train')
    lookup={s.id:s for s in scenes}
    panel=scenes[::4]
    val=panel_scenes(a,'validation')
    folder=a.out/'pilot'
    folder.mkdir(exist_ok=True)
    schedules={seed:make_schedule(cohort,seed) for seed in (SEED,SEED+1)}
    schedule_path=a.out/'schedule.jsonl'
    if not schedule_path.exists():
        with schedule_path.open('x') as f:
            for seed,steps in schedules.items():
                for step,slots in enumerate(steps,1):
                    print(json.dumps(dict(seed=seed,step=step,slots=slots)),file=f)
    arms=[(SEED,'fixed'),(SEED,'low')]+[(s,arm) for s in schedules for arm in ('A','B')]
    if getattr(a,'complex_arm',False):
        arms=[(s,'C') for s in schedules]
    for seed,arm in arms:
        learning=arm in ('fixed','low')
        path=folder/f'{seed}-{arm}'
        path.mkdir(exist_ok=True)
        model=load_model(a,9)
        opt=torch.optim.Adam(model.parameters(),lr=1e-4)
        complex_weight=0.
        if arm=='C':
            calibration=folder/'complex-weight.json'
            if not calibration.exists():
                batch=[replace(lookup[e['id']],gain=e['actual']) for e in schedules[SEED][0]]
                kwargs=dict(minimum=[minimum_training_samples(model.config,64,s.delay) for s in batch],
                            detector_config=DetectorConfig())
                with torch.no_grad():
                    mag=run_parallel(model,batch,64,**kwargs)
                    both=run_parallel(model,batch,64,complex_weight=1.,**kwargs)
                c=sum(mag.counts)
                if not c: raise ValueError('empty calibration batch')
                m=mag.numerators.sum().item()/c
                z=(both.numerators-mag.numerators).sum().item()/c
                save(calibration,dict(mag=m,complex=z,weight=.1*m/max(z,1e-12),
                                     ids=[s.id for s in batch],points=c))
            complex_weight=read(calibration)['weight']
        ckpath=path/'resume.pt'
        step=offset=0
        if ckpath.exists():
            ck=torch.load(ckpath,map_location='cpu',weights_only=True)
            if ck['seed']!=seed or ck['schedule_sha256']!=sha256(schedule_path):
                raise ValueError(f'schedule or seed differs from {ckpath}; use a new output directory')
            model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
            step,offset=ck['step'],ck['offset']
            if read(path/f'train-{offset:03}.json')['step']!=step:
                raise ValueError(f'checkpoint and training record disagree: {ckpath}')
            torch.set_rng_state(ck['rng'])
        end=20 if learning else 40
        while True:
            validate_at=(0,5,10,20) if learning else (0,10,20,30,40)
            result=path/f'val-{step:02}.json'
            if step in validate_at and not result.exists():
                model.eval()
                if learning:
                    rows=fixed_metrics(model,panel)+evaluate(model,panel,'Z')+evaluate(model,panel,'R02')
                else:
                    rows=[r for j in range(0,len(val),4) for tag in ('R','Z')
                          for r in evaluate(model,val[j:j+4],tag)]
                save(result,rows)
            if step==end:
                break
            if learning:
                batch=panel if arm=='fixed' else [scenario(s,'R02') for s in panel]
            else:
                slots=schedules[seed][offset%40]
                batch=[replace(lookup[e['id']],gain=e['actual'] if arm in ('B','C') else .2*lookup[e['id']].gain)
                       for e in slots]
            model.train()
            opt.zero_grad(set_to_none=True)
            tick=time.monotonic()
            if arm=='fixed':
                fixed=prepare_fixed_input(batch,64)
                n,c,output,_=run_fixed_input(model,fixed)
                loss=n/c
                del n,output
                detail=[dict(id=s.id,gain=s.gain,points=(len(s.target)//64-1)*65) for s in batch]
            else:
                r=run_parallel(model,batch,64,minimum=[minimum_training_samples(model.config,64,s.delay)
                    for s in batch],detector_config=DetectorConfig(),complex_weight=complex_weight)
                c=sum(r.counts)
                detail=[dict(id=s.id,gain=s.gain,retained=r.retained[i],points=r.counts[i],
                        event=r.events[i],post_return_frames=max(0,r.retained[i]//64-(s.delay+64)//64-1)
                        if r.counts[i] else 0) for i,s in enumerate(batch)]
                if c:
                    loss=r.numerators.sum()/c
                del r
            offset+=1
            if c:
                loss.backward()
                grads=branch_gradients(model)
                guard=guard_gradients(model,10)
                opt.step()
                step+=1
                record=dict(step=step,attempt=offset,loss=loss.item(),points=c,branches=grads,guard=guard,
                            scenes=detail,seconds=time.monotonic()-tick)
                del loss
            else:
                record=dict(step=step,attempt=offset,points=0,scenes=detail)
            save(path/f'train-{offset:03}.json',record)
            tmp=path/'pending.pt'
            torch.save(dict(step=step,offset=offset,model=model.state_dict(),optimizer=opt.state_dict(),
                            rng=torch.get_rng_state(),seed=seed,schedule_sha256=sha256(schedule_path)),tmp)
            tmp.replace(ckpath)
            print(seed,arm,step,offset,flush=True)
            if offset>2*end and step<end:
                raise RuntimeError('insufficient usable training prefixes')



def replay_groups(a):
    result={}
    for f in sorted((a.out/'replay').glob('*.json')):
        ep,mode,_=f.stem.split('-')
        result.setdefault((ep,mode),[]).extend(read(f))
    return result


def screen(a,arm):
    """Prespecified direct contrasts against A and the shared initialization."""
    results=[]
    for seed in (SEED,SEED+1):
        folder=a.out/'pilot'
        paths=[folder/f'{seed}-{other}'/f'val-{step:02}.json' for other,step in
               [('A',40),('A',0),(arm,40)]]
        if not all(p.exists() for p in paths):
            return dict(eligible=False,status='pending pilot evaluation',seeds=results)
        def stats(path):
            rows=read(path)
            raw=[r for r in rows if r['group']=='R']
            zero=[r for r in rows if r['group']=='Z' and not r['failed']]
            if len(raw)!=32 or len(zero)!=32:
                raise ValueError('incomplete screen')
            return dict(q=quality_summary(raw)['audio_qualified_sentences'],
                        failed=sum(r['failed'] for r in raw),level=float(np.median([r['output_level_db'] for r in zero])),
                        quiet=sum(r['output_level_db']< -12 for r in zero),
                        suspects=sum(bool(r.get('sustained_candidate')) for r in raw),
                        duration=float(np.median([r['duration_fraction'] for r in raw])))
        base,start,candidate=map(stats,paths)
        acceptable=all(candidate['q']>=b['q'] and candidate['failed']<=b['failed']
                       and candidate['level']>=b['level']-1 and candidate['quiet']<=b['quiet']
                       for b in (base,start))
        results.append(dict(seed=seed,A=base,initial=start,candidate=candidate,acceptable=acceptable,
                            tail_review_required=any(candidate['suspects']>b['suspects'] for b in (base,start)),
                            net=min(candidate['q']-b['q'] for b in (base,start))))
    eligible=all(r['acceptable'] for r in results) and max(r['net'] for r in results)>=2
    if eligible and any(r['tail_review_required'] for r in results):
        return dict(eligible=False,status='count gate passed; review tail candidates before confirmation',seeds=results)
    return dict(eligible=eligible,status='passed' if eligible else 'did not pass 32-scene count gate',seeds=results)


def confirm(a):
    torch.backends.mkldnn.enabled=False  # same CPU backend as pilot validation
    screening={arm:screen(a,arm) for arm in ('B','C')}
    save(a.out/'screen.json',screening)
    allowed=[arm for arm,row in screening.items() if row['eligible']]
    if not allowed:
        print('No candidate qualified for 1000-scene confirmation.')
        return
    entries=[e for e in read(a.dataset/FILES['validation'])['entries'] if e['split']=='validation']
    assert len(entries)==1000
    folder=a.out/'confirm'
    folder.mkdir(exist_ok=True)
    for label in ['epoch9','epoch15']+[f'{seed}-{arm}' for seed in (SEED,SEED+1) for arm in ['A',*allowed]]:
        model=load_model(a,15 if label=='epoch15' else 9)
        if not label.startswith('epoch'):
            ck=torch.load(a.out/'pilot'/label/'resume.pt',map_location='cpu',weights_only=True)
            assert ck['step']==40
            model.load_state_dict(ck['model'])
        for j in range(0,1000,4):
            path=folder/f'{label}-{j:04}.json'
            if path.exists():continue
            batch=[load_scene(a,FILES['validation'],e) for e in entries[j:j+4]]
            save(path,[r for tag in ('R','Z') for r in evaluate(model,batch,tag)])
    # Resample rooms to preserve dependence between utterances sharing a path.
    labels=['epoch9','epoch15']+[f'{seed}-{arm}' for seed in (SEED,SEED+1) for arm in ['A',*allowed]]
    raw={label:{} for label in labels}
    zero={label:{} for label in labels}
    for label in labels:
        for path in folder.glob(f'{label}-*.json'):
            for r in read(path):
                dest=raw if r['group']=='R' else zero
                dest[label][r['id']]=r
        if len(raw[label])!=1000 or len(zero[label])!=1000:
            raise ValueError(f'incomplete confirmation for {label}')
    assets=read(a.dataset/'assets.json')
    generators={r['id']:r['generator'] for r in assets['irs']}
    details=[]
    for seed in (SEED,SEED+1):
        for arm in allowed:
            label=f'{seed}-{arm}'
            for control in ('epoch9',f'{seed}-A','epoch15'):
                old,new=raw[control],raw[label]
                room_counts={}
                generator_counts={}
                for entry in entries:
                    i=entry['id']
                    diff=int(audio_qualified(new[i]))-int(audio_qualified(old[i]))
                    for table,key in ((room_counts,entry['room_id']),
                                      (generator_counts,generators[entry['ir_id']])):
                        pair=table.setdefault(key,[0,0])
                        pair[0]+=diff
                        pair[1]+=1
                counts=np.array(list(room_counts.values()))
                rng=np.random.default_rng(SEED)
                draws=counts[rng.integers(len(counts),size=(5000,len(counts)))].sum(1)
                def changes(check):
                    return dict(gained=[i for i in new if check(new[i]) and not check(old[i])],
                                lost=[i for i in new if check(old[i]) and not check(new[i])])
                details.append(dict(candidate=label,control=control,rooms=len(counts),
                    qualified=changes(audio_qualified),complete=changes(lambda r:not r['failed']),
                    cost_change=quality_summary(list(new.values()))['bounded_audio_cost']
                        -quality_summary(list(old.values()))['bounded_audio_cost'],
                    qualified_rate_difference_ci95=np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist(),
                    by_generator_net_and_size=generator_counts))
    save(a.out/'confirmation-pairs.json',details)


def report(a):
    groups=replay_groups(a)
    def fmt(v):
        return '—' if v is None else f'{v:.3f}'
    def summary(rows):
        return dict(n=len(rows),failed=sum(r['failed'] for r in rows),
                    tail=sum(r.get('tail_failure',False) for r in rows),
                    suspect=sum(bool(r.get('sustained_candidate')) for r in rows),
                    scored=sum(r.get('output_level_db') is not None for r in rows),
                    **quality_summary(rows))
    lines=['# 闭环实验报告','',
       '| 组别 | 总数 | 失败 | 尾期失败 | 合格 | 有界代价 | 关反馈电平中位数 dB | 尾段疑似持续峰 / 可评 |',
       '|---|---:|---:|---:|---:|---:|---:|---:|']
    hist=read(a.out/'rerank.json') if (a.out/'rerank.json').exists() else {}
    events=read(a.out/'history.json')['epochs'] if (a.out/'history.json').exists() else {}
    for r in hist.get('epochs',[]):
        ep=r['epoch']
        if ep not in (9,15):continue
        n=r['audio_total_sentences']
        tail=events.get(str(ep),{}).get('in_tail','—')
        lines.append(f"| 历史 {ep} | {n} | {round(n*r['failure_rate'])} | {tail} | {r['audio_qualified_sentences']} | {r['bounded_audio_cost']:.6f} | — | — |")
    progress={'P0':{'reranked_epochs':len(hist.get('epochs',[])),
                    'assets_checked':(a.out/'data_checks.json').exists()},
              'P1':{'parity':(a.out/'parity.json').exists()},
              'P2':{'rows':{f'{ep}/{mode}':len(rows) for (ep,mode),rows in groups.items()}},'P3':{}}
    paired=[]
    for (ep,mode),rows in groups.items():
        paired.extend(rows)
        if mode=='F':continue
        q=summary(rows)
        ze=[r['output_level_db'] for r in groups.get((ep,'Z'),[]) if not r['failed']]
        lines.append(f"| {ep} {mode} | {len(rows)} | {q['failed']} | {q['tail']} | {q['audio_qualified_sentences']} | {q['bounded_audio_cost']:.4f} | {fmt(np.median(ze) if ze else None)} | {q['suspect']} / {q['scored']} |")
    for file in sorted((a.out/'pilot').glob('*/val-40.json')):
        rows=read(file)
        raw=[r for r in rows if r['group']=='R']
        zero=[r['output_level_db'] for r in rows if r['group']=='Z' and not r['failed']]
        q=summary(raw)
        lines.append(f"| {file.parent.name} 第40步 | {len(raw)} | {q['failed']} | {q['tail']} | {q['audio_qualified_sentences']} | {q['bounded_audio_cost']:.4f} | {fmt(np.median(zero) if zero else None)} | {q['suspect']} / {q['scored']} |")
    lines+=['','R 为原增益，R02 为 0.2 倍，H 只在反馈支路串联二阶 80 Hz 高通，Z 为关反馈。F 单次回传仅比较频谱残差。32 条为按增长量均衡抽取的固定小组。疑似峰为旁路诊断，缺测项不作阴性。']
    notes=a.out/'analysis-notes.md'
    if notes.exists():
        lines+=['',notes.read_text(encoding='utf-8').strip()]
    lines+=['','## 单次回传与可学习性','']
    for (ep,mode),rows in groups.items():
        if mode=='F':
            lines.append(f"- epoch {ep}，{len(rows)} 条。残差比中位数 {np.median([r['residual'] for r in rows]):.3f}，优于直通 {sum(r['residual']<1 for r in rows)} 条。")
    for folder in sorted((a.out/'pilot').glob('*')):
        if not folder.is_dir():continue
        train=[read(f) for f in sorted(folder.glob('train-*.json'))]
        vals=sorted(folder.glob('val-*.json'))
        progress['P3'][folder.name]=dict(updates=train[-1]['step'] if train else 0,evaluations=[p.stem for p in vals])
        if vals:
            metrics=[]
            for file in vals:
                rows=read(file)
                fixed=[r['residual'] for r in rows if r['group']=='F']
                raw=[r for r in rows if r['group']=='R']
                measure=fmt(np.median(fixed)) if fixed else str(quality_summary(raw)['audio_qualified_sentences'])
                metrics.append(f'{file.stem[4:]}={measure}')
            lines.append(f"- {folder.name}，{len(train)} 次尝试。各评估步的"+('固定输入残差比中位数' if fixed else '原增益合格数')+'：'+', '.join(metrics)+'。')
    if paired:
        with (a.out/'paired.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,sorted(set().union(*(r.keys() for r in paired))));w.writeheader();w.writerows(paired)
    progress['P4']={arm:screen(a,arm) for arm in ('B','C')}
    decision=a.out/'complex-decision.json'
    if decision.exists() and not read(decision)['run_C']:
        progress['P4']['C']['status']='根据 B 组有效前缀及固定输入残差，未启动 C 组'
    save(a.out/'progress.json',progress)
    lines+=['','## 筛选状态','']+[f"- {arm}：{r['status']}。" for arm,r in progress['P4'].items()]
    for arm,r in progress['P4'].items():
        for seed in r['seeds']:
            base,trial=seed['A'],seed['candidate']
            lines.append(f"- {seed['seed']}，{arm} 对 A：合格 {base['q']} → {trial['q']}，失败 {base['failed']} → {trial['failed']}，关反馈电平 {base['level']:.2f} → {trial['level']:.2f} dB，有效时长比例中位数 {base['duration']:.3f} → {trial['duration']:.3f}。")
    contrasts=[]
    for seed in (SEED,SEED+1):
        for left,right in [('A','B'),('B','C')]:
            paths=[a.out/'pilot'/f'{seed}-{label}'/'val-40.json' for label in (left,right)]
            if not all(p.exists() for p in paths):continue
            old,new=({r['id']:r for r in read(p) if r['group']=='R'} for p in paths)
            if old.keys()!=new.keys() or len(old)!=32:raise ValueError('unpaired pilot evaluation')
            common=[k for k in new if not old[k]['failed'] and not new[k]['failed']]
            gained=[k for k in new if audio_qualified(new[k]) and not audio_qualified(old[k])]
            lost=[k for k in new if audio_qualified(old[k]) and not audio_qualified(new[k])]
            contrasts.append(dict(seed=seed,control=left,candidate=right,gained=gained,lost=lost,
                common_completed=common,mean_paired_change={key:float(np.mean([new[i][key]-old[i][key]
                    for i in common])) if common else None for key in ('output_level_db','normalized_audio_rmse','tail_db')}))
            lines.append(f"- {seed}，{right} 对 {left} 新增合格 {len(gained)} 条、丢失 {len(lost)} 条，双方共同完成 {len(common)} 条。")
    if contrasts:save(a.out/'pilot-pairs.json',contrasts)
    schedule_file=a.out/'schedule.jsonl'
    if schedule_file.exists() and (a.out/'cohorts.json').exists():
        cohort={r['id']:r for r in read(a.out/'cohorts.json')['train']}
        schedules={(r['seed'],r['step']):r['slots'] for line in schedule_file.read_text().splitlines()
                   if (r:=json.loads(line))}
        supervision={}
        for folder in sorted((a.out/'pilot').glob('*')):
            if not folder.is_dir():continue
            seed,arm=folder.name.split('-')
            if arm not in ('A','B','C'):continue
            bins={}
            for f in sorted(folder.glob('train-*.json')):
                record=read(f)
                slots=schedules[int(seed),(record['attempt']-1)%40+1]
                for slot,s in zip(slots,record['scenes'],strict=True):
                    if slot['id']!=s['id']:raise ValueError('training schedule diverged')
                    delta=cohort[s['id']]['delta1']+20*np.log10(s['gain'])
                    band=['<-3','[-3,0)','[0,3)','>=3'][int(np.searchsorted([-3,0,3],delta,side='right'))]
                    b=bins.setdefault(band,dict(scenes=0,triggered=0,skipped=0,clipped=0,points=0,
                                              retained_samples=0,possible_post_return_points=0))
                    b['scenes']+=1
                    b['triggered']+=int(s['event'] is not None)
                    b['skipped']+=int(s['points']==0)
                    b['clipped']+=int(arm!='A' and slot['clipped'])
                    b['points']+=s['points']
                    b['retained_samples']+=s['retained']
                    b['possible_post_return_points']+=65*s['post_return_frames']
            supervision[folder.name]=bins
        save(a.out/'supervision.json',supervision)
    lines+=['','CPU float32 实测；历史环境为 Linux CUDA。复跑入口见 commands.ps1，逐条数据见 paired.csv、replay/、pilot/；进度以 progress.json 为准。']
    (a.out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=['prepare','replay','pilot','confirm','report'])
    p.add_argument('--dataset',type=Path,default=Path('data/aishell1_speaker_disjoint_v1'))
    p.add_argument('--run',type=Path,default=Path('experiments/formal-curriculum-v1'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--complex-arm',action='store_true',help='Run matched C after B has eligible prefixes')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    globals()[a.stage](a)


if __name__=='__main__':
    main()
