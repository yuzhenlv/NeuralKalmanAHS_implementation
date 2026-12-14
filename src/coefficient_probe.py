"""Known scalar path, held-out scalar fit and unchanged online KF diagnostics."""
import argparse
from dataclasses import replace
import json
import msvcrt
from pathlib import Path
import traceback
from types import SimpleNamespace

import numpy as np
import torch

from src.ahs_experiment import load_scene, read, save
from src.audio.torch_stream import TorchStream
from src.data.manifest import sha256
from src.models.processor import Processor, ProcessorConfig
from src.offline_pretraining import prepare_fixed_input


def fit_real_coefficient(reference, desired):
    """Least-squares real scalar, over the supplied training points only."""
    x, d = reference.to(torch.complex128), desired.to(torch.complex128)
    power = x.abs().square().sum()
    if power <= 1e-24:
        raise ValueError('insufficient reference energy')
    return float((x.conj()*d).real.sum()/power)


def score(error, target, feedback, indices):
    e, s, b = (v[indices].to(torch.complex128) for v in (error,target,feedback))
    norm = torch.linalg.vector_norm
    bn, sn = float(norm(b)), float(norm(s))
    return dict(frames=len(indices), residual_ratio=float(norm(e-s))/bn if bn>1e-12 else None,
                target_relative_error=float(norm(e-s))/sn if sn>1e-12 else None,
                complex_mae=float((e-s).abs().mean()))


def offline_controls(batch, coefficient):
    y, x, s = (v[0] for v in (batch.microphone,batch.playback,batch.target))
    valid = torch.arange(1,int(batch.lengths[0])//batch.hop)
    cut = len(valid)//2
    train, heldout = valid[:cut],valid[cut:]
    if not len(train) or not len(heldout):
        raise ValueError('insufficient complete frames')
    fitted = fit_real_coefficient(x[train],(y-s)[train])
    blind = fit_real_coefficient(x[train],y[train])
    coefficients = dict(known=coefficient, supervised_fit=fitted, microphone_fit=blind)
    metrics = {}
    for name,c in coefficients.items():
        e = y-c*x
        metrics[name] = dict(coefficient=c,coefficient_error=c-coefficient,
                            full=score(e,s,y-s,valid),heldout=score(e,s,y-s,heldout))
    correlation = fit_real_coefficient(x[train],s[train])
    metrics['fit_bias_identity'] = dict(measured=blind-fitted,
                                        source_correlation_term=correlation,
                                        error=abs(blind-fitted-correlation))
    return metrics,valid,heldout


@torch.no_grad()
def replay_kf(model,batch,coefficient):
    """Read traces without changing the processor or its update ordering."""
    state=model.initial_state(1)
    rows=[]
    output=[]
    scale=model.config.spectrum_scale
    for m in range(batch.target.shape[1]):
        y,x,s=(v[:,m] for v in (batch.microphone,batch.playback,batch.target))
        active=m<(batch.lengths+batch.hop-1)//batch.hop+1
        e,state,t=model.step_with_trace(y,state,playback_reference=x,active=active)
        r,k,w=(t[key] for key in ('reference_used','gain','weight_read'))
        a=model.config.transition
        # e = s + r(c-w) + mismatch, all in internal spectral units.
        mismatch=y/scale-s/scale-coefficient*r
        source_push=a*k*s/scale
        corrected=a*(1-k*r)*(w-coefficient)
        shrink=torch.full_like(w,(a-1)*coefficient)
        predicted=corrected+shrink+source_push+a*k*mismatch
        row=dict(Y=y,X=x,S=s,E=e,W=w,W_next=t['weight_written'],
                 P=t['variance_read'],K=k,R_internal=r,
                 source_update=source_push,contraction=corrected,
                 identity_error=t['weight_written']-coefficient-predicted)
        rows.append({key:v[0].cpu().numpy() for key,v in row.items()})
        output.append(e[0])
    arrays={key:np.stack([r[key] for r in rows]) for key in rows[0]}
    return torch.stack(output),arrays


def reconstruct(spectra,hop=64):
    stream=TorchStream(hop)
    state=stream.initial_state(1,device=spectra.device,dtype=spectra.real.dtype)
    rows=[]
    for e in spectra:
        block,state=stream.synthesise(e[None],state)
        rows.append(block[0])
    return torch.cat(rows)


def report(out,status,error=None):
    rows=[read(p) for p in sorted(out.glob('scene-*.json'))]
    save(out/'progress.json',dict(status=status,completed_scenes=len(rows),total_scenes=4,error=error))
    lines=['# 已知系数、单系数拟合与 KF 更新对照','',
           '四句训练语音，沿用上一轮零延迟短脉冲、增益、外部延迟与全局谱尺度。前半段完整帧拟合，后半段评估。',
           '已知系数与监督拟合使用真实反馈，仅作诊断。microphone_fit 直接拟合麦克风，可揭示目标语音与播放参考相关造成的偏置。',
           '', '| 场景 | 方法 | 系数 / 初始化 | 后半段残差比 |',
           '|---|---|---:|---:|']
    for row in rows:
        for name in ('known','supervised_fit','microphone_fit'):
            r=row['controls'][name]
            lines.append(f"| {row['id']} | {name} | {r['coefficient']:.7f} | {r['heldout']['residual_ratio']:.7g} |")
        for name,r in row['kf'].items():
            lines.append(f"| {row['id']} | {name} | {r['initial_coefficient']:.7f} | {r['heldout']['residual_ratio']:.7g} |")
    lines+=['',f'状态：{status}。','',
            '残差比为 ||E−S||/||Y−S||，小于 1 才优于直通。零参考能量或零目标能量的指标记为空。',
            'KF 使用上一轮两个种子的第 0/40 步权重。额外的 true_init 使用第 40 步权重，仅把初始滤波系数设为真实值。',
            '每条 KF 轨迹包含 Y/X/S/E/W/P/K 及更新分解，首三帧另存。source_update 表示 A K S/scale；它较大时只表示语音驱动更新，不能单凭其大小证明偏置来源。',
            'run.json 固化输入和源码哈希，scene-*.json 是可恢复的完成单元，complete.json 标记全实验结束。']
    if rows and len(rows)==4:
        oracle=max(r['controls']['known']['heldout']['residual_ratio'] for r in rows)
        fit=max(r['controls']['supervised_fit']['heldout']['residual_ratio'] for r in rows)
        lines += ['',f'已知系数与监督拟合的后半段最大残差比分别为 {oracle:.7g}、{fit:.7g}。']
        for name in rows[0]['kf']:
            values=[r['kf'][name]['heldout']['residual_ratio'] for r in rows]
            lines.append(f'{name} 后半段残差比中位数 {np.median(values):.6f}，低于 1 的场景 {sum(v<1 for v in values)}/4。')
    if error:
        lines += ['',error]
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run(args):
    parent=read(args.parent/'run.json')
    manifest=args.dataset/'manifest-epoch-0015.json'
    entries={e['id']:e for e in read(manifest)['entries'] if e['split']=='train'}
    paths={r['id']:r for r in read(args.parent/'paths-short_zero.json')}
    inputs=[manifest,args.parent/'run.json',args.parent/'paths-short_zero.json']
    checkpoints={}
    for seed in parent['seeds']:
        for step in (0,40):
            path=args.parent/f'{seed}-short_zero'/f'weights-{step:03}.pt'
            checkpoints[seed,step]=path
            inputs.append(path)
    selected=[entries[i] for i in parent['train_ids']]
    for e in selected:
        for role in ('dry','near_rir','feedback_rir'):
            path=args.dataset/e[role]['path']
            if sha256(path)!=e[role]['sha256']:
                raise ValueError(f'asset mismatch {path}')
            inputs.append(path)
    config=dict(train_ids=parent['train_ids'],seeds=parent['seeds'],torch=torch.__version__,
                precision='float32 replay; complex128 scalar fit and metrics',
                input_sha256={str(p):sha256(p) for p in inputs},
                source_sha256={str(p):sha256(p) for p in [Path('main.py'),*Path('src').rglob('*.py')]},
                policy='first half complete frames fit, second half score; real scalar closed-form LS')
    if (args.out/'run.json').exists():
        if read(args.out/'run.json')!=config:
            raise ValueError('input or source changed; use a fresh output directory')
    else:
        save(args.out/'run.json',config)
    report(args.out,'running')
    folder=args.out/'traces'
    folder.mkdir(exist_ok=True)
    for index,e in enumerate(selected):
        result=args.out/f'scene-{index:02}.json'
        if result.exists():
            continue
        scene=load_scene(SimpleNamespace(dataset=args.dataset),manifest.name,e)
        # Match the actual float32 pulse tensor used by the previous experiment.
        pulse=scene.feedback_ir.new_tensor([paths[scene.id]['coefficient']])
        scene=replace(scene,feedback_ir=pulse)
        c=float(pulse[0])
        batch=prepare_fixed_input([scene],64)
        controls,valid,heldout=offline_controls(batch,c)
        y,x,s=(v[0] for v in (batch.microphone,batch.playback,batch.target))
        waveform=reconstruct(y-c*x)[64:64+len(scene.target)]
        error=float(torch.linalg.vector_norm((waveform-scene.target).double())/
                    torch.linalg.vector_norm(scene.target.double()))
        if controls['known']['full']['residual_ratio']>1e-5 or error>1e-5:
            raise AssertionError(f'known path reconstruction failed: {scene.id}')
        data=dict(id=scene.id,coefficient=c,controls=controls,waveform_relative_error=error,kf={})
        np.savez_compressed(folder/f'{index:02}-fixed.npz',Y=y.numpy(),X=x.numpy(),S=s.numpy(),
                            target=scene.target.numpy(),oracle_waveform=waveform.numpy())
        for seed in parent['seeds']:
            for step,initial in ((0,0.),(40,0.),(40,c)):
                checkpoint=torch.load(checkpoints[seed,step],map_location='cpu',weights_only=True)
                cfg=replace(ProcessorConfig(**checkpoint['processor_config']),initial_weight_real=initial)
                model=Processor(cfg).eval()
                model.load_state_dict(checkpoint['model'])
                output,arrays=replay_kf(model,batch,c)
                if not torch.isfinite(output).all():
                    raise FloatingPointError('nonfinite KF output')
                name=f'{seed}-step{step:02}'+('-true_init' if initial else '')
                np.savez_compressed(folder/f'{index:02}-{name}.npz',**arrays)
                np.savez_compressed(folder/f'{index:02}-{name}-first3.npz',
                                    **{k:v[:3] for k,v in arrays.items()})
                power=np.abs(arrays['X'][heldout.numpy()].astype(np.complex128))**2
                weight=arrays['W'][heldout.numpy()].astype(np.complex128)
                metric=dict(initial_coefficient=initial,full=score(output,s,y-s,valid),
                            heldout=score(output,s,y-s,heldout),
                            weighted_coefficient_rmse=float(np.sqrt(np.sum(power*abs(weight-c)**2)/power.sum())),
                            update_identity_max_error=float(abs(arrays['identity_error']).max()))
                data['kf'][name]=metric
        save(result,data)
        report(args.out,'running')
        print('completed scene',index,scene.id,flush=True)
    report(args.out,'complete')
    save(args.out/'complete.json',dict(status='complete',scenes=4,kf_replays=24))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--parent',type=Path,default=Path('experiments/path-learnability-20261214'))
    parser.add_argument('--dataset',type=Path,default=Path('data/aishell1_speaker_disjoint_v1'))
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled=False
    torch.use_deterministic_algorithms(True)
    with (args.out/'worker.lock').open('a+b') as lock:
        lock.seek(0)
        if not lock.read(1):
            lock.write(b'0');lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            parser.error('another worker is using this output directory')
        try:
            run(args)
        except Exception:
            report(args.out,'failed',traceback.format_exc())
            raise
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


if __name__=='__main__':
    main()
