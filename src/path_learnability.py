"""Small training-only path-memory diagnostic; isolated from formal training."""
import argparse
from dataclasses import replace
import json
import msvcrt
import os
from pathlib import Path
import time
import traceback
from types import SimpleNamespace

import numpy as np
import torch
from scipy.signal import fftconvolve

from src.ahs_experiment import evaluate, load_scene, read, save
from src.data.manifest import sha256
from src.models.processor import Processor, ProcessorConfig
from src.offline_pretraining import prepare_fixed_input, run_fixed_input
from src.optimization import guard_gradients
from src.training import branch_gradients, full_window_mask

ARMS = ('short_zero', 'short_peak', 'long')
SEEDS = (20261201, 20261202)


def path_variant(scene, arm):
    """Match synthetic pulse return energy within the original target interval."""
    if arm == 'long':
        return scene, dict(arm=arm, impulse_index=None, coefficient=None)
    if arm not in ARMS:
        raise ValueError(arm)
    target = scene.target.double().cpu().numpy()
    original = scene.feedback_ir.double().cpu().numpy()
    peak = int(np.abs(original).argmax())
    index = 0 if arm == 'short_zero' else peak
    samples = len(target) - scene.delay - 64
    if samples <= index:
        raise ValueError('target too short to match single-return energy')
    truth = fftconvolve(target, original)[:samples]
    source_energy = float(np.dot(target[:samples-index], target[:samples-index]))
    if source_energy <= 1e-24:
        raise ValueError('silent pulse-return support')
    coefficient = np.copysign(np.linalg.norm(truth)/np.sqrt(source_energy), original[peak])
    pulse = torch.zeros(index+1, dtype=scene.feedback_ir.dtype, device=scene.feedback_ir.device)
    pulse[index] = float(coefficient)
    return replace(scene, feedback_ir=pulse), dict(
        arm=arm, impulse_index=index, original_peak=peak, coefficient=float(coefficient),
        matched_return_energy=float(np.dot(truth, truth)), original_ir_samples=len(original))


def complex_terms(output, batch):
    mask = full_window_mask(batch.lengths, output.shape[1], batch.hop)
    errors = (output[mask]-batch.target[mask]).abs()
    return errors.sum(), errors.numel()


@torch.no_grad()
def fixed_scores(model, batch, scenes):
    mag, count, output, _ = run_fixed_input(model, batch)
    cpx, _ = complex_terms(output, batch)
    rows = []
    for i, scene in enumerate(scenes):
        stop = len(scene.target)//batch.hop
        y, s, e = (v[i, 1:stop].to(torch.complex128) for v in
                   (batch.microphone, batch.target, output))
        b, estimate = y-s, y-e
        norm = torch.linalg.vector_norm
        bn, en = norm(b), norm(estimate)
        rows.append(dict(id=scene.id,
            residual_ratio=float(norm(e-s)/bn) if bn > 1e-12 else None,
            amplitude_ratio=float(en/bn) if bn > 1e-12 else None,
            cosine=float((estimate.conj()*b).real.sum()/(bn*en)) if min(bn,en) > 1e-12 else None,
            complex_mae=float((e-s).abs().mean())))
    return dict(magnitude_mae=float(mag/count), complex_mae=float(cpx/count),
                points=count, rows=rows)


def update(model, optimizer, batch):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    _, _, output, _ = run_fixed_input(model, batch)
    numerator, count = complex_terms(output, batch)
    loss = numerator/count
    loss.backward()
    gradients = branch_gradients(model)
    guard = guard_gradients(model, 10.)
    before = {name:p.detach().clone() for name,p in model.named_parameters()}
    optimizer.step()
    changes = {}
    for name, p in model.named_parameters():
        if not torch.isfinite(p).all():
            raise FloatingPointError('nonfinite updated parameter')
        branch = name.split('.')[0]
        changes[branch] = changes.get(branch,0.) + float((p.detach()-before[name]).double().square().sum())
    return dict(loss=float(loss.detach()), points=count, gradients=gradients,
                parameter_update_norms={k:v**.5 for k,v in changes.items()}, guard=guard)


def render(out, status, error=None):
    summary = dict(status=status, error=error, groups={})
    lines = ['# 短路径与长混响可学习性对照', '',
             '本实验只使用四句训练语音。数字播放参考，重新初始化协方差网络，复数谱 MAE 为工程诊断目标。',
             'short_zero 是零附加路径延迟的脉冲，short_peak 保留原主峰样点，long 使用原始 RIR。短脉冲匹配原路径在目标期内的单次回传能量。',
             '', '| 组 | 更新数 | 固定输入残差比中位数 初始→最终 | 低增益闭环完成数 | 关反馈电平中位数 dB |',
             '|---|---:|---:|---:|---:|']
    for seed in SEEDS:
        for arm in ARMS:
            folder = out/f'{seed}-{arm}'
            if not folder.exists():
                continue
            steps = sorted(folder.glob('step-*.json'))
            vals = sorted(folder.glob('eval-*.json'))
            n = int(steps[-1].stem[5:]) if steps else 0
            group = dict(updates=n, evaluation_steps=[int(v.stem[5:]) for v in vals])
            summary['groups'][folder.name] = group
            if not vals:
                continue
            first, last = read(vals[0]), read(vals[-1])
            def median_residual(record):
                return float(np.median([r['residual_ratio'] for r in record['fixed']['rows']]))
            start, end = median_residual(first), median_residual(last)
            zero = [r['output_level_db'] for r in last['zero'] if not r['failed']]
            completed = sum(not r['failed'] for r in last['low_gain'])
            group.update(initial_residual=start, final_residual=end,
                         low_gain_completed=completed, evaluated_step=last['step'])
            db = f'{np.median(zero):.3f}' if zero else '缺测'
            lines.append(f'| {folder.name} | {n} | {start:.4f} → {end:.4f} | {completed}/4 | {db} |')
    lines += ['', f'状态：{status}。', '',
              '解释顺序：先检查零延迟短脉冲是否学会抵消，再比较保留主峰延迟的短脉冲，最后比较长 RIR。只有短路径成功且长路径持续失败，才支持进一步研究时间记忆或多帧滤波。40 步是小预算探针，负结果不能证明结构上限。',
              '原始长 RIR 与合成脉冲存在频谱差异，即使回传总能量相同也不能把所有差异归于尾长。',
              '数字播放参考旁路了学习参考分支，梯度与更新量只报告观测、过程协方差两个活动分支。',
              '恢复命令与参数见 launch.ps1、run.json；逐步日志、评估与可恢复权重保存在各组目录。']
    if error:
        lines += ['', '错误记录', '', error]
    save(out/'progress.json',summary)
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def experiment(args):
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    cohort = read(args.review/'cohorts.json')['train'][::4]
    manifest = args.dataset/'manifest-epoch-0015.json'
    entries = {e['id']:e for e in read(manifest)['entries'] if e['split']=='train'}
    selected = [entries[c['id']] for c in cohort]
    inputs = [manifest, args.review/'cohorts.json', args.run/'config.json']
    for e in selected:
        for role in ('dry','near_rir','feedback_rir'):
            path = args.dataset/e[role]['path']
            if sha256(path) != e[role]['sha256']:
                raise ValueError(f'asset changed: {path}')
            inputs.append(path)
    source = [Path(__file__),Path('main.py'),*Path('src').rglob('*.py')]
    config = dict(scope='training-only fixed input; engineering mechanism experiment',
        steps=args.steps, seeds=list(SEEDS), arms=list(ARMS), train_ids=[e['id'] for e in selected],
        input_sha256={str(p):sha256(p) for p in inputs},
        source_sha256={str(p):sha256(p) for p in source},
        objective='complex spectral MAE; complete target windows only',
        lr=1e-4, clip=10., batch=4, backend='cpu, float32, MKL sequential, mkldnn disabled',
        processor=read(args.run/'config.json')['processor'],
        torch=torch.__version__, evaluation_steps=sorted({0,10,20,args.steps}))
    if (out/'run.json').exists():
        if read(out/'run.json') != config:
            raise ValueError('source/config/input differs; create a new experiment directory')
    else:
        save(out/'run.json',config)
    render(out,'preparing')
    namespace = SimpleNamespace(dataset=args.dataset)
    base = [load_scene(namespace,manifest.name,e) for e in selected]
    variants = {}
    for arm in ARMS:
        pairs = [path_variant(s,arm) for s in base]
        variants[arm] = [p[0] for p in pairs]
        if not (out/f'paths-{arm}.json').exists():
            save(out/f'paths-{arm}.json',[dict(id=s.id,**m) for s,m in pairs])
    for seed in SEEDS:
        for arm in ARMS:
            folder = out/f'{seed}-{arm}'
            folder.mkdir(exist_ok=True)
            cfg = replace(ProcessorConfig(**config['processor']), variant='covariance_only',
                          traditional_reference='aligned_playback',seed=seed)
            model = Processor(cfg)
            optimizer = torch.optim.Adam(model.parameters(),lr=1e-4)
            batch = prepare_fixed_input(variants[arm],64)
            checkpoint = folder/'resume.pt'
            step = 0
            if checkpoint.exists():
                saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
                model.load_state_dict(saved['model'])
                optimizer.load_state_dict(saved['optimizer'])
                torch.set_rng_state(saved['rng'])
                step = saved['step']
                if step:
                    save(folder/f'step-{step:03}.json',saved['last_record'])
            while True:
                evaluation = folder/f'eval-{step:03}.json'
                if step in config['evaluation_steps'] and not evaluation.exists():
                    model.eval()
                    record = dict(step=step,fixed=fixed_scores(model,batch,variants[arm]),
                        low_gain=evaluate(model,variants[arm],'R02'),zero=evaluate(model,variants[arm],'Z'))
                    torch.save(dict(model=model.state_dict(),processor_config=cfg.to_dict(),step=step),
                               folder/f'weights-{step:03}.pt')
                    save(evaluation,record)
                    render(out,'running')
                if step==args.steps:
                    break
                started = time.monotonic()
                record = update(model,optimizer,batch)
                step += 1
                record.update(step=step,seconds=time.monotonic()-started)
                tmp = folder/'pending.pt'
                torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),step=step,
                                rng=torch.get_rng_state(),last_record=record),tmp)
                tmp.replace(checkpoint)
                save(folder/f'step-{step:03}.json',record)
                render(out,'running')
                print(seed,arm,step,flush=True)
    render(out,'complete')
    save(out/'complete.json',dict(status='complete',groups=6,updates_per_group=args.steps))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=40)
    parser.add_argument('--review',type=Path,default=Path('experiments/ahs-review-20261213'))
    parser.add_argument('--dataset',type=Path,default=Path('data/aishell1_speaker_disjoint_v1'))
    parser.add_argument('--run',type=Path,default=Path('experiments/formal-curriculum-v1'))
    args = parser.parse_args()
    if args.steps < 20:
        parser.error('at least 20 updates are required')
    os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled=False
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(exist_ok=True,parents=True)
    lock=(args.out/'worker.lock').open('a+b')
    lock.seek(0)
    if not lock.read(1):
        lock.write(b'0')
        lock.flush()
    lock.seek(0)
    try:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:
        lock.close()
        parser.error('another worker is using this output directory')
    try:
        experiment(args)
    except Exception:
        args.out.mkdir(exist_ok=True,parents=True)
        error = traceback.format_exc()
        (args.out/'error.txt').write_text(error,encoding='utf-8')
        render(args.out,'failed',error)
        raise
    finally:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
        lock.close()


if __name__=='__main__':
    main()
