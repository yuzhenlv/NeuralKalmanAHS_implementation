"""Explicit engineering gradient guard; does not change the forward model."""
import math
import torch
from src.selection import quality_summary


def guard_gradients(model, max_norm=None):
    if max_norm is not None and (not math.isfinite(max_norm) or max_norm <= 0):
        raise ValueError('max_grad_norm must be finite and positive')
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    if not gradients:
        raise ValueError('no gradients to update')
    # Double accumulation avoids overflow for large but finite float32 gradients.
    norm = torch.stack([g.detach().double().square().sum() for g in gradients]).sum().sqrt()
    if not torch.isfinite(norm):
        raise FloatingPointError('non-finite global gradient norm; optimizer not updated')
    before = norm.item()
    factor = min(1., max_norm / max(before, 1e-300)) if max_norm is not None else 1.
    if factor < 1:
        for g in gradients:
            g.mul_(factor)
    return dict(norm_before=before, norm_after=before*factor, clipped=factor < 1, max_norm=max_norm)


def coverage_row(row, scene, hop):
    event = row.get('trigger_sample')
    retained = min(len(scene.target), (event//hop)*hop) if event is not None else (
        len(scene.target) if not row['failed'] else None)
    row.update(target_samples=len(scene.target), sample_rate=scene.sample_rate,
               completed_target_fraction=retained/len(scene.target) if retained is not None else None,
               trigger_seconds=event/scene.sample_rate if event is not None else None)


def coverage_summary(rows, min_output_db=-12.):
    known = [r for r in rows if r['completed_target_fraction'] is not None]
    triggers = sorted(r['trigger_seconds'] for r in rows if r['trigger_seconds'] is not None)
    n = len(triggers)
    median = (triggers[(n-1)//2]+triggers[n//2])/2 if n else None
    prefix = [r['common_prefix_loss'] for r in rows if r.get('common_prefix_loss') is not None]
    quality=[r for r in rows if not r['failed'] and r.get('normalized_audio_rmse') is not None]
    return dict(**quality_summary(rows, min_output_db), audio_quality_scored_sentences=len(quality),
                mean_normalized_audio_rmse=sum(r['normalized_audio_rmse'] for r in quality)/len(quality) if quality else None,
                mean_output_level_db=sum(r['output_level_db'] for r in quality)/len(quality) if quality else None,
                common_prefix_mean_loss=sum(prefix)/len(prefix) if prefix else None,
                common_prefix_scored_sentences=len(prefix), common_prefix_total_sentences=len(rows),
                completion_rate=sum(not r['failed'] for r in rows)/len(rows),
                mean_completed_target_fraction=sum(r['completed_target_fraction'] for r in known)/len(known) if known else None,
                coverage_unknown_sentences=len(rows)-len(known), median_trigger_seconds=median)


def audio_quality(output, target):
    """Zero output has normalized RMSE 1; expose attenuation separately."""
    output, target = output.double(), target.double()
    energy=target.square().mean().item()
    if energy==0:
        return dict(normalized_audio_rmse=None, output_level_db=None)
    return dict(normalized_audio_rmse=((output-target).square().mean().item()/energy)**.5,
                output_level_db=10*math.log10(max(output.square().mean().item()/energy,1e-30)))


def eligible_checkpoint(metrics, min_output_db=-12.):
    """Historical v1 gate, retained only for reproducing old results.

    Failure rate remains the primary ranking among eligible checkpoints. This
    gate is not an audio-quality certification or a paper-reported threshold.
    """
    error=metrics.get('mean_normalized_audio_rmse')
    level=metrics.get('mean_output_level_db')
    return bool(metrics.get('successful_points') and error is not None and level is not None
                and math.isfinite(error) and math.isfinite(level) and error < 1 and level >= min_output_db)
