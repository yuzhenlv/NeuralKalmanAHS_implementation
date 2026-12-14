"""Whole-sentence differentiable objective and detached diagnostics."""

from collections import defaultdict
import math

import torch

from src.audio.torch_stream import TorchStream
from src.data.manifest import collate_scenes
from src.models.processor import Processor, ProcessorConfig
from src.simulation.torch_loop import simulate_torch


def target_spectra(target, lengths, hop, frames):
    positions = torch.arange(target.shape[1], device=target.device)
    target = torch.where(positions[None] < lengths[:, None], target, torch.zeros_like(target))
    stream = TorchStream(hop)
    state = stream.initial_state(target.shape[0], device=target.device, dtype=target.dtype)
    padded = torch.nn.functional.pad(target, (0, max(0, frames*hop-target.shape[1])))
    spectra = []
    for m in range(frames):
        spectrum, state = stream.analyse(padded[:, m*hop:(m+1)*hop], state)
        spectra.append(spectrum)
    return torch.stack(spectra, dim=1)


def full_window_mask(lengths, frames, hop):
    # Frame m covers [(m-1)H, (m+1)H); exclude startup and all partial/tail windows.
    m = torch.arange(frames, device=lengths.device)
    return (m[None] >= 1) & ((m[None] + 1)*hop <= lengths[:, None])


def magnitude_terms(output_spectra, targets, lengths, hop, *, complex_weight=0.):
    if output_spectra.shape != targets.shape:
        raise ValueError("E and S must have matching [B,M,F] shapes.")
    valid = full_window_mask(lengths, targets.shape[1], hop)
    count = int(valid.sum()) * targets.shape[2]
    if count == 0:
        raise ValueError("No complete target windows for spectral loss.")
    # Index before abs/difference, so NaNs in excluded windows cannot leak into loss.
    e,s=output_spectra[valid],targets[valid]
    numerator=(e.abs()-s.abs()).abs().sum()
    if complex_weight:
        if not 0 < complex_weight < float('inf'):
            raise ValueError("complex_weight must be finite and nonnegative")
        numerator=numerator+complex_weight*(e-s).abs().sum()
    return numerator,count


def quantiles(values):
    flat = torch.cat([v.detach().reshape(-1).cpu().double() for v in values])
    return torch.quantile(flat, torch.tensor([0., .01, .5, .99, 1.], dtype=torch.float64)).tolist()


def run_batch(model, scenes, hop, *, diagnostics=True, playback_perturbation=None,
              observe_microphone=None, observation_samples=0):
    if type(observation_samples) is not int or observation_samples < 0:
        raise ValueError("observation_samples must be a nonnegative integer")
    target, rir, lengths = collate_scenes(scenes)
    if model.config.bins != hop+1:
        raise ValueError("Processor bins must equal hop+1.")
    if (lengths < 2*hop).any():
        raise ValueError("Each sentence needs at least one complete target window (2*hop samples).")
    state = model.initial_state(len(scenes))
    spectra, stats = [], defaultdict(list)
    first_three = []
    def step(y, *, playback_reference, active):
        nonlocal state
        old = state
        e, state, trace = model.step_with_trace(y, state, playback_reference=playback_reference, active=active)
        m = len(spectra)
        spectra.append(e)
        for name, value in (("Y", y), ("E", e), ("W", state.weight), ("P", state.variance),
                            ("K", trace["gain"]), ("observation", state.observation), ("process", state.process)):
            if not torch.isfinite(value[active]).all():
                raise FloatingPointError(f"Non-finite {name}; frame={m}, IDs={[s.id for s in scenes]}")
        if diagnostics and active.any():
            r = trace["reference_used"]
            stats["raw_denominator"].append((old.variance * r.abs().square() + old.observation)[active].detach())
            stats["P"].append(state.variance[active].detach())
            stats["observation"].append(state.observation[active].detach())
            stats["process"].append(state.process[active].detach())
            stats["error_power"].append(e[active].abs().square().detach())
            if trace["mask"] is not None:
                stats["mask"].append(trace["mask"][active].detach())
            if m < 3:
                first_three.append(dict(frame=m, read=old.frame.tolist(), write=state.frame.tolist(),
                                        loss_valid=full_window_mask(lengths, m+1, hop)[:, m].tolist()))
        return e
    source = torch.nn.functional.pad(target, (0, observation_samples)) if observation_samples else target
    result = simulate_torch(source, rir, scenes[0].delay, scenes[0].gain, hop, step,
                            lengths=lengths+observation_samples, step_with_context=True,
                            observe_microphone=observe_microphone,
                            playback_perturbation=playback_perturbation)
    E = torch.stack(spectra, dim=1)
    S = target_spectra(target, lengths, hop, E.shape[1])
    numerator, count = magnitude_terms(E, S, lengths, hop)
    report = {}
    if diagnostics:
        report["quantiles_min_p01_p50_p99_max"] = {key: quantiles(value) for key, value in stats.items()}
        report["first_three_frames"] = first_three
        if "mask" in stats:
            masks = torch.cat(stats["mask"])
            report["mask_saturation_fraction"] = ((masks < .01) | (masks > .99)).double().mean().item()
        report["sentences"] = []
        valid = full_window_mask(lengths, E.shape[1], hop)
        for b, scene in enumerate(scenes):
            n = int(lengths[b])
            aligned = result.output[b, hop:hop+n].detach()
            clean = target[b, :n].detach()
            mic = clean + result.feedback[b, :n].detach()
            target_rms = clean.square().mean().sqrt().item()
            output_rms = aligned.square().mean().sqrt().item()
            report["sentences"].append(dict(id=scene.id, length=n, valid_frames=int(valid[b].sum()),
                loss=(E[b, valid[b]].abs()-S[b, valid[b]].abs()).abs().mean().item(),
                target_rms=target_rms, microphone_rms=mic.square().mean().sqrt().item(), output_rms=output_rms,
                output_peak=aligned.abs().max().item(),
                level_change_db=20*math.log10(max(output_rms, 1e-12)/max(target_rms, 1e-12)),
                target_peak=clean.abs().max().item()))
    return numerator, count, report, result


def objective(model, scenes, hop, *, diagnostics=True):
    groups = defaultdict(list)
    for scene in scenes:
        groups[(scene.delay, scene.gain, scene.sample_rate)].append(scene)
    totals, reports, count = [], [], 0
    for group in groups.values():
        total, size, report, _ = run_batch(model, group, hop, diagnostics=diagnostics)
        totals.append(total)
        count += size
        reports.append(report)
    if not totals:
        raise ValueError("No scenes selected.")
    return torch.stack(totals).sum()/count, reports


def branch_gradients(model):
    result = {}
    for name in ("reference_net", "observation_net", "process_net"):
        branch = getattr(model, name)
        if branch is None:
            continue
        gradients = [p.grad for p in branch.parameters()]
        if any(g is None or not torch.isfinite(g).all() for g in gradients):
            raise FloatingPointError(f"Missing/non-finite gradients: {name}")
        norm = torch.stack([g.detach().double().square().sum() for g in gradients]).sum().sqrt().item()
        result[name] = norm
    return result


def feedback_gradient_check():
    """Finite differences of late spectral MAE under an early playback intervention."""
    from src.data.manifest import Scene
    config = ProcessorConfig(bins=9, reference_hidden=6, covariance_hidden=5, seed=53)
    model = Processor(config).double()
    generator = torch.Generator().manual_seed(19)
    target = torch.randn(193, generator=generator, dtype=torch.float64)*0.03
    probe = torch.zeros(1, 193, dtype=torch.float64)
    probe[0, 11] = 1.0
    report = {}
    for enabled in (True, False):
        scene = Scene("gradient-probe", target, torch.tensor([.3, -.07] if enabled else [0.], dtype=torch.float64), 11, 1.7, 16000)
        def loss(amplitude):
            # Direct spectral output is unaffected by the intervention; only queued audio is changed.
            total, count, _, _ = run_batch(model, [scene], 8, diagnostics=False,
                                           playback_perturbation=amplitude*probe)
            return total/count
        amplitude = torch.tensor(0., dtype=torch.float64, requires_grad=True)
        derivative = torch.autograd.grad(loss(amplitude), amplitude)[0].item()
        epsilon = 1e-6
        with torch.no_grad():
            difference = ((loss(epsilon)-loss(-epsilon))/(2*epsilon)).item()
        error = abs(derivative-difference)
        report["feedback_on" if enabled else "feedback_off"] = dict(autograd=derivative, finite_difference=difference,
                      absolute_error=error, relative_error=error/max(abs(difference), abs(derivative), 1e-12), epsilon=epsilon)
        if error > 1e-7 + 1e-3*abs(difference):
            raise AssertionError(f"Feedback gradient mismatch: {report}")
        if enabled and abs(derivative) <= 1e-10:
            raise AssertionError("Physical feedback gradient vanished.")
        if not enabled and (abs(derivative) > 1e-12 or abs(difference) > 1e-12):
            raise AssertionError("Intervention leaked outside the physical feedback path.")
    return report
