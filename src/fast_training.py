"""Batched closed-loop execution; no host reads inside individual audio frames.

Engineering execution backend. The processor, loss windows and detector policy
are shared with the reference path; neither frame indexing nor BPTT is changed.
"""
from dataclasses import dataclass

import torch

from src.optimization import guard_gradients, coverage_row, coverage_summary, audio_quality
from torch.nn import functional as F


class DeviceDetector:
    """Per-sentence detector with device-resident state and first-event metadata."""
    def __init__(self, batch, sample_rate, config, *, device):
        self.config = config
        self.window = max(1, round(sample_rate * config.window_ms / 1000))
        self.position = 0
        self.pending = torch.empty(batch, 0, device=device, dtype=torch.float64)
        self.trailing = torch.zeros(batch, device=device, dtype=torch.long)
        self.previous = torch.zeros(batch, device=device, dtype=torch.float64)
        self.growing = torch.zeros_like(self.trailing)
        self.event = torch.full_like(self.trailing, -1)
        self.reason = torch.zeros_like(self.trailing)  # 1 amplitude, 2 energy
        self.rms = torch.zeros_like(self.previous)
        self.rise = torch.zeros_like(self.previous)
        self.steps = torch.zeros_like(self.trailing)
        self.bad = torch.zeros(batch, device=device, dtype=torch.bool)

    @torch.no_grad()
    def observe(self, start, block, lengths):
        if start != self.position or block.ndim != 2 or block.shape[0] != len(self.event) or not block.shape[1]:
            raise ValueError("detector requires contiguous nonempty [B,T] blocks")
        width = block.shape[1]
        positions = torch.arange(width, device=block.device)
        valid = (start + positions[None] < lengths[:, None]) & (self.event[:, None] < 0)
        self.bad |= (~torch.isfinite(block) & valid).any(1)
        x = torch.where(valid, block, 0).double()
        above = x.abs() > 1
        # Last below-threshold sample, including a run crossing the hop boundary.
        last_zero = torch.where(above, -self.trailing[:, None]-1, positions[None])
        runs = positions[None] - last_zero.cummax(1).values
        sentinel = torch.iinfo(torch.long).max
        amplitude = torch.where(runs >= 100, start+positions[None], sentinel).amin(1)
        self.trailing = runs[:, -1]
        candidate = amplitude
        reason = torch.ones_like(self.reason)
        joined = torch.cat((self.pending, x), 1)
        window_start = start-self.pending.shape[1]
        consumed = 0
        while consumed+self.window <= joined.shape[1]:
            values = joined[:, consumed:consumed+self.window]
            peak = values.abs().amax(1)
            rms = peak * (values / peak.clamp_min(torch.finfo(torch.float64).tiny)[:, None]).square().mean(1).sqrt()
            rise = 20*(rms.clamp_min(torch.finfo(torch.float64).tiny).log10()
                       - self.previous.clamp_min(torch.finfo(torch.float64).tiny).log10())
            growing = (rms > 0) & (self.previous > 0) & (rise >= self.config.growth_db)
            self.growing = torch.where(growing, self.growing+1, 0)
            self.previous = rms
            consumed += self.window
            sample = window_start+consumed-1
            hit = ((self.growing >= self.config.growth_steps) & (rms > self.config.min_rms)
                   & (sample < lengths) & (sample < candidate) & (self.event < 0))
            candidate = torch.where(hit, sample, candidate)
            reason = torch.where(hit, 2, reason)
            self.rms = torch.where(hit, rms, self.rms)
            self.rise = torch.where(hit, rise, self.rise)
            self.steps = torch.where(hit, self.growing, self.steps)
        self.pending = joined[:, consumed:]
        hit = (self.event < 0) & (candidate != sentinel)
        self.event = torch.where(hit, candidate, self.event)
        self.reason = torch.where(hit, reason, self.reason)
        self.position += width

    def records(self):
        rows = torch.stack((self.event.double(), self.reason.double(), self.rms,
                            self.rise, self.steps.double()), 1).cpu().tolist()
        return [None if event < 0 else dict(sample=int(event), reason="amplitude" if reason == 1 else "energy_growth",
                    metrics={} if reason == 1 else dict(rms=rms, growth_db=rise,
                        growth_steps=int(steps), window_samples=self.window))
                for event, reason, rms, rise, steps in rows]


@dataclass
class BatchResult:
    numerators: torch.Tensor
    counts: list
    retained: list
    events: list
    output: torch.Tensor
    feedback: torch.Tensor
    first_three: list
    bad: list
    bad_frames: list
    common_prefix_losses: list


def run_parallel(model, scenes, hop, *, minimum, detector_config=None,
                 observation_samples=0, check_interval=32, trace=False, allow_nonfinite=False,
                 complex_weight=0.):
    """One differentiable pass, heterogeneous delays/gains, independent stop masks.

    A trigger at sample t excludes frame floor(t/H) and all subsequent frames.
    Earlier E spectra are already identical to a replay of the retained prefix.
    Host checks occur once per check_interval hops and at completion, not per hop.
    """
    if not scenes or check_interval < 1 or observation_samples < 0:
        raise ValueError("invalid batch or execution interval")
    if len(minimum) != len(scenes) or len({s.sample_rate for s in scenes}) != 1:
        raise ValueError("minimum lengths and sample rates must match batch")
    if any(s.delay < hop or s.target.numel() < 2*hop for s in scenes):
        raise ValueError("delay must be at least a hop and targets at least two hops")
    if model.config.bins != hop+1:
        raise ValueError("processor bins must equal hop+1")
    batch = len(scenes)
    target = torch.nn.utils.rnn.pad_sequence([s.target for s in scenes], batch_first=True)
    rir = torch.nn.utils.rnn.pad_sequence([s.feedback_ir for s in scenes], batch_first=True)
    device, dtype = target.device, target.dtype
    lengths = torch.tensor([s.target.numel() for s in scenes], device=device)
    minimum = torch.tensor(minimum, device=device)
    observed_lengths = lengths+observation_samples
    maximum = max(s.target.numel() for s in scenes)+observation_samples
    frames = (maximum+hop-1)//hop+1
    source = F.pad(target, (0, frames*hop-target.shape[1]))
    delays = torch.tensor([s.delay for s in scenes], device=device)
    gains = target.new_tensor([s.gain for s in scenes])[:, None]
    history_size = max(s.delay for s in scenes)+rir.shape[1]-1
    history = target.new_zeros(batch, history_size)
    offset = torch.arange(hop, device=device)
    indices = (history_size+offset[None, :, None]-delays[:, None, None]
               -torch.arange(rir.shape[1], device=device)[None, None, :]).expand(batch, -1, -1)
    playback_indices = history_size+offset[None]-delays[:, None]
    indices = indices.reshape(batch, -1)
    window = torch.sqrt(torch.hann_window(2*hop, device=device, dtype=dtype))
    previous = target.new_zeros(batch, hop)
    previous_playback = torch.zeros_like(previous)
    tail = torch.zeros_like(previous)
    state = model.initial_state(batch)
    detector = DeviceDetector(batch, scenes[0].sample_rate, detector_config, device=device) if detector_config else None
    spectra, outputs, feedbacks, traces = [], [], [], []
    bad = torch.zeros(batch, dtype=torch.bool, device=device)
    bad_frames = torch.full((batch,), -1, dtype=torch.long, device=device)
    for m in range(frames):
        start = m*hop
        active = (start < ((observed_lengths+hop-1)//hop+1)*hop) & (lengths >= minimum) & ~bad
        if detector:
            active &= detector.event < 0
        playback = gains*history.gather(1, playback_indices)
        gathered = history.gather(1, indices).reshape(batch, hop, rir.shape[1])
        feedback = gains*(gathered*rir[:, None]).sum(2)
        microphone = source[:, start:start+hop]+feedback
        if detector and start < maximum:
            detector.observe(start, microphone.detach(), torch.where(lengths >= minimum, observed_lengths, 0))
            bad |= detector.bad
            active &= (detector.event < 0) & ~bad
        microphone = torch.where(active[:, None], microphone, 0)
        playback = torch.where(active[:, None], playback, 0)
        y = torch.fft.rfft(torch.cat((previous, microphone), 1)*window, dim=1)
        x = torch.fft.rfft(torch.cat((previous_playback, playback), 1)*window, dim=1)
        e, state, details = model.step_with_trace(y, state, playback_reference=x, active=active)
        # Fixed-shape reductions avoid CUDA's synchronizing boolean indexing.
        finite = torch.stack([torch.isfinite(v).all(1) for v in
            (y, e, state.weight, state.variance, details['gain'], state.observation, state.process)], 1).all(1)
        bad |= active & ~finite
        bad_frames = torch.where(bad & (bad_frames < 0), m, bad_frames)
        if trace and m < 3:
            traces.append({k: v.detach().clone() for k, v in details.items() if isinstance(v, torch.Tensor)})
        spectra.append(e)
        synthesis = torch.fft.irfft(e, n=2*hop, dim=1)*window
        output = tail+synthesis[:, :hop]
        outputs.append(output)
        feedbacks.append(feedback)
        tail = synthesis[:, hop:]
        previous, previous_playback = microphone, playback
        history = torch.cat((history, torch.where(active[:, None], output, 0)), 1)[:, -history_size:]
        if (m+1) % check_interval == 0:
            status = torch.stack((bad.any(), ((start+hop < observed_lengths) & (lengths >= minimum)
                      & ~bad & ((detector.event < 0) if detector else True)).any())).cpu().tolist()
            if status[0] and not allow_nonfinite:
                raise FloatingPointError(f"Non-finite parallel batch; IDs={[s.id for s in scenes]}, first_frames={bad_frames.cpu().tolist()}")
            # Do not stop early on ordinary sentence endings: validation needs drain.
            if not status[1] and start+hop < maximum:
                break
    if bad.any().item() and not allow_nonfinite:
        raise FloatingPointError(f"Non-finite parallel batch; IDs={[s.id for s in scenes]}, first_frames={bad_frames.cpu().tolist()}")
    retained = lengths if detector is None else torch.where(
        detector.event >= 0, torch.minimum(lengths, detector.event//hop*hop), lengths)
    E = torch.stack(spectra, 1)
    # Target analysis has no recurrence: one batched FFT matches the WOLA windows.
    padded = F.pad(target, (hop, E.shape[1]*hop))
    S = torch.fft.rfft(padded.unfold(1, 2*hop, hop)[:, :E.shape[1]]*window, dim=2)
    frame_ids = torch.arange(E.shape[1], device=device)
    valid = ((frame_ids[None] >= 1) & ((frame_ids[None]+1)*hop <= retained[:, None])
             & (retained[:, None] >= minimum[:, None]) & ~bad[:, None])
    # Mask before nonlinear loss; no gradient from discarded/padded frames.
    E = torch.where(valid[:, :, None], E, 0)
    S = torch.where(valid[:, :, None], S, 0)
    differences = (E.abs()-S.abs()).abs()
    numerator = differences.sum((1, 2))
    if complex_weight:
        if not 0 < complex_weight < float('inf'):
            raise ValueError("complex_weight must be finite and nonnegative")
        numerator = numerator + complex_weight * (E-S).abs().sum((1, 2))
    prefix_lengths = torch.minimum(lengths, torch.full_like(lengths, round(scenes[0].sample_rate*.5)))
    prefix_valid = valid & ((frame_ids[None]+1)*hop <= prefix_lengths[:, None])
    prefix_counts = prefix_valid.sum(1)*(hop+1)
    prefix_sums = torch.where(prefix_valid[:, :, None], differences, 0).sum((1, 2))
    prefix_ok = (retained >= prefix_lengths) & ~bad & (prefix_counts > 0)
    prefix_data = torch.stack((prefix_sums.detach().double()/prefix_counts.clamp_min(1), prefix_ok.double()), 1).cpu().tolist()
    prefix_losses = [value if ok else None for value,ok in prefix_data]
    counts = (valid.sum(1)*(hop+1)).cpu().tolist()
    waveform = torch.cat((*outputs, tail), 1)
    feedback = torch.cat(feedbacks, 1)
    return BatchResult(numerator, counts, retained.cpu().tolist(),
                       detector.records() if detector else [None]*batch,
                       waveform, feedback, traces, bad.cpu().tolist(), bad_frames.cpu().tolist(), prefix_losses)


def train_epoch_parallel(model, optimizer, manifest, entries, cfg, step, log, context,
                         detector_config, minimum_training_samples):
    import json
    from src.training import branch_gradients
    model.train()
    total_loss = points = planned_points = triggered = retained = samples = skipped = 0
    hop = cfg['hop']
    for offset in range(0, len(entries), cfg['batch_size']):
        batch = entries[offset:offset+cfg['batch_size']]
        context.update(scenes=[e['id'] for e in batch], step=step, batch_offset=offset)
        scenes = [manifest.load_scene(e, device=cfg['device']) for e in batch]
        if any(len(s.target) != e['target_samples'] for s, e in zip(scenes, batch)):
            raise ValueError('invalid target length')
        minima = [minimum_training_samples(model.config, hop, s.delay) for s in scenes]
        optimizer.zero_grad(set_to_none=True)
        result = run_parallel(model, scenes, hop, minimum=minima,
                              detector_config=detector_config if cfg['training_policy'] == 'prefix' else None)
        count = sum(result.counts)
        norms = {}
        guard = None
        if count:
            loss = result.numerators.sum()/count
            if not torch.isfinite(loss):
                raise FloatingPointError('non-finite training loss')
            loss.backward()
            norms = branch_gradients(model)
            guard = guard_gradients(model, cfg.get("max_grad_norm"))
            optimizer.step()
            if not torch.stack([p.isfinite().all() for p in model.parameters()]).all():
                raise FloatingPointError('non-finite parameter after Adam update')
            step += 1
        values = result.numerators.detach().cpu().tolist()
        details = []
        for s, n, c, length, event, minimum in zip(scenes, values, result.counts, result.retained, result.events, minima):
            triggered += int(event is not None)
            retained += length if c else 0
            skipped += int(not c)
            samples += len(s.target)
            total_loss += n
            details.append(dict(id=s.id, gain=s.gain, delay=s.delay, target_samples=len(s.target),
                retained_samples=length, trigger_sample=event['sample'] if event else None, points=c,
                minimum_training_samples=minimum, used_samples=length if c else 0,
                skip_reason='insufficient_dependency_frames' if not c else None,
                trigger=dict(reason=event['reason'], **event['metrics']) if event else None,
                loss=n/c if c else None))
        points += count
        planned_points += sum((e['target_samples']//hop-1)*(hop+1) for e in batch)
        log.write(json.dumps(dict(step=step, gradients=norms, gradient_guard=guard, entries=details), allow_nan=False)+'\n')
        log.flush()
        if offset == 0 or (offset//cfg['batch_size']+1) % 25 == 0:
            print(f'train {offset+len(batch)}/{len(entries)}  step={step}  triggers={triggered}', flush=True)
        # Release the previous batch graph before constructing the next batch.
        del result
        if count:
            del loss
    if not points:
        raise RuntimeError('entire training epoch has no dependency-eligible loss windows')
    return step, dict(loss=total_loss/points, sentences=len(entries), triggers=triggered,
                     skipped_sentences=skipped, retained_sample_fraction=retained/samples,
                     retained_point_fraction=points/planned_points)


@torch.no_grad()
def validate_parallel(model, manifest, entries, cfg, log, detector_config):
    import json
    import math
    model.eval()
    failed = points = 0
    coverage = []
    total = 0.
    hop = cfg['hop']
    for offset in range(0, len(entries), cfg.get('batch_size', 4)):
        scenes = [manifest.load_scene(e, device=cfg['device'])
                  for e in entries[offset:offset+cfg.get('batch_size', 4)]]
        result = run_parallel(model, scenes, hop, minimum=[2*hop]*len(scenes),
                              detector_config=detector_config, observation_samples=2*scenes[0].sample_rate,
                              allow_nonfinite=True)
        values = result.numerators.cpu().tolist()
        for b, (s, n, c, event, bad) in enumerate(zip(scenes, values, result.counts, result.events, result.bad)):
            row = dict(id=s.id, gain=s.gain, delay=s.delay, common_prefix_loss=result.common_prefix_losses[b],
                       common_prefix_seconds=.5)
            if event or bad:
                failed += 1
                row.update(failed=True, reason=f'non-finite parallel validation at frame {result.bad_frames[b]}' if bad else
                           f"{event['reason']} at sample {event['sample']}",
                           trigger_sample=event['sample'] if event else None,
                           trigger_reason=event['reason'] if event else None,
                           trigger_metrics=event['metrics'] if event else None)
            else:
                length = len(s.target)
                error = (result.output[b, hop:hop+length].double()-s.target).square().mean().sqrt().item()
                tail = result.feedback[b, length:length+2*s.sample_rate].double().square().mean().sqrt().item()
                if not all(math.isfinite(v) for v in (n, error, tail)):
                    failed += 1
                    row.update(failed=True, reason='non-finite validation result')
                else:
                    total += n
                    points += c
                    row.update(failed=False, loss=n/c, audio_rmse=error, tail_rms=tail,
                               **audio_quality(result.output[b, hop:hop+length], s.target))
            coverage_row(row, s, hop)
            coverage.append(row)
            log.write(json.dumps(row, allow_nan=False)+'\n')
        log.flush()
        if (offset+len(scenes)) % 100 == 0:
            print(f'validation {offset+len(scenes)}/{len(entries)}  failures={failed}', flush=True)
    return dict(sentences=len(entries), failed=failed, failure_rate=failed/len(entries),
                successful_points=points, loss=total/points if points else None, **coverage_summary(coverage, cfg.get("min_output_db", -12.)))
