"""Differentiable batched acoustic feedback loop driven one hop at a time."""

from dataclasses import dataclass
import operator

import torch

from src.audio.torch_stream import TorchStream


@dataclass(frozen=True)
class TorchLoopResult:
    """Waveforms and lengths returned by :func:`simulate_torch`.

    ``output`` contains a final zero-processing hop and the remaining
    synthesis tail; only the prefix marked by ``output_lengths`` is valid for
    each recording.  The initial hop is the intentional WOLA
    analysis/synthesis latency.
    """

    output: torch.Tensor
    feedback: torch.Tensor
    input_lengths: torch.Tensor
    output_lengths: torch.Tensor
    feedback_lengths: torch.Tensor
    playback: torch.Tensor  # Actual x = G * delayed synthesized output, before RIR.


def _as_lengths(lengths, batch_size, samples, device):
    if lengths is None:
        return torch.full((batch_size,), samples, dtype=torch.long, device=device)
    result = torch.as_tensor(lengths, device=device)
    if result.dtype not in (torch.int32, torch.int64):
        raise TypeError("lengths must contain integer sample counts.")
    result = result.to(torch.long)
    if result.shape != (batch_size,):
        raise ValueError("lengths must have shape [B].")
    if bool(torch.any(result < 0)) or bool(torch.any(result > samples)):
        raise ValueError("lengths must be between zero and the input sample count.")
    return result


def _as_rir(feedback_ir, batch_size, *, device, dtype):
    rir = torch.as_tensor(feedback_ir, device=device, dtype=dtype)
    if rir.ndim == 1:
        rir = rir.unsqueeze(0).expand(batch_size, -1)
    elif rir.ndim == 2 and rir.shape[0] == 1:
        rir = rir.expand(batch_size, -1)
    elif rir.ndim != 2 or rir.shape[0] != batch_size:
        raise ValueError("feedback_ir must have shape [L], [1,L], or [B,L].")
    if rir.shape[1] == 0:
        raise ValueError("feedback_ir must be nonempty.")
    return rir


def _normalise_chunks(chunk_sizes, total_samples):
    if chunk_sizes is None:
        return (total_samples,)
    sizes = tuple(operator.index(size) for size in chunk_sizes)
    if any(size <= 0 for size in sizes) or sum(sizes) != total_samples:
        raise ValueError("chunk_sizes must be positive and sum to the longest valid input length.")
    return sizes


def _feedback_from_history(history, rir, delay, hop, gain):
    """Compute one causal feedback hop from a bounded playback-history window."""
    batch_size, history_size = history.shape
    output_indices = (
        history_size
        + torch.arange(hop, device=history.device).unsqueeze(1)
        - delay
        - torch.arange(rir.shape[1], device=history.device).unsqueeze(0)
    )
    gathered = history.gather(
        1, output_indices.reshape(1, -1).expand(batch_size, -1)
    ).reshape(batch_size, hop, rir.shape[1])
    return gain * (gathered * rir.unsqueeze(1)).sum(dim=2)


def simulate_torch(target, feedback_ir, delay, gain, hop, step, *, lengths=None, chunk_sizes=None,
                   step_with_context=False, playback_perturbation=None, observe_microphone=None):
    """Simulate a causal, differentiable feedback loop for a batch of sentences.

    Args:
        target: Real ``[B,T]`` microphone-target samples.  Values after each
            entry's ``lengths`` value are ignored.
        feedback_ir: Shared ``[L]``/``[1,L]`` or per-recording ``[B,L]`` FIR.
        delay: Integer external playback delay in samples.  It must be at
            least one hop, preventing an algebraic loop within a frame.
        gain: Scalar playback gain, which may itself be a differentiable tensor.
        hop: Positive analysis/synthesis hop in samples.
        step: Callable mapping a complex ``[B,F]`` spectrum to a complex
            spectrum of the same shape.
        lengths: Optional valid input sample count per batch item.
        chunk_sizes: Optional positive raw input chunk sizes.  They allow
            deterministic chunked-vs-whole-stream checks and must sum to the
            longest valid input length.
        step_with_context: If true, call step(Y, playback_reference=X, active=mask).
            X is the causal STFT of the actual delayed/gained playback on Y's
            sample axis, before the feedback RIR. active includes each item's
            final WOLA overlap frame, not an acoustic-decay simulation.
        playback_perturbation: Optional diagnostic [B,T] additive intervention
            on synthesized output queued for future playback. Does not alter
            the returned output or processor state directly. Before delay/gain.
        observe_microphone: Optional callback(start_sample, detached_microphone)
            before analysis. Called up to the longest valid input, excluding the
            WOLA drain. The formal trainer uses one sentence per callback stream.
    """
    if target.ndim != 2 or not target.is_floating_point():
        raise TypeError("target must be a real floating-point tensor with shape [B,T].")
    try:
        delay = operator.index(delay)
    except TypeError as error:
        raise TypeError("delay must be an integer sample count.") from error

    batch_size, samples = target.shape
    if batch_size == 0:
        raise ValueError("target must contain at least one recording.")
    input_lengths = _as_lengths(lengths, batch_size, samples, target.device)
    if playback_perturbation is not None:
        if (playback_perturbation.shape != target.shape or playback_perturbation.dtype != target.dtype
                or playback_perturbation.device != target.device):
            raise ValueError("playback_perturbation must match target shape/dtype/device.")
    longest = int(input_lengths.max().item()) if batch_size else 0
    if not isinstance(hop, int) or hop <= 0:
        raise ValueError("hop must be a positive integer.")
    if delay < hop:
        raise ValueError("delay must be at least one hop to avoid an algebraic loop.")

    stream = TorchStream(hop)
    rir = _as_rir(feedback_ir, batch_size, device=target.device, dtype=target.dtype)
    gain_tensor = torch.as_tensor(gain, dtype=target.dtype, device=target.device)
    if gain_tensor.numel() != 1:
        raise ValueError("gain must be a scalar.")
    chunks = _normalise_chunks(chunk_sizes, longest)

    sample_positions = torch.arange(longest, device=target.device)
    valid = sample_positions.unsqueeze(0) < input_lengths.unsqueeze(1)
    source = torch.where(valid, target[:, :longest], torch.zeros_like(target[:, :longest]))
    state = stream.initial_state(batch_size, device=target.device, dtype=target.dtype)
    playback_state = stream.initial_state(batch_size, device=target.device, dtype=target.dtype)
    pending = source[:, :0]
    output_hops = []
    feedback_hops = []
    playback_hops = []
    history_size = delay + rir.shape[1] - 1
    playback_history = target.new_zeros((batch_size, history_size))
    cursor = 0
    frame_start = 0

    def process_hop(block, current_state, history):
        nonlocal playback_state, frame_start
        playback = gain_tensor * history[:, rir.shape[1] - 1:rir.shape[1] - 1 + hop]
        playback_hops.append(playback)
        feedback = _feedback_from_history(history, rir, delay, hop, gain_tensor)
        microphone = block + feedback
        if observe_microphone is not None and frame_start < longest:
            observe_microphone(frame_start, microphone[:, :longest-frame_start].detach())
        spectrum, analysed_state = stream.analyse(microphone, current_state)
        if step_with_context:
            playback_spectrum, playback_state = stream.analyse(playback, playback_state)
            active = (input_lengths > 0) & (frame_start < ((input_lengths + hop - 1) // hop + 1) * hop)
            processed = step(spectrum, playback_reference=playback_spectrum, active=active)
        else:
            processed = step(spectrum)
        frame_start += hop
        if not isinstance(processed, torch.Tensor) or processed.shape != spectrum.shape or not processed.is_complex():
            raise ValueError("step must return a complex tensor with the input spectrum shape.")
        output, next_state = stream.synthesise(processed, analysed_state)
        queued = output
        if playback_perturbation is not None:
            perturbation = playback_perturbation[:, frame_start-hop:frame_start]
            queued = queued + torch.nn.functional.pad(perturbation, (0, hop-perturbation.shape[1]))
        next_history = torch.cat((history, queued), dim=1)[:, -history.shape[1]:]
        return output, feedback, next_state, next_history

    for chunk_size in chunks:
        pending = torch.cat((pending, source[:, cursor:cursor + chunk_size]), dim=1)
        cursor += chunk_size
        while pending.shape[1] >= hop:
            block, pending = pending[:, :hop], pending[:, hop:]
            output, feedback, state, playback_history = process_hop(block, state, playback_history)
            output_hops.append(output)
            feedback_hops.append(feedback)

    if pending.shape[1]:
        block = torch.nn.functional.pad(pending, (0, hop - pending.shape[1]))
        output, feedback, state, playback_history = process_hop(block, state, playback_history)
        output_hops.append(output)
        feedback_hops.append(feedback)

    # One zero hop completes the WOLA overlap for the final (possibly padded)
    # input hop.  Its first half contains the valid delayed tail of the input.
    flush_block = target.new_zeros((batch_size, hop))
    output, feedback, state, playback_history = process_hop(flush_block, state, playback_history)
    output_hops.append(output)
    feedback_hops.append(feedback)

    output = torch.cat((*output_hops, stream.flush(state)), dim=1)
    feedback = torch.cat(feedback_hops, dim=1) if feedback_hops else target.new_zeros((batch_size, 0))
    return TorchLoopResult(
        output=output,
        feedback=feedback,
        input_lengths=input_lengths,
        output_lengths=input_lengths + hop,
        feedback_lengths=input_lengths,
        playback=torch.cat(playback_hops, dim=1),
    )
