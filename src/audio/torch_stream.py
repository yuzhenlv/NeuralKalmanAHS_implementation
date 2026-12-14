"""Differentiable, batched WOLA analysis/synthesis with explicit stream state."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class StreamState:
    """The one-hop analysis and synthesis history for :class:`TorchStream`."""

    previous: torch.Tensor
    tail: torch.Tensor


class TorchStream:
    """Causal, batched square-root-Hann WOLA for complete audio hops.

    ``analyse`` and ``synthesise`` are separate so a caller can place a
    differentiable spectral processor between them.  ``flush`` returns the
    final synthesis tail after the last zero-padded input hop.
    """

    def __init__(self, hop):
        if not isinstance(hop, int) or hop <= 0:
            raise ValueError("hop must be a positive integer.")
        self.hop = hop

    def initial_state(self, batch_size, *, device, dtype):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if not torch.empty((), dtype=dtype).is_floating_point():
            raise TypeError("Audio stream state must use a floating-point dtype.")
        zeros = torch.zeros((batch_size, self.hop), device=device, dtype=dtype)
        return StreamState(previous=zeros, tail=zeros)

    def _window(self, block):
        return torch.sqrt(
            torch.hann_window(2 * self.hop, periodic=True, device=block.device, dtype=block.dtype)
        )

    def _validate_block(self, block, state):
        if block.ndim != 2 or block.shape[1] != self.hop:
            raise ValueError(f"Expected audio block shape [B, {self.hop}].")
        if not block.is_floating_point():
            raise TypeError("Audio blocks must be real floating-point tensors.")
        if state.previous.shape != block.shape or state.tail.shape != block.shape:
            raise ValueError("Stream state and audio block shapes must match.")
        if state.previous.device != block.device or state.tail.device != block.device:
            raise ValueError("Stream state and audio block must be on the same device.")
        if state.previous.dtype != block.dtype or state.tail.dtype != block.dtype:
            raise ValueError("Stream state and audio block dtypes must match.")

    def analyse(self, block, state):
        self._validate_block(block, state)
        frame = torch.cat((state.previous, block), dim=1)
        spectrum = torch.fft.rfft(frame * self._window(block), dim=1)
        return spectrum, StreamState(previous=block, tail=state.tail)

    def synthesise(self, spectrum, state):
        if spectrum.ndim != 2 or spectrum.shape[1] != self.hop + 1:
            raise ValueError(f"Expected spectrum shape [B, {self.hop + 1}].")
        if not spectrum.is_complex():
            raise TypeError("Spectra must be complex tensors.")
        if spectrum.shape[0] != state.tail.shape[0]:
            raise ValueError("Spectrum and stream state batch dimensions must match.")
        if spectrum.device != state.tail.device:
            raise ValueError("Spectrum and stream state must be on the same device.")

        frame = torch.fft.irfft(spectrum, n=2 * self.hop, dim=1)
        if frame.dtype != state.tail.dtype:
            raise ValueError("Spectrum precision must match the stream state precision.")
        frame = frame * self._window(state.tail)
        output = state.tail + frame[:, :self.hop]
        return output, StreamState(previous=state.previous, tail=frame[:, self.hop:])

    def flush(self, state):
        """Return the delayed final hop after the caller has processed all input."""
        return state.tail
