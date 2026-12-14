"""Explicit-state diagonal KF and neural ablations; no hidden utterance state."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import torch
from torch import nn

from src.models.kalman import update_torch
from src.models.networks import ReferenceNet, ObservationCovNet, ProcessCovNet


@dataclass(frozen=True)
class ProcessorConfig:
    variant: str = "full"
    reference_index: str = "algorithm3_cache"
    traditional_reference: str = "aligned_playback"
    bins: int = 65
    reference_hidden: int = 300
    reference_layers: int = 2
    covariance_hidden: int = 65
    transition: float = 0.9999
    alpha: float = 0.5
    smoothing: float = 0.9
    denominator_floor: float = 1e-12
    initial_weight_real: float = 0.0
    initial_weight_imag: float = 0.0
    initial_reference_real: float = 0.0
    initial_reference_imag: float = 0.0
    initial_variance: float = 1.0
    initial_observation: float = 1.0
    initial_process: float = 0.001
    observation_scale: float = 1.0
    process_scale: float = 1.0
    spectrum_normalization: str = "none"
    spectrum_scale: float = 1.0
    initialization: str = "torch_default"
    seed: int = 20261120

    def __post_init__(self):
        if self.variant not in ("kf", "reference_only", "covariance_only", "full"):
            raise ValueError("Unknown KF/network variant.")
        if self.reference_index not in ("algorithm3_cache", "equation12_current"):
            raise ValueError("Unknown reference index.")
        if self.traditional_reference not in ("aligned_playback", "previous_residual"):
            raise ValueError("Unknown traditional reference.")
        if self.spectrum_normalization not in ("none", "global") or self.initialization != "torch_default":
            raise ValueError("Only none/global spectrum normalization and torch_default initialization are implemented.")
        for name in ("bins", "reference_hidden", "reference_layers", "covariance_hidden"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        for name in ("transition", "alpha", "smoothing"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0,1].")
        for name in ("denominator_floor", "initial_variance", "initial_observation",
                     "initial_process", "observation_scale", "process_scale", "spectrum_scale"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if self.spectrum_normalization == "none" and self.spectrum_scale != 1:
            raise ValueError("spectrum_scale must be 1 when spectrum_normalization is none.")
        for name in ("initial_weight_real", "initial_weight_imag",
                     "initial_reference_real", "initial_reference_imag"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite.")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_json(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class ProcessorState:
    weight: torch.Tensor
    variance: torch.Tensor
    reference: torch.Tensor
    observation: torch.Tensor
    process: torch.Tensor
    previous_residual: torch.Tensor
    reference_state: tuple | None
    observation_state: tuple | None
    process_state: tuple | None
    frame: torch.Tensor  # Number of active frames consumed per recording.


class Processor(nn.Module):
    def __init__(self, config=None, *, reference_net=None, observation_net=None, process_net=None):
        super().__init__()
        self.config = config or ProcessorConfig()
        c = self.config
        self.learn_reference = c.variant in ("reference_only", "full")
        self.learn_covariance = c.variant in ("covariance_only", "full")
        if not self.learn_reference and reference_net is not None:
            raise ValueError("This variant does not use a reference network.")
        if not self.learn_covariance and (observation_net is not None or process_net is not None):
            raise ValueError("This variant does not use covariance networks.")
        # Make initialization reproducible without changing the caller's RNG.
        with torch.random.fork_rng(devices=[]):
            # Seed only CPU construction; torch.manual_seed would also reset CUDA RNGs.
            torch.set_rng_state(torch.Generator(device="cpu").manual_seed(c.seed).get_state())
            self.reference_net = (reference_net if reference_net is not None else
                                  ReferenceNet(c.bins, c.reference_hidden, c.reference_layers)) if self.learn_reference else None
            self.observation_net = (observation_net if observation_net is not None else
                                    ObservationCovNet(c.bins, c.covariance_hidden)) if self.learn_covariance else None
            self.process_net = (process_net if process_net is not None else
                                ProcessCovNet(c.bins, c.covariance_hidden)) if self.learn_covariance else None
        if self.learn_covariance:
            if self.observation_net is self.process_net or (
                {p.data_ptr() for p in self.observation_net.parameters()} &
                {p.data_ptr() for p in self.process_net.parameters()}
            ):
                raise ValueError("Covariance branches must not share parameters.")
        self.register_buffer("_precision", torch.empty(0), persistent=False)

    def initial_state(self, batch_size):
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        c = self.config
        dtype, device = self._precision.dtype, self._precision.device
        if dtype not in (torch.float32, torch.float64):
            raise TypeError("Processor supports float32/complex64 and float64/complex128.")
        complex_dtype = torch.complex64 if dtype == torch.float32 else torch.complex128
        shape = (batch_size, c.bins)
        def real(value):
            return torch.full(shape, value, dtype=dtype, device=device)
        def complex_value(re, im):
            return torch.full(shape, complex(re, im), dtype=complex_dtype, device=device)
        def recurrent(net):
            return None if net is None else net.initial_state(batch_size, device=device, dtype=dtype)
        spectrum_scale = c.spectrum_scale
        return ProcessorState(
            complex_value(c.initial_weight_real, c.initial_weight_imag), real(c.initial_variance),
            complex_value(c.initial_reference_real/spectrum_scale, c.initial_reference_imag/spectrum_scale),
            real(c.initial_observation/spectrum_scale**2), real(c.initial_process), complex_value(0, 0),
            recurrent(self.reference_net), recurrent(self.observation_net), recurrent(self.process_net),
            torch.zeros(batch_size, device=device, dtype=torch.long),
        )

    def _validate(self, y, state, active, playback_reference):
        if y.ndim != 2 or y.shape[1] != self.config.bins or not y.is_complex():
            raise ValueError("Y must be complex [B,F] with configured F.")
        if y.device != self._precision.device or y.real.dtype != self._precision.dtype:
            raise ValueError("Move/cast the processor to match Y before initializing its state.")
        for name in ("weight", "variance", "reference", "observation", "process", "previous_residual"):
            tensor = getattr(state, name)
            dtype = y.dtype if name in ("weight", "reference", "previous_residual") else y.real.dtype
            if tensor.shape != y.shape or tensor.device != y.device or tensor.dtype != dtype:
                raise ValueError(f"Invalid shape/device/dtype for state.{name}.")
        if state.frame.shape != (y.shape[0],) or state.frame.device != y.device or state.frame.dtype != torch.long:
            raise ValueError("Invalid state.frame.")
        if active is None:
            active = torch.ones(y.shape[0], device=y.device, dtype=torch.bool)
        else:
            active = torch.as_tensor(active, device=y.device)
            if active.shape != (y.shape[0],) or active.dtype != torch.bool:
                raise ValueError("active must be bool [B].")
        if not self.learn_reference and self.config.traditional_reference == "aligned_playback":
            if playback_reference is None:
                raise ValueError("aligned_playback requires the actual delayed/gained playback spectrum.")
            if playback_reference.shape != y.shape or playback_reference.dtype != y.dtype or playback_reference.device != y.device:
                raise ValueError("playback_reference must match Y's shape, dtype and device.")
        return active

    def step(self, y, state, *, playback_reference=None, active=None):
        """Return E and explicit next state. Inactive outputs are zero, state is held."""
        e, next_state, _ = self._step(y, state, playback_reference, active, False)
        return e, next_state

    def step_with_trace(self, y, state, *, playback_reference=None, active=None):
        """As step, plus a tensor trace (not detached; caller chooses serialization)."""
        return self._step(y, state, playback_reference, active, True)

    def forward(self, y, state, *, playback_reference=None, active=None):
        return self.step(y, state, playback_reference=playback_reference, active=active)

    def _step(self, y, state, playback_reference, active, trace):
        c = self.config
        active = self._validate(y, state, active, playback_reference)
        scale = c.spectrum_scale
        y = y / scale
        if playback_reference is not None:
            playback_reference = playback_reference / scale
        valid = active[:, None]
        # Ignore padded values before any nonlinear operation (including NaNs).
        y = torch.where(valid, y, torch.zeros_like(y))
        ref_state = state.reference_state
        reference = state.reference
        mask = None
        if self.learn_reference and c.reference_index == "equation12_current":
            mask, ref_state = self.reference_net(y, state.previous_residual, ref_state, active=active)
            reference = mask * y
        elif not self.learn_reference:
            reference = playback_reference if c.traditional_reference == "aligned_playback" else state.previous_residual
        reference = torch.where(valid, reference, torch.zeros_like(y))

        e, weight, variance, gain = update_torch(
            y, reference, state.weight, state.variance, state.observation, state.process,
            c.transition, c.alpha, c.denominator_floor / scale**2,
        )
        if self.learn_reference and c.reference_index == "algorithm3_cache":
            mask, ref_state = self.reference_net(y, e, ref_state, active=active)
            next_reference = mask * y
        else:
            # equation12 stores R_m for inspection, but recomputes R on next call.
            next_reference = reference if self.learn_reference or c.traditional_reference == "aligned_playback" else e
        obs_state, proc_state = state.observation_state, state.process_state
        if self.learn_covariance:
            observation, obs_state = self.observation_net(e.abs(), obs_state, active=active)
            process, proc_state = self.process_net(state.weight.abs(), proc_state, active=active)
            observation = c.observation_scale * observation
            process = c.process_scale * process
        else:
            observation = c.smoothing * state.observation + (1 - c.smoothing) * e.abs().square()
            process = c.smoothing * state.process + (1 - c.smoothing) * (1 - c.transition**2) * state.weight.abs().square()
        def hold(new, old):
            return torch.where(valid, new, old)
        next_state = ProcessorState(
            hold(weight, state.weight), hold(variance, state.variance),
            hold(next_reference, state.reference), hold(observation, state.observation),
            hold(process, state.process), hold(e, state.previous_residual),
            ref_state, obs_state, proc_state, state.frame + active.long(),
        )
        details = None
        if trace:
            details = dict(frame_read=state.frame, frame_written=next_state.frame,
                           reference_used=reference, reference_written=next_state.reference,
                           observation_read=state.observation, process_read=state.process,
                           weight_read=state.weight, variance_read=state.variance,
                           observation_written=next_state.observation, process_written=next_state.process,
                           weight_written=next_state.weight, variance_written=next_state.variance,
                           gain=gain, mask=mask, process_net_input=state.weight.abs(),
                           reference_residual_input=state.previous_residual if c.reference_index == "equation12_current" else e,
                           recurrent_read=(state.reference_state, state.observation_state, state.process_state),
                           recurrent_written=(ref_state, obs_state, proc_state))
        return torch.where(valid, e, torch.zeros_like(e)) * scale, next_state, details
