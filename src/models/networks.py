"""Stateful neural branches specified for NeuralKalmanAHS Algorithm 3."""

from __future__ import annotations

import torch
from torch import nn


ReferenceState = tuple[torch.Tensor, torch.Tensor]
CovarianceState = tuple[torch.Tensor, torch.Tensor]


def _active_mask(active, batch_size, device):
    if active is None:
        return None
    mask = torch.as_tensor(active, device=device, dtype=torch.bool)
    if mask.shape != (batch_size,):
        raise ValueError("active must have shape [B].")
    return mask


def _merge_lstm_state(previous, proposed, active):
    """Keep each inactive recording's recurrent state unchanged."""
    if active is None:
        return proposed
    if previous[0].ndim == 3:
        mask = active.view(1, -1, 1)
    else:
        mask = active.view(-1, 1)
    return tuple(torch.where(mask, new, old) for old, new in zip(previous, proposed))


class ReferenceNet(nn.Module):
    """NNR: a two-layer unidirectional LSTM that predicts a magnitude mask."""

    def __init__(self, bins=65, hidden_size=300, num_layers=2):
        super().__init__()
        if bins <= 0 or hidden_size <= 0 or num_layers <= 0:
            raise ValueError("bins, hidden_size and num_layers must be positive.")
        self.bins = bins
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(
            input_size=2 * bins,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.projection = nn.Linear(hidden_size, bins)

    def initial_state(self, batch_size, *, device, dtype):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if not torch.empty((), dtype=dtype).is_floating_point():
            raise TypeError("LSTM state dtype must be real floating point.")
        shape = (self.num_layers, batch_size, self.hidden_size)
        return (torch.zeros(shape, device=device, dtype=dtype), torch.zeros(shape, device=device, dtype=dtype))

    def _validate(self, microphone, residual, state):
        if microphone.ndim != 2 or microphone.shape[1] != self.bins:
            raise ValueError(f"microphone must have shape [B, {self.bins}].")
        if residual.shape != microphone.shape:
            raise ValueError("residual and microphone must have the same [B, F] shape.")
        if not microphone.is_complex() or not residual.is_complex():
            raise TypeError("microphone and residual must be complex spectra.")
        if microphone.device != residual.device or microphone.dtype != residual.dtype:
            raise ValueError("microphone and residual must share device and dtype.")
        expected = (self.num_layers, microphone.shape[0], self.hidden_size)
        if state[0].shape != expected or state[1].shape != expected:
            raise ValueError(f"ReferenceNet state must have shape {expected}.")
        if state[0].device != microphone.device or state[1].device != microphone.device:
            raise ValueError("ReferenceNet state and spectra must share a device.")
        if state[0].dtype != microphone.real.dtype or state[1].dtype != microphone.real.dtype:
            raise ValueError("ReferenceNet state precision must match the spectra.")

    def forward(self, microphone, residual, state: ReferenceState | None = None, *, active=None):
        """Return a real mask ``[B,F]`` and the state for the next frame.

        Inactive batch entries still produce a value for shape consistency, but
        retain their previous recurrent state and must be excluded by the
        caller's valid-frame mask.
        """
        if state is None:
            state = self.initial_state(
                microphone.shape[0], device=microphone.device, dtype=microphone.real.dtype
            )
        self._validate(microphone, residual, state)
        active = _active_mask(active, microphone.shape[0], microphone.device)
        features = torch.cat((microphone.abs(), residual.abs()), dim=1).unsqueeze(1)
        encoded, proposed_state = self.lstm(features, state)
        mask = torch.sigmoid(self.projection(encoded[:, 0, :]))
        return mask, _merge_lstm_state(state, proposed_state, active)

    @staticmethod
    def masked_reference(microphone, mask):
        if microphone.shape != mask.shape:
            raise ValueError("microphone and mask must have the same [B, F] shape.")
        if not microphone.is_complex() or mask.is_complex():
            raise TypeError("masked_reference requires complex microphone and real mask tensors.")
        return microphone * mask


class CovarianceNet(nn.Module):
    """Shared implementation for NNΨ1 and NNΨ2; instantiate branches separately."""

    def __init__(self, bins=65, hidden_size=65):
        super().__init__()
        if bins <= 0 or hidden_size <= 0:
            raise ValueError("bins and hidden_size must be positive.")
        self.bins = bins
        self.hidden_size = hidden_size
        self.cell = nn.LSTMCell(bins, hidden_size)
        self.projection = nn.Linear(hidden_size, bins)

    def initial_state(self, batch_size, *, device, dtype):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if not torch.empty((), dtype=dtype).is_floating_point():
            raise TypeError("LSTMCell state dtype must be real floating point.")
        shape = (batch_size, self.hidden_size)
        return (torch.zeros(shape, device=device, dtype=dtype), torch.zeros(shape, device=device, dtype=dtype))

    def _validate(self, features, state):
        if features.ndim != 2 or features.shape[1] != self.bins:
            raise ValueError(f"features must have shape [B, {self.bins}].")
        if not features.is_floating_point() or features.is_complex():
            raise TypeError("Covariance features must be real floating-point magnitudes.")
        expected = (features.shape[0], self.hidden_size)
        if state[0].shape != expected or state[1].shape != expected:
            raise ValueError(f"Covariance state must have shape {expected}.")
        if state[0].device != features.device or state[1].device != features.device:
            raise ValueError("Covariance state and features must share a device.")
        if state[0].dtype != features.dtype or state[1].dtype != features.dtype:
            raise ValueError("Covariance state precision must match the features.")

    def forward(self, features, state: CovarianceState | None = None, *, active=None):
        """Return a real sigmoid-bounded variance estimate and next LSTMCell state."""
        if state is None:
            state = self.initial_state(features.shape[0], device=features.device, dtype=features.dtype)
        self._validate(features, state)
        active = _active_mask(active, features.shape[0], features.device)
        proposed_state = self.cell(features, state)
        variance = torch.sigmoid(self.projection(proposed_state[0]))
        return variance, _merge_lstm_state(state, proposed_state, active)


class ObservationCovNet(CovarianceNet):
    """NNΨ1: estimate next-frame observation covariance from ``abs(E_m)``."""


class ProcessCovNet(CovarianceNet):
    """NNΨ2: estimate next-frame process covariance from old ``abs(W_m)``."""
