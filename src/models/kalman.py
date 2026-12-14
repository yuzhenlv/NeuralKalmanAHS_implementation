import numpy as np


def update(y, reference, weight, variance, observation, process, transition, alpha):
    residual = y - reference * weight
    denominator = variance * np.abs(reference) ** 2 + observation
    gain = variance * np.conj(reference) / np.maximum(denominator, 1e-12)
    next_weight = transition * (weight + gain * residual)
    next_variance = transition**2 * (1 - alpha * (gain * reference).real) * variance + process
    return residual, next_weight, next_variance, gain


def update_torch(y, reference, weight, variance, observation, process, transition, alpha,
                 denominator_floor=1e-12):
    """Run one batched, diagonal Kalman update with tensors shaped ``[B, F]``.

    ``y``, ``reference`` and ``weight`` must be complex tensors; ``variance``,
    ``observation`` and ``process`` must be real tensors on the same device.
    The formula deliberately mirrors :func:`update`, which remains the NumPy
    numerical reference for this project.
    """
    import torch

    tensors = (y, reference, weight, variance, observation, process)
    if any(tensor.ndim != 2 for tensor in tensors):
        raise ValueError("All Kalman inputs must have shape [B, F].")
    if any(tensor.shape != y.shape for tensor in tensors[1:]):
        raise ValueError("All Kalman inputs must have the same [B, F] shape.")
    if not (y.is_complex() and reference.is_complex() and weight.is_complex()):
        raise TypeError("y, reference and weight must be complex tensors.")
    if any(tensor.is_complex() for tensor in (variance, observation, process)):
        raise TypeError("variance, observation and process must be real tensors.")
    if any(tensor.device != y.device for tensor in tensors[1:]):
        raise ValueError("All Kalman inputs must be on the same device.")

    residual = y - reference * weight
    denominator = variance * reference.abs().square() + observation
    denominator = torch.clamp_min(denominator, denominator_floor)
    gain = variance * reference.conj() / denominator
    next_weight = transition * (weight + gain * residual)
    next_variance = (transition ** 2) * (1 - alpha * (gain * reference).real) * variance + process
    return residual, next_weight, next_variance, gain


class Kalman:
    def __init__(self, bins, transition, alpha, smoothing):
        self.transition = transition
        self.alpha = alpha
        self.smoothing = smoothing
        self.reference = np.zeros(bins, dtype=complex)
        self.weight = np.zeros_like(self.reference)
        self.variance = np.ones(bins)
        self.observation = np.ones(bins)
        self.process = np.full(bins, 1e-3)

    def step(self, spectrum):
        residual, weight, variance, _ = update(
            spectrum, self.reference, self.weight, self.variance, self.observation,
            self.process, self.transition, self.alpha
        )
        mix = 1 - self.smoothing
        self.observation = self.smoothing * self.observation + mix * np.abs(residual)**2
        self.process = self.smoothing * self.process + mix * (1 - self.transition**2) * np.abs(self.weight)**2
        self.weight, self.variance, self.reference = weight, variance, residual
        return residual
