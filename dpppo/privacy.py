"""Poisson-sampled, per-record Gaussian gradient updates and RDP accounting."""

import math
import secrets

import torch


def poisson_indices(count, sample_rate):
    """Sample each row independently, skipping geometric gaps between selected rows."""
    if not 0.0 < sample_rate <= 1.0:
        raise ValueError('sample_rate must be in (0, 1]')
    if sample_rate == 1.0:
        yield from range(count)
        return
    rng = secrets.SystemRandom()
    log_skip = math.log1p(-sample_rate)
    index = -1
    while True:
        index += 1 + int(math.log1p(-rng.random()) / log_skip)
        if index >= count:
            return
        yield index


class PrivateGradient:
    """Jointly clip actor and critic gradients, accumulating one example at a time."""

    def __init__(self, parameters, *, max_norm, noise_multiplier, normalizer, generator):
        self.parameters = tuple(parameters)
        if not self.parameters or any(p.dtype != torch.float32 for p in self.parameters):
            raise ValueError('DP gradient aggregation requires float32 trainable parameters')
        if not math.isfinite(max_norm) or max_norm <= 0 or not math.isfinite(normalizer) or normalizer <= 0:
            raise ValueError('max_norm and normalizer must be finite and positive')
        if not math.isfinite(noise_multiplier) or noise_multiplier < 0:
            raise ValueError('noise_multiplier must be finite and nonnegative')
        self.max_norm = max_norm
        self.noise_std = noise_multiplier * max_norm
        self.normalizer = normalizer
        self.generator = generator
        self.sums = tuple(torch.zeros_like(p) for p in self.parameters)

    def add_example(self, loss):
        gradients = torch.autograd.grad(loss, self.parameters, allow_unused=True)
        with torch.no_grad():
            squared_norm = loss.new_zeros((), dtype=torch.float64)
            for gradient in gradients:
                if gradient is not None:
                    squared_norm += torch.linalg.vector_norm(gradient, dtype=torch.float64).square()
            norm = squared_norm.sqrt().item()
            if not math.isfinite(norm):
                return  # Map an invalid example gradient to the zero vector.
            scale = self.max_norm / max(self.max_norm, norm)
            for total, gradient in zip(self.sums, gradients, strict=True):
                if gradient is not None:
                    total.add_(gradient, alpha=scale)

    @torch.no_grad()
    def step(self, optimizer):
        """Add Gaussian noise and update, including when the Poisson batch is empty."""
        for parameter, total in zip(self.parameters, self.sums, strict=True):
            noise = torch.randn(total.shape, device=total.device, dtype=total.dtype, generator=self.generator)
            total.add_(noise, alpha=self.noise_std).div_(self.normalizer)
            parameter.grad = total
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        for total in self.sums:
            total.zero_()


class ZeroNoiseAccountant:
    """Report infinite epsilon for the clipped-gradient, zero-noise control."""

    def __init__(self):
        self.history = []

    def step(self, *, noise_multiplier, sample_rate):
        if noise_multiplier != 0:
            raise ValueError('The infinite-budget baseline requires zero noise')

    def get_epsilon(self, delta):
        return math.inf


def calibrate_noise(target_epsilon, delta, sample_rate, steps, requested_multiplier=None):
    if target_epsilon == math.inf:
        if requested_multiplier not in (None, 0.0):
            raise ValueError('epsilon=inf is the zero-noise baseline; omit the noise override or use 0')
        return 0.0, ZeroNoiseAccountant()
    if not math.isfinite(target_epsilon) or target_epsilon <= 0:
        raise ValueError('target_epsilon must be positive or inf')
    from opacus.accountants import RDPAccountant
    from opacus.accountants.utils import get_noise_multiplier

    multiplier = requested_multiplier
    if multiplier is None:
        multiplier = get_noise_multiplier(target_epsilon=target_epsilon, target_delta=delta,
                                          sample_rate=sample_rate, steps=steps, accountant='rdp')
    planned = RDPAccountant()
    planned.history = [(multiplier, sample_rate, steps)]
    epsilon = planned.get_epsilon(delta)
    if not math.isfinite(epsilon) or epsilon > target_epsilon:
        raise ValueError(f'noise multiplier {multiplier:g} exceeds the planned ε budget: {epsilon:g}')
    return multiplier, RDPAccountant()
