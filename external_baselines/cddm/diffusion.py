"""Categorical forward chains and the exact x0-mixture reverse posterior.

All matrices use the row-stochastic convention Q[source, destination].
This is the transpose of the column-stochastic notation in the CDDM paper.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def layoutdiffusion_type_schedule(steps: int):
    """Official LayoutDiffusion type-token coefficients (matrix_policy=1).

    Reference: microsoft/LayoutGeneration commit
    1498ff300710b4fc204aece537582d37ca447fc7,
    LayoutDiffusion/improved-diffusion/improved_diffusion/discrete_diffusion.py,
    alpha_schedule lines118--135. See the preserved reference and MIT license.

    Returns native self-preservation a_t and absorption c_t. The first 80%
    preserve categories; the last 20% progressively corrupt them. Endpoint
    cumulative absorption .9998 is intentionally NOT silently changed to 1.
    """
    if steps < 2:
        raise ValueError("reference schedule needs at least two steps")
    early = max(1, steps * 4 // 5)
    late = steps - early

    def segment(start, end, count):
        # Native 100/200-step schedules always have >=2 samples per segment.
        # Tiny CPU smoke schedules retain the segment endpoint when count=1.
        if count == 1:
            return torch.tensor([end], dtype=torch.float64)
        return torch.linspace(start, end, count, dtype=torch.float64)

    retained = torch.cat((torch.ones(1, dtype=torch.float64),
                          segment(.99999, .9999, early),
                          segment(.9999, .000009, late)))
    absorbed = torch.cat((torch.zeros(1, dtype=torch.float64),
                          segment(.000009, .00009, early),
                          segment(.00009, .9998, late)))
    alpha = retained[1:] / retained[:-1]
    gamma = 1 - (1 - absorbed[1:]) / (1 - absorbed[:-1])
    return alpha, gamma


def late_schedule(steps: int, power: float = 4.0):
    """Explicit late-corruption fallback; NOT claimed to be LayoutDiffusion code.

    Cumulative absorption is (t/T)^power, reaching the absorbing endpoint
    exactly. The self-preservation schedule delays category corruption too.
    See SPECIFICATION.md for the unresolved reference-schedule limitation.
    """
    if steps < 1 or power <= 0:
        raise ValueError("steps and power must be positive")
    fraction = torch.arange(steps + 1, dtype=torch.float64) / steps
    cumulative_absorb = fraction.pow(power)
    gamma = 1 - (1 - cumulative_absorb[1:]) / (1 - cumulative_absorb[:-1])
    alpha = 1 - .1 * fraction[1:].pow(power)
    return alpha, gamma


def base_kernel(kind: str, bins: int = 256, *, variance: float = 2.,
                smoothness: float = 1., prior=None):
    """CDDM Eqs.7--9, before self-preservation and absorption."""
    if bins < 2:
        raise ValueError("at least two bins required")
    index = torch.arange(bins, dtype=torch.float64)
    source, destination = index[:, None], index[None, :]
    if kind == "coordinate":
        if variance <= 0:
            raise ValueError("variance must be positive")
        weights = torch.exp(-(source - destination).square() / (2 * variance))
    elif kind == "dimension":
        # The paper indexes categories from 1, not 0 (Eq.8 denominator).
        relative = (source - destination) / (source + destination + 2)
        weights = torch.exp(-smoothness * relative.square())
    elif kind == "boolean":
        if prior is None:
            raise ValueError("boolean transitions require the training prior")
        prior = torch.as_tensor(prior, dtype=torch.float64)
        if prior.shape != (bins,) or (prior < 0).any() or prior.sum() <= 0:
            raise ValueError("prior must be a nonnegative, nonempty bins-vector")
        weights = prior[None].expand(bins, -1).clone()
    elif kind == "uniform":
        weights = torch.ones(bins, bins, dtype=torch.float64)
    else:
        raise ValueError(f"unknown transition kind: {kind}")
    return weights / weights.sum(-1, keepdim=True)


def transition_matrix(base, alpha: float, gamma: float, *, valid=None):
    """CDDM Eq.6 with absorbing ID K; boolean invalid sources project to prior.

    For valid boolean sources Eq.9 is alpha*I + (1-alpha)*prior.
    Invalid sources use the prior directly, without an invalid self-loop.
    """
    if not 0 <= alpha <= 1 or not 0 <= gamma <= 1:
        raise ValueError("alpha and gamma must be probabilities")
    base = torch.as_tensor(base, dtype=torch.float64)
    size = base.shape[0]
    if base.shape != (size, size):
        raise ValueError("base must be square")
    normal = (1 - alpha) * base + alpha * torch.eye(size, dtype=base.dtype)
    if valid is not None:
        valid = torch.as_tensor(valid, dtype=torch.bool)
        normal[~valid] = base[~valid]
        normal[:, ~valid] = 0
        normal /= normal.sum(-1, keepdim=True)
    result = torch.zeros(size + 1, size + 1, dtype=base.dtype)
    result[:size, :size] = (1 - gamma) * normal
    result[:size, size] = gamma
    result[size, size] = 1
    return result


class DiscreteChain(nn.Module):
    """Precomputed Markov chain with exact forward and reverse probabilities."""

    def __init__(self, base, alpha, gamma, *, valid=None):
        super().__init__()
        matrices = [transition_matrix(base, float(a), float(g), valid=valid)
                    for a, g in zip(alpha, gamma)]
        if not matrices:
            raise ValueError("empty diffusion schedule")
        cumulative = [torch.eye(matrices[0].shape[0], dtype=torch.float64)]
        for matrix in matrices:
            cumulative.append(cumulative[-1] @ matrix)
        # Deterministic from config and train priors; exclude redundant matrices
        # from checkpoints (hundreds of MB at the native 256 bins / 100 steps).
        self.register_buffer("transitions", torch.stack(matrices).float(), persistent=False)
        self.register_buffer("cumulative", torch.stack(cumulative).float(), persistent=False)
        self.bins = matrices[0].shape[0] - 1
        self.steps = len(matrices)

    def q_probs(self, clean, time):
        return self.cumulative[time, clean]

    def q_sample(self, clean, time, *, generator=None):
        probabilities = self.q_probs(clean, time)
        return torch.multinomial(probabilities.reshape(-1, self.bins + 1), 1,
                                 generator=generator).reshape(clean.shape)

    def reverse_probs(self, clean_probs, noisy, time):
        """Sum q(x[t-1]|x[t],x0) p_model(x0|x[t]) exactly (paper Eq.10).

        clean_probs [...,K] and noisy/time [...] support per-token times.
        Impossible x0 hypotheses have zero posterior mass; numerical clipping
        is used only on their zero denominators, then the mixture is normalized.
        """
        shape = noisy.shape
        noisy, time = noisy.reshape(-1), torch.broadcast_to(time, shape).reshape(-1)
        if ((time < 1) | (time > self.steps)).any():
            raise ValueError("reverse time must be in 1..T")
        probability = clean_probs.reshape(-1, clean_probs.shape[-1])
        if probability.shape[-1] == self.bins:
            probability = F.pad(probability, (0, 1))
        elif probability.shape[-1] != self.bins + 1:
            raise ValueError("wrong clean vocabulary size")
        output = torch.empty_like(probability)
        # Avoid allocating [all_tokens,K,K] at once for long native sequences.
        for t in time.unique().tolist():
            selected = time == t
            observed = noisy[selected]
            previous = self.cumulative[t - 1]
            denominator = self.cumulative[t][:, observed].T
            weight = torch.where(denominator > 1e-30,
                                 probability[selected] / denominator.clamp_min(1e-30), 0)
            result = (weight @ previous) * self.transitions[t - 1][:, observed].T
            normalizer = result.sum(-1, keepdim=True)
            if (normalizer <= 0).any():
                raise ValueError("observed token has no possible reverse predecessor")
            output[selected] = result / normalizer
        return output.reshape(*shape, self.bins + 1)

    def posterior(self, clean, noisy, time):
        return self.reverse_probs(F.one_hot(clean, self.bins).float(), noisy, time)

    def reverse_sample(self, clean_probs, noisy, time, *, generator=None):
        probabilities = self.reverse_probs(clean_probs, noisy, time)
        return torch.multinomial(probabilities.reshape(-1, self.bins + 1), 1,
                                 generator=generator).reshape(noisy.shape)

    def loss(self, clean_logits, clean, noisy, time):
        """Unreduced discrete ELBO: reconstruction at t=1, posterior KL later."""
        model = self.reverse_probs(clean_logits.softmax(-1), noisy, time)
        target = self.posterior(clean, noisy, time)
        kl = (target * (target.clamp_min(1e-30).log() - model.clamp_min(1e-30).log())).sum(-1)
        reconstruction = F.cross_entropy(clean_logits.reshape(-1, self.bins),
                                         clean.reshape(-1), reduction="none").reshape(clean.shape)
        return torch.where(time == 1, reconstruction, kl)
