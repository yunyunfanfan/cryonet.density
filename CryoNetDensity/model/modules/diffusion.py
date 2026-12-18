from __future__ import annotations

import numpy as np
import torch
from torch import nn


def _extract(values: torch.Tensor, timesteps: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    return values.gather(0, timesteps).reshape(timesteps.shape[0], *((1,) * (len(shape) - 1)))


class ConditionalBrownianBridge(nn.Module):
    """Brownian bridge with a linear schedule and one posterior transition."""

    def __init__(
        self,
        denoise_fn: nn.Module,
        num_timesteps: int = 1000,
        max_var: float = 1.0,
        mt_type: str = "linear",
    ) -> None:
        super().__init__()
        if num_timesteps != 1000 or max_var != 1.0 or mt_type != "linear":
            raise ValueError("the released model requires T=1000, max_var=1, and a linear bridge")
        self.denoise_fn = denoise_fn
        self.num_timesteps = int(num_timesteps)
        m_t = torch.tensor(np.linspace(0.001, 0.999, num_timesteps), dtype=torch.float32)
        self.register_buffer("m_t", m_t)
        self.register_buffer("variance_t", 2.0 * (m_t - m_t.square()) * max_var)

    def q_sample(
        self,
        target: torch.Tensor,
        source: torch.Tensor,
        timesteps: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        noise = torch.randn_like(target) if noise is None else noise
        m_t = _extract(self.m_t, timesteps, target.shape)
        sigma_t = _extract(self.variance_t, timesteps, target.shape).sqrt()
        objective = m_t * (source - target) + sigma_t * noise
        state = (1.0 - m_t) * target + m_t * source + sigma_t * noise
        return state, objective

    @torch.no_grad()
    def sample(self, source: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """Run the paper's default 999 -> 0 posterior transition (2 NFE)."""
        state = source
        batch = source.shape[0]
        t = torch.full((batch,), 999, dtype=torch.long, device=source.device)
        t_next = torch.zeros_like(t)

        objective = self.denoise_fn(state, t, source, condition)
        target_recon = (state - objective).clamp(0.0, 1.0)

        m_t = _extract(self.m_t, t, state.shape)
        m_next = _extract(self.m_t, t_next, state.shape)
        var_t = _extract(self.variance_t, t, state.shape)
        var_next = _extract(self.variance_t, t_next, state.shape)
        posterior_variance = (
            (var_t - var_next * (1.0 - m_t).square() / (1.0 - m_next).square()) * var_next / var_t
        )
        posterior_variance = posterior_variance.clamp_min(0.0)
        residual_scale = ((var_next - posterior_variance).clamp_min(0.0) / var_t).sqrt()
        posterior_mean = (
            (1.0 - m_next) * target_recon
            + m_next * source
            + residual_scale * (state - (1.0 - m_t) * target_recon - m_t * source)
        )
        state = posterior_mean + posterior_variance.sqrt() * torch.randn_like(state)

        objective = self.denoise_fn(state, t_next, source, condition)
        return (state - objective).clamp(0.0, 1.0)
