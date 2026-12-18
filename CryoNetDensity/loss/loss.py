"""Per-map weighted residual and correlation losses."""

import torch


def map_loss(prediction, objective, state, target, mask):
    dims = (1, 2, 3, 4)
    prediction = prediction.float()
    weights = 0.1 + 0.9 * mask
    density = ((prediction - objective).abs() * weights).sum(dims) / weights.sum(dims)

    weights = mask.clamp_min(0.01)
    total = weights.sum(dims, keepdim=True)
    reconstructed = state - prediction
    x = target - (target * weights).sum(dims, keepdim=True) / total
    y = reconstructed - (reconstructed * weights).sum(dims, keepdim=True) / total
    energy = (weights * x.square()).sum(dims) * (weights * y.square()).sum(dims)
    # Clamp before the square root to keep gradients finite for constant maps.
    pcc = (weights * x * y).sum(dims) / energy.clamp_min(1e-8).sqrt()
    pcc = torch.where(energy > 1e-8, pcc, 0.0)
    return density.mean() + 0.1 * (1.0 - pcc).mean()
