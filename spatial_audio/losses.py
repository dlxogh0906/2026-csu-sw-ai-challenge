"""Auxiliary training losses: supervised contrastive (E11) and distillation (E13)."""

from __future__ import annotations

import torch
from torch import nn


def supcon_loss(embeddings: torch.Tensor, labels: torch.Tensor, temperature: float):
    """Supervised contrastive loss; every same-class sample in the batch is a positive."""
    z = nn.functional.normalize(embeddings, dim=-1)
    sim = z @ z.T / temperature
    n = z.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    positives = (labels[:, None] == labels[None, :]) & ~eye
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    counts = positives.sum(1)
    valid = counts > 0
    if not bool(valid.any()):
        return embeddings.sum() * 0.0
    per_sample = -(log_prob * positives).sum(1)[valid] / counts[valid]
    return per_sample.mean()


def distillation_loss(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float
) -> torch.Tensor:
    """KL divergence to the teacher's softened posterior, rescaled by T^2."""
    return (temperature * temperature) * nn.functional.kl_div(
        torch.log_softmax(student_logits / temperature, -1),
        torch.softmax(teacher_logits / temperature, -1),
        reduction="batchmean",
    )
