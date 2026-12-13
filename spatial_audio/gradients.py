"""Multi-task gradient handling: conflict diagnostics, PCGrad (E8a) and GradNorm (E8b)."""

from __future__ import annotations

import random

import torch


def flat_grads(losses, params, retain_last=False):
    """Per-task gradients over ``params``, flattened."""
    out = []
    for i, loss in enumerate(losses):
        grads = torch.autograd.grad(
            loss, params, retain_graph=(i < len(losses) - 1) or retain_last, allow_unused=True
        )
        out.append(
            torch.cat(
                [
                    (g if g is not None else torch.zeros_like(p)).reshape(-1)
                    for g, p in zip(grads, params)
                ]
            )
        )
    return out


def pcgrad_project(task_grads: list[torch.Tensor]) -> torch.Tensor:
    """Drop the component of each task gradient that opposes another task."""
    projected = [g.clone() for g in task_grads]
    indices = list(range(len(task_grads)))
    for i in range(len(task_grads)):
        random.shuffle(indices)
        for j in indices:
            if i == j:
                continue
            dot = torch.dot(projected[i], task_grads[j])
            if dot < 0:
                projected[i] = (
                    projected[i] - dot / (task_grads[j].dot(task_grads[j]) + 1e-12) * task_grads[j]
                )
    return torch.stack(projected).sum(0)


def write_grads(total: torch.Tensor, params):
    offset = 0
    for p in params:
        n = p.numel()
        p.grad = total[offset : offset + n].view_as(p).clone()
        offset += n


class GradNorm:
    """Learned task weights that keep the two tasks' gradient magnitudes balanced."""

    def __init__(self, shared_params, *, alpha: float, lr: float, device):
        self.weights = torch.nn.Parameter(torch.ones(2, device=device))
        self.optimizer = torch.optim.Adam([self.weights], lr=lr)
        self.target_param = [p for p in shared_params if p.dim() == 4][-1]
        self.alpha = alpha
        self.initial_losses = None

    def weighted_loss(self, loss_class: torch.Tensor, loss_az: torch.Tensor) -> torch.Tensor:
        """Update the task weights, then return the loss weighted by them."""
        losses = torch.stack([loss_class.detach(), loss_az.detach()])
        if self.initial_losses is None:
            self.initial_losses = losses.clone()
        weighted = [self.weights[0] * loss_class, self.weights[1] * loss_az]
        norms = torch.stack(
            [
                torch.autograd.grad(w, self.target_param, retain_graph=True, create_graph=True)[
                    0
                ].norm()
                for w in weighted
            ]
        )
        with torch.no_grad():
            ratio = losses / self.initial_losses.clamp_min(1e-8)
            target = norms.mean() * (ratio / ratio.mean()).pow(self.alpha)
        self.optimizer.zero_grad(set_to_none=True)
        (norms - target).abs().sum().backward(retain_graph=True)
        self.optimizer.step()
        with torch.no_grad():
            self.weights.clamp_(min=1e-3)
            self.weights.mul_(2.0 / self.weights.sum())
        return self.weights[0].detach() * loss_class + self.weights[1].detach() * loss_az
