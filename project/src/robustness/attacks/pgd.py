"""
PGD - Projected Gradient Descent, L_inf (Madry et al., ICLR 2018).

    x_0     = clip( x + U(-eps, eps), 0, 1 )                              (random start)
    x_{t+1} = Proj_{B_inf(x, eps)} ( x_t + alpha * sign( grad L_CE(F(x_t), y) ) ),  t = 0..K-1
    then clip to [0, 1] after every step

Proj_{B_inf(x, eps)}(z) = x + clip(z - x, -eps, eps)  - element-wise clipping of the
perturbation, which is the exact Euclidean projection onto the L_inf ball.
Plan badawczy: eps = 8/255 (+ sweep), alpha = eps/4 (= 2/255 for eps = 8/255), K = 20.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F  # noqa: F401  (you will need it)

from project.src.robustness.attacks.base import Attack


class PGD(Attack):
    name = "pgd"
    norm = "linf"

    def __init__(self, model, eps: float, alpha: Optional[float] = None, steps: int = 20,
                 random_start: bool = True):
        super().__init__(model, eps)
        self.alpha = float(alpha) if alpha is not None else self.eps / 4
        self.steps = int(steps)
        self.random_start = bool(random_start)

    def params(self):
        return {"eps": self.eps, "alpha": self.alpha, "steps": self.steps, "random_start": self.random_start}

    def prepare(self, x: torch.Tensor, y: torch.Tensor):
        """Called ONCE per batch before the loop. Nothing to prepare for PGD (track A); the attacks on the
        representation (attacks/feature.py, chapter 8.4) override it to store the clean features f(x)."""
        pass

    def loss(self, x_adv: torch.Tensor, y: torch.Tensor):
        """Objective MAXIMISED by the loop. Track A (8.1): cross-entropy of the linear head w.r.t. the true
        labels. The attacks of track B override only this method - the loop below stays the same."""
        return F.cross_entropy(self.model(x_adv), y)

    def perturb(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # hook for the subclasses (8.4): e.g. z_clean = f(x) computed once, not in every step
        self.prepare(x, y)

        # if x_0: noise in range [-eps , eps]
        if self.random_start:
            x_adv = torch.clamp(x + torch.empty_like(x).uniform_(-self.eps, self.eps), 0.0, 1.0)
        else:
            x_adv = x.clone()

        # PGD performs perturbations iterativealy in order to avoid perturbations getting stuck
        # in saddle points

        for _ in range(self.steps):
            x_adv.requires_grad_(True)

            # the objective comes from self.loss: CE for PGD (identical to before), feature losses in 8.4
            loss = self.loss(x_adv, y)

            grad = torch.autograd.grad(loss, [x_adv], retain_graph=False, create_graph=False)[0]

            # gradient stap of length alpha in the direction where the loss is greater
            x_adv = x_adv.detach() + self.alpha * grad.sign()

            # projection in l inf norm in range - eps + eps
            eta = torch.clamp(x_adv - x, -self.eps, self.eps)

            # clip to the allowed dimentionality of pixels [0,1]
            x_adv = torch.clamp(x + eta , 0.0, 1.0)


        return x_adv.detach()
