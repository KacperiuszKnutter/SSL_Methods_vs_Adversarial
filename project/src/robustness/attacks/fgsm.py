"""
FGSM - Fast Gradient Sign Method (Goodfellow, Shlens, Szegedy, ICLR 2015).

    delta  = eps * sign( grad_x  L_CE( F(x), y ) )
    x_adv  = clip( x + delta, 0, 1 )

One gradient step: the network is linearised around x and every pixel is moved by exactly
eps in the direction that increases the loss (the maximiser of a linear function over the
L_inf ball is a vertex of the ball - hence the sign()).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: F401  (you will need it)

from project.src.robustness.attacks.base import Attack


class FGSM(Attack):
    name = "fgsm"
    norm = "linf"

    def perturb(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Tests: python -m pytest project/tests/test_attacks.py -k fgsm -q

        delta = eps * sign( grad_x  L_CE( F(x), y ) )
        x_adv  = clip( x + delta, 0, 1 )

        One grad step: the network is linearised around x and every pixel is moved by exactly eps
        in the direction that increases the loss (the maximiser of a linear function over the L_inf ball
        is a vertex of the ball - hence the sign()).
        """
        # follow grad on entry
        x_adv = x.clone().detach().requires_grad_(True)

        # forward pass through the frozen encoder
        logits = self.model(x_adv)
        # CE
        loss = F.cross_entropy(logits, y)

        # calculate the gradient loss for x_adv
        grad = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)[0]

        # move torwards rising gradient of eps in norm L inf
        x_adv = x_adv + self.eps * grad.sign()

        # projection in [0 , 1] range clamp
        return torch.clamp(x_adv, 0.0, 1.0).detach()

