"""
Common interface of all attacks.

Every attack only implements `perturb(x, y) -> x_adv`. Evaluation, sanity checks, result
logging and the gallery are shared and work automatically for each new attack.

Two families:
  Attack          - fixed budget eps (FGSM, PGD, chapter 8.1): maximise the loss inside the eps-ball,
  MinNormAttack   - no budget (DeepFool, C&W, chapter 8.2): find the SMALLEST perturbation that
                    changes the decision; the result of interest is ||delta|| per image.
Restarts wraps a fixed-budget attack and runs it R times (sanity check from Maciag & Sarwas, 2026).
"""
from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn


class Attack:
    #: short name used in result files and figure names
    name: str = "base"
    #: "linf" -> the evaluator checks ||x_adv - x||_inf <= eps ; "l2" / "none" -> no budget check
    norm: str = "linf"
    #: True for minimum-norm attacks (no eps; evaluated by evaluator.evaluate_min_norm)
    minimal: bool = False
    #: name used in figures and tables
    display_name: str = ""

    def __init__(self, model: nn.Module, eps: float):
        """
        model : RobustClassifier (input in [0,1], output logits) - frozen, eval mode
        eps   : perturbation budget in PIXEL units, e.g. 8/255
        """
        self.model = model
        self.eps = float(eps)
        self.last_info: Dict[str, torch.Tensor] = {}

    def perturb(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        x : clean images, shape (B, 3, 32, 32), values in [0, 1]  (a detached copy - you may modify it)
        y : true labels, shape (B,)
        returns x_adv : same shape, values in [0, 1]
        """
        raise NotImplementedError

    def params(self) -> Dict[str, Any]:
        """Hyper-parameters written to the result files (and later to the tables in chapter 8)."""
        return {"eps": self.eps}

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        # attacks need input gradients even if the caller is inside torch.no_grad()
        with torch.enable_grad():
            x_adv = self.perturb(x.clone().detach(), y.clone().detach())
        if x_adv is None:
            raise RuntimeError(f"{type(self).__name__}.perturb() returned None")
        return x_adv.detach()

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}" for k, v in self.params().items())
        return f"{type(self).__name__}({args})"


class MinNormAttack(Attack):
    """
    Minimum-norm attack (chapter 8.2): there is no budget eps. perturb(x, y) must return the closest
    point x_adv (in L2) that is classified differently than y:

        Delta(x) = min ||r||_2   subject to   argmax f(x + r) != y           (DeepFool, eq. 1)

    y is the label to move AWAY from. The evaluator passes the model's CLEAN PREDICTION (not the
    ground truth), exactly like the DeepFool definition - so Delta(x) is the distance from x to the
    nearest decision boundary. If an image cannot be fooled, return it unchanged (x_adv = x).

    perturb() may store per-image extras in self.last_info, e.g. {"n_iter": tensor(B)} - they are
    saved by the evaluator (optional).
    """
    norm = "l2"
    minimal = True

    def __init__(self, model: nn.Module):
        self.model = model
        self.eps = None
        self.last_info: Dict[str, torch.Tensor] = {}

    def params(self) -> Dict[str, Any]:
        return {}


class Restarts(Attack):
    """
    Runs a fixed-budget attack R times (each time with a different random start) and keeps, for every
    image, the first SUCCESSFUL adversarial example: an image counts as robust only if all R runs fail
    (Madry et al., 2018). Used for the sanity check "more restarts must not increase robust accuracy".
    Not meant for your own code - it only calls attack(x, y) R times.
    """

    def __init__(self, attack: Attack, restarts: int):
        if attack.minimal:
            raise ValueError("Restarts is meant for fixed-budget attacks (FGSM / PGD)")
        self.attack, self.restarts = attack, int(restarts)
        self.model, self.eps, self.norm = attack.model, attack.eps, attack.norm
        self.name = f"{attack.name}_r{self.restarts}"
        self.display_name = f"{attack.display_name or attack.name.upper()} ({self.restarts} restartów)"
        self.last_info = {}

    def params(self) -> Dict[str, Any]:
        return {**self.attack.params(), "restarts": self.restarts}

    def perturb(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        best = self.attack(x, y)
        with torch.no_grad():
            fooled = self.model(best).argmax(1) != y
        for _r in range(self.restarts - 1):
            if bool(fooled.all()):
                break
            cand = self.attack(x, y)
            with torch.no_grad():
                hit = self.model(cand).argmax(1) != y
            take = hit & ~fooled
            best[take] = cand[take]
            fooled |= hit
        return best
