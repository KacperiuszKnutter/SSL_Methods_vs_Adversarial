"""
Infrastructure test: Restarts (sanity check (iii) of Maciag & Sarwas, VISAPP 2026 - "multiple PGD
restarts must produce similar or lower robust accuracy than a single run"). Uses YOUR PGD.

    python -m pytest project/tests/test_restarts.py -q
"""
import torch
import torch.nn as nn

from project.src.robustness.attacks import PGD, Restarts


def test_restarts_are_never_weaker_than_one_run():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 10)).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    x = 0.1 + 0.8 * torch.rand(64, 3, 32, 32)
    with torch.no_grad():
        y = model(x).argmax(1)
    eps = 0.5 / 255
    torch.manual_seed(1)
    single = PGD(model, eps, steps=5)(x, y)
    torch.manual_seed(1)  # same first run -> restarts can only ADD successes
    multi = Restarts(PGD(model, eps, steps=5), restarts=5)(x, y)
    with torch.no_grad():
        acc1 = (model(single).argmax(1) == y).float().mean().item()
        acc5 = (model(multi).argmax(1) == y).float().mean().item()
    assert acc5 <= acc1 + 1e-9, f"robust accuracy with 5 restarts {acc5:.3f} > single run {acc1:.3f}"
    assert (multi - x).abs().max() <= eps + 1e-6, "Restarts must keep the L_inf budget"
