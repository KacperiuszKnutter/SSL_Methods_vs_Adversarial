"""
Tests for the attacks implemented in project/src/robustness/attacks/.

Run from the Dyplom root:
    python -m pytest project/tests/test_attacks.py -q            # all
    python -m pytest project/tests/test_attacks.py -k fgsm -q    # only FGSM

The tests use a small LINEAR classifier on raw pixels instead of a real network:
  - they run on CPU in a few seconds and need no dataset,
  - for a linear model the cross-entropy is CONVEX in x, so e.g. "FGSM increases the loss of
    every single image" is a mathematical guarantee (first-order Taylor bound), not luck.
Images are drawn from [0.1, 0.9], so with eps = 8/255 clipping to [0,1] never kicks in.
"""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from project.src.robustness.attacks import FGSM, PGD

EPS = 8 / 255
TOL = 1e-6


@pytest.fixture
def setup():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 10))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    x = 0.1 + 0.8 * torch.rand(32, 3, 32, 32)
    with torch.no_grad():
        y = model(x).argmax(1)  # labels = model's own predictions -> clean accuracy 100%
    return model, x, y


def per_sample_loss(model, x, y):
    with torch.no_grad():
        return F.cross_entropy(model(x), y, reduction="none")


def assert_valid(x, x_adv, eps):
    assert x_adv.shape == x.shape, "x_adv must have the same shape as x"
    assert x_adv.dtype == x.dtype, "x_adv must have the same dtype as x"
    assert not x_adv.requires_grad, "return a tensor without graph history (.detach())"
    assert x_adv.min() >= 0 and x_adv.max() <= 1, "x_adv must stay in [0, 1] (clip/clamp)"
    linf = (x_adv - x).abs().max().item()
    assert linf <= eps + TOL, f"||x_adv - x||_inf = {linf:.6f} exceeds eps = {eps:.6f}"


# ----------------------------------------------------------------------------- FGSM
def test_fgsm_output_is_valid(setup):
    model, x, y = setup
    assert_valid(x, FGSM(model, EPS)(x, y), EPS)


def test_fgsm_moves_every_pixel_by_exactly_eps(setup):
    model, x, y = setup
    delta = FGSM(model, EPS)(x, y) - x
    frac = ((delta.abs() - EPS).abs() < 1e-5).float().mean().item()
    assert frac > 0.999, (f"only {frac * 100:.2f}% of pixels moved by exactly eps - FGSM uses the SIGN "
                          f"of the gradient, so every pixel should move by +eps or -eps")


def test_fgsm_increases_loss_of_every_image(setup):
    model, x, y = setup
    before = per_sample_loss(model, x, y)
    after = per_sample_loss(model, FGSM(model, EPS)(x, y), y)
    assert (after > before).all(), (f"loss decreased for {(after <= before).sum().item()} images - "
                                     f"are you stepping WITH the gradient (+) and using the true labels?")


def test_fgsm_follows_the_gradient_direction(setup):
    model, x, y = setup
    xg = x.clone().requires_grad_(True)
    grad, = torch.autograd.grad(F.cross_entropy(model(xg), y), xg)
    delta = FGSM(model, EPS)(x, y) - x
    agree = ((delta.sign() == grad.sign()) | (grad == 0)).float().mean().item()
    assert agree > 0.999, f"perturbation sign agrees with the gradient sign only for {agree * 100:.1f}% of pixels"


def test_fgsm_does_not_modify_model_or_input(setup):
    model, x, y = setup
    w_before = [p.clone() for p in model.parameters()]
    x_before = x.clone()
    FGSM(model, EPS)(x, y)
    assert all(torch.equal(a, b) for a, b in zip(w_before, model.parameters())), "model weights changed!"
    assert all(p.grad is None for p in model.parameters()), "gradients accumulated in model parameters"
    assert torch.equal(x, x_before), "the input tensor x was modified in place"


# ----------------------------------------------------------------------------- PGD
def test_pgd_output_is_valid(setup):
    model, x, y = setup
    torch.manual_seed(1)
    assert_valid(x, PGD(model, EPS, steps=10)(x, y), EPS)


def test_pgd_projection_keeps_budget_even_with_huge_step(setup):
    model, x, y = setup
    torch.manual_seed(1)
    x_adv = PGD(model, EPS, alpha=10 * EPS, steps=5)(x, y)
    assert_valid(x, x_adv, EPS)  # fails if the projection onto the eps-ball is missing


def test_pgd_one_step_without_random_start_equals_fgsm(setup):
    model, x, y = setup
    x_pgd = PGD(model, EPS, alpha=EPS, steps=1, random_start=False)(x, y)
    x_fgsm = FGSM(model, EPS)(x, y)
    assert torch.allclose(x_pgd, x_fgsm, atol=1e-6), "PGD(steps=1, alpha=eps, no random start) should equal FGSM"


def test_pgd_random_start_changes_the_result(setup):
    model, x, y = setup
    torch.manual_seed(1)
    a = PGD(model, EPS, steps=1, random_start=True)(x, y)
    b = PGD(model, EPS, steps=1, random_start=False)(x, y)
    assert not torch.allclose(a, b), "random_start=True should start from a random point in the eps-ball"


def test_pgd_is_at_least_as_strong_as_fgsm(setup):
    model, x, y = setup
    torch.manual_seed(1)
    loss_fgsm = per_sample_loss(model, FGSM(model, EPS)(x, y), y).mean()
    loss_pgd = per_sample_loss(model, PGD(model, EPS, steps=20)(x, y), y).mean()
    assert loss_pgd >= loss_fgsm - 1e-4, f"PGD-20 loss {loss_pgd:.4f} < FGSM loss {loss_fgsm:.4f}"


def test_pgd_with_large_eps_breaks_the_model(setup):
    model, x, y = setup
    torch.manual_seed(1)
    eps = 0.3
    x_adv = PGD(model, eps, alpha=eps / 10, steps=50)(x, y)
    with torch.no_grad():
        acc = (model(x_adv).argmax(1) == y).float().mean().item()
    assert acc <= 0.1, f"with eps=0.3 PGD should fool almost every image, accuracy is still {acc * 100:.0f}%"
