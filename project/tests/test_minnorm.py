"""
Tests for the minimum-norm attacks of chapter 8.2 (DeepFool, C&W L2).

Run from the Dyplom root:
    python -m pytest project/tests/test_minnorm.py -q                # all
    python -m pytest project/tests/test_minnorm.py -k deepfool -q    # only DeepFool
    python -m pytest project/tests/test_minnorm.py -k cw -q          # only C&W

Why a LINEAR model: for an affine classifier f(x) = Wx + b the minimal L2 distance from x to the
decision boundary is known in closed form (DeepFool, Sec. 3.1):

    d*(x) = min_{k != y}  |f_k(x) - f_y(x)| / ||w_k - w_y||_2

so the tests can check not only "the attack fools the model" but "it finds (almost) the SMALLEST
perturbation". Every successful perturbation must satisfy ||delta|| >= d* - a result below d* means
a bug in the measurement. Images are drawn from [0.3, 0.7] - the minimal perturbations change single
pixels by ~0.01, so the [0, 1] box never interferes with the closed form.

Expected values were checked with an independent NumPy implementation of both algorithms on the same
model: DeepFool ||delta|| / d* = 1.02 - 1.03 after ONE iteration (overshoot 0.02 + the 1e-4 term);
C&W (lr = 1e-3, 300 Adam steps, 9 binary steps) median 1.000 - 1.004, single images up to ~1.5
(for comparison lr = 1e-2 from the authors' code: median 1.08 - 1.17).
"""
import pytest
import torch
import torch.nn as nn

from project.src.robustness.attacks import CarliniWagnerL2, DeepFool

OVERSHOOT = 0.02


@pytest.fixture
def setup():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 10))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    x = 0.3 + 0.4 * torch.rand(16, 3, 32, 32)
    with torch.no_grad():
        y = model(x).argmax(1)  # the label to move away from = the model's own prediction
    return model, x, y


def closed_form_distance(model, x, y):
    """d*(x) for the affine model - the TRUE minimal L2 distance to the decision boundary."""
    lin = model[1]
    W, b = lin.weight.double(), lin.bias.double()
    f = x.flatten(1).double() @ W.T + b                       # (B, C)
    w_diff = W[None, :, :] - W[y][:, None, :]                # (B, C, D)  w_k - w_y
    f_diff = (f - f.gather(1, y[:, None])).abs()             # (B, C)     |f_k - f_y|
    d = f_diff / w_diff.norm(dim=2)
    d[torch.arange(len(y)), y] = float("inf")                # k = y is not a target
    return d.min(1).values.float()


def l2(x, x_adv):
    return (x_adv - x).flatten(1).norm(dim=1)


def assert_valid(x, x_adv):
    assert x_adv.shape == x.shape, "x_adv must have the same shape as x"
    assert x_adv.dtype == x.dtype, "x_adv must have the same dtype as x"
    assert not x_adv.requires_grad, "return a tensor without graph history (.detach())"
    assert torch.isfinite(x_adv).all(), "x_adv contains NaN / Inf"
    assert x_adv.min() >= 0 and x_adv.max() <= 1, "x_adv must stay in [0, 1]"


def assert_fools(model, x_adv, y, name):
    with torch.no_grad():
        still = (model(x_adv).argmax(1) == y).sum().item()
    assert still == 0, f"{name}: {still} images are still classified as y - the attack must change the decision"


def assert_not_below_optimum(model, x, x_adv, y):
    ratio = l2(x, x_adv) / closed_form_distance(model, x, y)
    assert (ratio >= 1 - 1e-3).all(), (
        f"||delta|| / d* = {ratio.min().item():.4f} < 1 - a successful perturbation cannot be shorter than "
        f"the distance to the boundary; check how you measure / return x_adv")


# ----------------------------------------------------------------------------- DeepFool
def test_deepfool_output_is_valid(setup):
    model, x, y = setup
    assert_valid(x, DeepFool(model, overshoot=OVERSHOOT)(x, y))


def test_deepfool_fools_every_image(setup):
    model, x, y = setup
    assert_fools(model, DeepFool(model, overshoot=OVERSHOOT)(x, y), y, "DeepFool")


def test_deepfool_is_exact_on_an_affine_classifier(setup):
    """Paper, Sec. 3.1: for an affine f the linearisation is exact -> ||r|| = (1 + overshoot) * d*."""
    model, x, y = setup
    x_adv = DeepFool(model, overshoot=OVERSHOOT)(x, y)
    d_star = closed_form_distance(model, x, y)
    dist = l2(x, x_adv)
    assert_not_below_optimum(model, x, x_adv, y)
    upper = (1 + OVERSHOOT) * d_star * 1.001 + 3e-4   # + the small "+1e-4" term of the update
    bad = (dist > upper).sum().item()
    assert bad == 0, (f"{bad} images: ||delta|| up to {(dist / d_star).max().item():.3f} x d* "
                      f"(expected about {1 + OVERSHOOT:.2f} x d*) - is l = argmin |f'_k| / ||w'_k||, "
                      f"is r = |f'_l| / ||w'_l||^2 * w'_l, and is the overshoot applied to the TOTAL r?")


def test_deepfool_needs_one_iteration_on_an_affine_classifier(setup):
    model, x, y = setup
    attack = DeepFool(model, overshoot=OVERSHOOT)
    attack(x, y)
    n_iter = attack.last_info.get("n_iter") if isinstance(attack.last_info, dict) else None
    if n_iter is None:
        pytest.skip("perturb() does not store self.last_info['n_iter'] (optional)")
    assert torch.as_tensor(n_iter).max().item() <= 2, "an affine classifier should be fooled in 1 iteration"


def test_deepfool_does_not_modify_model_or_input(setup):
    model, x, y = setup
    x0, w0 = x.clone(), model[1].weight.clone()
    DeepFool(model)(x, y)
    assert torch.equal(x, x0), "the input batch was modified in place"
    assert torch.equal(model[1].weight, w0), "model weights were modified"


# ----------------------------------------------------------------------------- C&W L2
CW_FAST = dict(max_iter=300, binary_steps=9, lr=1e-3)


def test_cw_output_is_valid(setup):
    model, x, y = setup
    assert_valid(x, CarliniWagnerL2(model, **CW_FAST)(x, y))


def test_cw_fools_every_image(setup):
    model, x, y = setup
    x_adv = CarliniWagnerL2(model, **CW_FAST)(x, y)
    assert_fools(model, x_adv, y, "C&W")
    assert_not_below_optimum(model, x, x_adv, y)


def test_cw_finds_an_almost_minimal_perturbation(setup):
    """With a small Adam step C&W converges to the closed-form optimum on an affine model."""
    model, x, y = setup
    x_adv = CarliniWagnerL2(model, **CW_FAST)(x, y)
    ratio = l2(x, x_adv) / closed_form_distance(model, x, y)
    assert ratio.median().item() <= 1.05, (
        f"median ||delta|| / d* = {ratio.median().item():.3f} (reference: 1.001) - is the BEST successful "
        f"x' kept over all iterations and all c, and does the binary search shrink c after a success?")
    assert ratio.max().item() <= 1.75, f"worst image ||delta|| / d* = {ratio.max().item():.3f} (reference < 1.5)"


def test_cw_larger_kappa_needs_larger_perturbation(setup):
    """kappa = required logit margin: a more confident misclassification must cost more distortion."""
    model, x, y = setup
    d0 = l2(x, CarliniWagnerL2(model, kappa=0.0, **CW_FAST)(x, y))
    d1 = l2(x, CarliniWagnerL2(model, kappa=1.0, **CW_FAST)(x, y))
    assert (d1 > d0).all(), "with kappa = 1 every perturbation should be larger than with kappa = 0"


def test_cw_does_not_modify_model_or_input(setup):
    model, x, y = setup
    x0, w0 = x.clone(), model[1].weight.clone()
    CarliniWagnerL2(model, **CW_FAST)(x, y)
    assert torch.equal(x, x0), "the input batch was modified in place"
    assert torch.equal(model[1].weight, w0), "model weights were modified (only w should be optimised)"
