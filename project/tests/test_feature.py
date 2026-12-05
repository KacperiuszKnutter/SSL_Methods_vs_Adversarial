"""
Tests for chapter 8.4 (track B): the PGD refactor, the SVD basis and the three feature attacks.

    python -m pytest project/tests/test_feature.py -q
    python -m pytest project/tests/test_feature.py -k pgd -q        # only the PGD refactor

A tiny encoder (Flatten -> Linear -> ReLU, 64-D features) inside the real RobustClassifier
(normalisation + encoder + linear head) - CPU, a few seconds, no dataset needed.
"""
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from project.src.robustness.attacks import PGD, CosinePGD, SVDTailPGD, SVDTopPGD
from project.src.robustness.evaluator import evaluate_feature_attack
from project.src.robustness.model_zoo import RobustClassifier
from project.src.robustness.svd_basis import compute_basis, effective_rank, k_for_variance

EPS = 8 / 255
TOL = 1e-6
D = 64


def make_clf(seed=0):
    torch.manual_seed(seed)
    enc = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, D), nn.ReLU())
    clf = RobustClassifier(enc, nn.Linear(D, 10)).eval()
    for p in clf.parameters():
        p.requires_grad_(False)
    return clf


def images(n, seed):
    g = torch.Generator().manual_seed(seed)
    return 0.1 + 0.8 * torch.rand(n, 3, 32, 32, generator=g)


@pytest.fixture(scope="module")
def setup():
    clf = make_clf()
    train = [(images(128, s), torch.zeros(128, dtype=torch.long)) for s in range(8)]   # "train set", 1024 images
    basis = compute_basis(clf, train, "cpu")
    x = images(48, 100)
    with torch.no_grad():
        y = clf(x).argmax(1)
    return clf, basis, x, y


def assert_valid(x, x_adv, eps=EPS):
    assert x_adv.shape == x.shape
    assert not x_adv.requires_grad, "return x_adv.detach()"
    assert x_adv.min() >= 0 and x_adv.max() <= 1, "x_adv must stay in [0, 1]"
    assert (x_adv - x).abs().max().item() <= eps + TOL, "L_inf budget exceeded"


def energy(clf, x, basis, V):
    with torch.no_grad():
        return (((clf.features(x) - basis["mu"]) @ V) ** 2).sum(1)


def cos_drift(clf, x, x_adv):
    with torch.no_grad():
        return 1 - F.cosine_similarity(clf.features(x_adv), clf.features(x), dim=1)


def random_noise(x, eps=EPS, seed=5):
    g = torch.Generator().manual_seed(seed)
    return (x + eps * (2 * torch.rand(x.shape, generator=g) - 1)).clamp(0, 1)


# ----------------------------------------------------------------------------- PGD refactor (Kacper)
def test_pgd_has_prepare_and_loss_hooks():
    assert "prepare" in PGD.__dict__ and "loss" in PGD.__dict__, (
        "add PGD.prepare(self, x, y) (does nothing) and PGD.loss(self, x_adv, y) (cross-entropy) to attacks/pgd.py")


def test_pgd_calls_the_hooks(setup):
    clf, _, x, y = setup
    calls = {"prepare": 0, "loss": 0}

    class Probe(PGD):
        def prepare(self, x, y):
            calls["prepare"] += 1

        def loss(self, x_adv, y):
            calls["loss"] += 1
            return F.cross_entropy(self.model(x_adv), y)

    Probe(clf, EPS, steps=3)(x, y)
    assert calls["prepare"] == 1, "PGD.perturb must call self.prepare(x, y) ONCE before the loop"
    assert calls["loss"] == 3, "PGD.perturb must call self.loss(x_adv, y) in every step (instead of F.cross_entropy)"


def test_pgd_refactor_keeps_8_1_behaviour(setup):
    """After the refactor PGD must give EXACTLY the same x_adv as the original loop of chapter 8.1."""
    clf, _, x, y = setup
    alpha, steps = EPS / 4, 5
    torch.manual_seed(3)
    ref = torch.clamp(x + torch.empty_like(x).uniform_(-EPS, EPS), 0.0, 1.0)
    for _ in range(steps):
        ref.requires_grad_(True)
        grad = torch.autograd.grad(F.cross_entropy(clf(ref), y), [ref])[0]
        ref = ref.detach() + alpha * grad.sign()
        ref = torch.clamp(x + torch.clamp(ref - x, -EPS, EPS), 0.0, 1.0)
    torch.manual_seed(3)
    out = PGD(clf, EPS, alpha=alpha, steps=steps)(x, y)
    assert torch.allclose(out, ref.detach(), atol=1e-7), "PGD changed its behaviour - results of 8.1 would not be reproducible"


# ----------------------------------------------------------------------------- SVD basis
def test_basis_matches_numpy_svd_and_chapter6_r_eff(setup):
    clf, basis, _, _ = setup
    Z = torch.cat([clf.features(images(128, s)) for s in range(8)]).double().numpy()
    C = Z - Z.mean(0, keepdims=True)
    s = np.linalg.svd(C, compute_uv=False)
    var_np = s ** 2 / len(Z)
    assert np.allclose(basis["var"].numpy(), var_np, rtol=1e-3, atol=1e-6), "variances != squared singular values / N"
    p = var_np / var_np.sum()                                      # chapter 6 formula (feature_analyzer.py)
    r6 = float(np.exp(-np.sum(p * np.log(p + 1e-12))))
    assert abs(effective_rank(basis["var"]) - r6) < 1e-2 * r6
    V = basis["V"]
    assert torch.allclose(V.T @ V, torch.eye(D), atol=1e-4), "V must be orthonormal"
    assert (basis["var"][:-1] >= basis["var"][1:] - 1e-7).all(), "variances must be sorted descending"
    assert 1 <= k_for_variance(basis["var"], 0.9) <= D


# ----------------------------------------------------------------------------- feature attacks (Kacper: loss())
def test_cosine_pgd_rotates_the_representation(setup):
    clf, _, x, y = setup
    torch.manual_seed(0)
    x_adv = CosinePGD(clf, EPS)(x, y)
    assert_valid(x, x_adv)
    d_adv, d_rand = cos_drift(clf, x, x_adv), cos_drift(clf, x, random_noise(x))
    assert d_adv.mean() > 2 * d_rand.mean(), (
        f"mean 1-cos after Cosine-PGD = {d_adv.mean():.4f}, random noise of the same eps = {d_rand.mean():.4f} - "
        f"is the loss 1 - cos (MAXIMISED) and computed on self.features(x_adv)?")


def test_svd_top_suppresses_the_leading_directions(setup):
    clf, basis, x, y = setup
    torch.manual_seed(0)
    atk = SVDTopPGD(clf, EPS, basis, k=5)
    x_adv = atk(x, y)
    assert_valid(x, x_adv)
    e0, e1, er = (energy(clf, v, basis, atk.V) for v in (x, x_adv, random_noise(x)))
    assert (e1 < e0).float().mean() > 0.9, "energy in the top-k directions must DROP for (almost) every image - sign?"
    assert e1.mean() < er.mean(), "SVD top-k must suppress the energy more than random noise of the same eps"


def test_svd_tail_excites_the_weakest_directions(setup):
    clf, basis, x, y = setup
    torch.manual_seed(0)
    atk = SVDTailPGD(clf, EPS, basis, m=16)
    x_adv = atk(x, y)
    assert_valid(x, x_adv)
    e0, e1, er = (energy(clf, v, basis, atk.V) for v in (x, x_adv, random_noise(x)))
    assert (e1 > e0).float().mean() > 0.9, "energy in the tail directions must GROW for (almost) every image - sign?"
    assert e1.mean() > er.mean(), "SVD tail-m must excite the tail more than random noise of the same eps"


@pytest.mark.parametrize("cls", [CosinePGD, SVDTopPGD, SVDTailPGD])
def test_feature_attacks_do_not_use_labels(setup, cls):
    clf, basis, x, y = setup
    args = (clf, EPS) if cls is CosinePGD else (clf, EPS, basis)
    # random labels drawn BEFORE seeding - otherwise randint itself would consume the RNG and the two runs
    # would get different random starts (that, not the labels, would make the outputs differ)
    y_rand = (y + torch.randint(1, 10, y.shape, generator=torch.Generator().manual_seed(7))) % 10
    torch.manual_seed(1)
    a = cls(*args)(x, y)
    torch.manual_seed(1)
    b = cls(*args)(x, y_rand)
    assert torch.equal(a, b), f"{cls.__name__} depends on y - track B must not use labels"


def test_evaluate_feature_attack_runs(setup):
    clf, basis, x, y = setup
    loader = [(x[:24], y[:24]), (x[24:], y[24:])]
    torch.manual_seed(0)
    metrics, fsum, per = evaluate_feature_attack(clf, CosinePGD(clf, EPS), loader, "cpu", basis, k=5, m=16)
    assert metrics["n"] == 48 and len(per["cos_drift"]) == 48
    assert fsum["cos_drift_median"] > 0 and 0 <= fsum["top_share_clean"] <= 1
