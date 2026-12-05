"""
SVD basis of the feature space for the spectral attacks of chapter 8.4 (track B).

For every model, ONCE, on the CIFAR-10 TRAIN set (50 000 images, ToTensor only - the same clean
features the linear head was trained on; plan, rigour 3 "no data leakage"):

    Z  = f_theta(x_train)                    (N, d)    d = 512 (ResNet-18) / 2048 (ResNet-50)
    mu = mean(Z)                             (d,)
    C  = (Z - mu)^T (Z - mu) / N             (d, d)    covariance
    C  = V diag(var) V^T                     eigen-decomposition, var sorted descending

The columns of V are exactly the right singular vectors of the centred matrix Z - mu (SVD of
chapter 6: Z - mu = U S V^T, var_i = S_i^2 / N), only computed from the d x d covariance, which is
cheaper and does not need all 50 000 x d features in memory at once (sums are accumulated per batch
in float64).

r_eff is computed with the SAME formula as chapter 6 (feature_analyzer.perform_svd_decomposition):
    p_i = var_i / sum(var),   r_eff = exp(-sum p_i log p_i)
Chapter 6 used the TEST-set features, here the TRAIN set is used - values should be close, not identical.

Saved as  models_out/robustness/svd/<model>.pt   (+ one row in svd/basis_summary.csv, readable without torch).
"""
from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import torch

from project.src.robustness.data import OUT_ROOT, cifar10, make_loader


def basis_path(model_name: str, out_root: Path = OUT_ROOT) -> Path:
    return Path(out_root) / "svd" / f"{model_name}.pt"


def effective_rank(var: torch.Tensor) -> float:
    var = var.clamp_min(0).double()
    p = var / var.sum()
    return float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))


def energy_share(var: torch.Tensor, k: int) -> float:
    """Fraction of the total variance carried by the k leading directions."""
    var = var.clamp_min(0).double()
    return float(var[:k].sum() / var.sum())


def k_for_variance(var: torch.Tensor, frac: float) -> int:
    """Smallest k such that the k leading directions explain >= frac of the variance."""
    var = var.clamp_min(0).double()
    cum = torch.cumsum(var, 0) / var.sum()
    return int(torch.searchsorted(cum, torch.tensor(frac, dtype=cum.dtype)).item()) + 1


@torch.no_grad()
def compute_basis(clf, loader, device) -> Dict[str, torch.Tensor]:
    s1 = s2 = None
    n = 0
    for x, _ in loader:
        z = clf.features(x.to(device, non_blocking=True)).double()
        if s1 is None:
            s1 = torch.zeros(z.shape[1], dtype=torch.float64, device=z.device)
            s2 = torch.zeros(z.shape[1], z.shape[1], dtype=torch.float64, device=z.device)
        s1 += z.sum(0)
        s2 += z.T @ z
        n += z.shape[0]
    mu = s1 / n
    cov = s2 / n - torch.outer(mu, mu)
    cov = 0.5 * (cov + cov.T)                       # exact symmetry for eigh
    var, V = torch.linalg.eigh(cov)                 # ascending
    order = torch.argsort(var, descending=True)
    var, V = var[order].clamp_min(0), V[:, order]
    return {"mu": mu.float().cpu(), "V": V.float().cpu(), "var": var.float().cpu(), "n": n}


def load_or_compute_basis(model_name: str, clf, device, out_root: Path = OUT_ROOT, batch_size: int = 256,
                          num_workers: int = 4, force: bool = False) -> Dict[str, torch.Tensor]:
    """Returns {"mu": (d,), "V": (d, d), "var": (d,)} on `device`. Computed once, then only loaded."""
    path = basis_path(model_name, out_root)
    if path.exists() and not force:
        b = torch.load(path, map_location="cpu")
    else:
        t0 = time.time()
        loader = make_loader(cifar10(train=True), batch_size, num_workers)
        b = compute_basis(clf, loader, device)
        b["r_eff"] = effective_rank(b["var"])
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(b, path)
        _append_summary(Path(out_root) / "svd" / "basis_summary.csv", model_name, b, time.time() - t0)
        print(f"[SVD] {model_name}: basis from {b['n']} train images, d = {b['V'].shape[0]}, "
              f"r_eff = {b['r_eff']:.1f}, top-10 share = {energy_share(b['var'], 10) * 100:.1f}% "
              f"({time.time() - t0:.0f}s) -> {path}")
    return {"mu": b["mu"].to(device), "V": b["V"].to(device), "var": b["var"].to(device)}


def _append_summary(path: Path, model_name: str, b: Dict, seconds: float) -> None:
    var = b["var"]
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "model": model_name,
           "d": int(var.numel()), "n": int(b["n"]), "r_eff_train": round(effective_rank(var), 3),
           "share_top1": round(energy_share(var, 1), 5), "share_top10": round(energy_share(var, 10), 5),
           "share_top50": round(energy_share(var, 50), 5), "k_90": k_for_variance(var, 0.90),
           "k_99": k_for_variance(var, 0.99),
           "share_tail_half": round(1 - energy_share(var, var.numel() - var.numel() // 2), 8),
           "time_s": round(seconds, 1)}
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def resolve_tail(m: Optional[int], d: int) -> int:
    """--svd-m 0 / None -> d // 2 (lower half of the spectrum)."""
    return d // 2 if not m else int(m)
