"""
Shared evaluation loop for all attacks of track A + result logging.

For every batch: clean prediction -> attack -> sanity checks -> adversarial prediction.
Metrics (all computed on the same images):
  clean_acc   - accuracy on clean images
  robust_acc  - accuracy on adversarial images
  asr         - attack success rate: fraction of CLEAN-CORRECT images that become wrong
  linf_*/l2_* - size of the perturbation actually used (pixel units, [0,1] scale)
"""
from __future__ import annotations

import csv
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

RESULT_FIELDS = [
    "timestamp", "model", "group", "method", "arch", "attack", "norm", "eps", "eps_255",
    "params", "subset", "n", "clean_acc", "robust_acc", "asr",
    "linf_mean", "linf_max", "l2_mean", "l2_median", "time_s",
]


def check_adversarial(x: torch.Tensor, x_adv: torch.Tensor, attack, tol: float = 1e-5) -> None:
    """Sanity checks run on EVERY batch - a broken attack fails loudly instead of producing wrong tables."""
    name = type(attack).__name__
    assert x_adv.shape == x.shape, f"{name}: shape {tuple(x_adv.shape)} != {tuple(x.shape)}"
    assert torch.isfinite(x_adv).all(), f"{name}: x_adv contains NaN/Inf"
    assert x_adv.min() >= -tol and x_adv.max() <= 1 + tol, (
        f"{name}: x_adv outside [0,1] (min={x_adv.min().item():.4f}, max={x_adv.max().item():.4f})")
    if attack.norm == "linf":
        linf = (x_adv - x).abs().amax().item()
        assert linf <= attack.eps + tol, f"{name}: ||delta||_inf = {linf:.6f} > eps = {attack.eps:.6f}"


def evaluate_attack(clf, attack, loader, device, max_batches: Optional[int] = None) -> Dict[str, float]:
    n = clean_correct = adv_correct = flipped = 0
    linf_all, l2_all = [], []
    t0 = time.time()
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.no_grad():
            ok_clean = clf(x).argmax(1) == y
        x_adv = attack(x, y)
        check_adversarial(x, x_adv, attack)
        with torch.no_grad():
            ok_adv = clf(x_adv).argmax(1) == y
        delta = (x_adv - x).flatten(1)
        linf_all.append(delta.abs().amax(1).cpu())
        l2_all.append(delta.norm(dim=1).cpu())
        n += y.numel()
        clean_correct += ok_clean.sum().item()
        adv_correct += ok_adv.sum().item()
        flipped += (ok_clean & ~ok_adv).sum().item()
    if device is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
    linf_all = torch.cat(linf_all).numpy()
    l2_all = torch.cat(l2_all).numpy()
    return {
        "n": n,
        "clean_acc": clean_correct / n,
        "robust_acc": adv_correct / n,
        "asr": flipped / max(clean_correct, 1),
        "linf_mean": float(np.mean(linf_all)),
        "linf_max": float(np.max(linf_all)),
        "l2_mean": float(np.mean(l2_all)),
        "l2_median": float(np.median(l2_all)),
        "time_s": time.time() - t0,
    }


def append_result(path: Path, model_name: str, spec: Dict[str, str], attack, subset: str,
                  metrics: Dict[str, float]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": model_name, "group": spec.get("group", ""), "method": spec.get("method", ""),
        "arch": spec.get("arch", ""), "attack": attack.name, "norm": attack.norm,
        "eps": attack.eps, "eps_255": round(attack.eps * 255, 4),
        "params": json.dumps(attack.params()), "subset": subset,
        **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in metrics.items()},
    }
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


# ============================================================================ chapter 8.2
# Minimum-norm attacks (DeepFool, C&W): no budget - the result is the distance to the decision boundary.

#: L2 budgets (pixel units, [0,1] scale) at which "robust accuracy" is read off the per-image distances
L2_BUDGETS = (0.05, 0.1, 0.25, 0.5, 1.0)

MINNORM_FIELDS = [
    "timestamp", "model", "group", "method", "arch", "attack", "params", "subset", "n",
    "clean_acc", "success_rate", "success_rate_q8", "l2_median", "l2_mean", "l2_p10", "l2_p90",
    "rho_adv", "linf_median", "n_iter_mean", "time_s",
] + [f"acc_l2_{b:g}" for b in L2_BUDGETS]


def evaluate_min_norm(clf, attack, loader, device, indices: Optional[np.ndarray] = None,
                      max_batches: Optional[int] = None):
    """
    Per image: clean prediction k(x) -> attack(x, k(x)) -> distance ||x_adv - x||.

    Following DeepFool (eq. 1) the attack moves the image away from the model's CLEAN PREDICTION,
    so the distance is "how far is the nearest decision boundary". Statistics in the summary are
    computed on images that are classified CORRECTLY before the attack and successfully attacked
    (C&W paper: "mean is for successful attacks only"); per-image arrays keep everything.

    Extra check (C&W, Sec. V-D): real images are 8-bit. success_q8 = the adversarial example still
    works after rounding to the 1/255 grid. Minimal perturbations can be smaller than one grey
    level - then they only exist in the continuous input space.

    acc_l2_<b> = fraction of images that are correct AND need a perturbation larger than b to be
    fooled. Because the attack only gives an upper bound of the true minimal distance, this is an
    UPPER bound of the true robust accuracy at L2 budget b.
    """
    rec = {k: [] for k in ["y", "pred_clean", "pred_adv", "pred_adv_q8", "l2", "linf", "rel_l2", "n_iter"]}
    t0 = time.time()
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.no_grad():
            pred = clf(x).argmax(1)
        attack.last_info = {}
        x_adv = attack(x, pred)
        check_adversarial(x, x_adv, attack)
        x_q8 = torch.round(x_adv * 255) / 255
        with torch.no_grad():
            pred_adv = clf(x_adv).argmax(1)
            pred_q8 = clf(x_q8).argmax(1)
        delta = (x_adv - x).flatten(1)
        rec["y"].append(y.cpu())
        rec["pred_clean"].append(pred.cpu())
        rec["pred_adv"].append(pred_adv.cpu())
        rec["pred_adv_q8"].append(pred_q8.cpu())
        rec["l2"].append(delta.norm(dim=1).cpu())
        rec["linf"].append(delta.abs().amax(1).cpu())
        rec["rel_l2"].append((delta.norm(dim=1) / x.flatten(1).norm(dim=1)).cpu())
        n_it = attack.last_info.get("n_iter") if isinstance(attack.last_info, dict) else None
        rec["n_iter"].append(torch.as_tensor(n_it, dtype=torch.float32).cpu() if n_it is not None
                             else torch.full((y.numel(),), float("nan")))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    per = {k: torch.cat(v).numpy() for k, v in rec.items()}
    n = len(per["y"])
    per["index"] = (np.asarray(indices)[:n] if indices is not None else np.arange(n)).astype(np.int64)
    per["correct"] = per["pred_clean"] == per["y"]
    per["success"] = per["pred_adv"] != per["pred_clean"]
    per["success_q8"] = per["pred_adv_q8"] != per["pred_clean"]

    ok = per["correct"] & per["success"]
    l2_ok = per["l2"][ok]

    def stat(f, a):
        return float(f(a)) if a.size else float("nan")

    summary = {
        "n": n,
        "clean_acc": float(per["correct"].mean()),
        "success_rate": float(per["success"][per["correct"]].mean()) if per["correct"].any() else float("nan"),
        "success_rate_q8": float(per["success_q8"][per["correct"]].mean()) if per["correct"].any() else float("nan"),
        "l2_median": stat(np.median, l2_ok),
        "l2_mean": stat(np.mean, l2_ok),
        "l2_p10": stat(lambda a: np.percentile(a, 10), l2_ok),
        "l2_p90": stat(lambda a: np.percentile(a, 90), l2_ok),
        "rho_adv": stat(np.mean, per["rel_l2"][ok]),
        "linf_median": stat(np.median, per["linf"][ok]),
        "n_iter_mean": stat(np.nanmean, per["n_iter"][ok]) if np.isfinite(per["n_iter"][ok]).any() else float("nan"),
        "time_s": time.time() - t0,
    }
    for b in L2_BUDGETS:
        survives = per["correct"] & (~per["success"] | (per["l2"] > b))
        summary[f"acc_l2_{b:g}"] = float(survives.mean())
    return summary, per


def save_min_norm(out_dir: Path, model_name: str, spec: Dict[str, str], attack, subset: str,
                  summary: Dict[str, float], per_image: Dict[str, np.ndarray]) -> Path:
    """Per-image arrays -> minnorm/<model>_<attack>.npz ; summary row -> results_minnorm.csv."""
    out_dir = Path(out_dir)
    debug = "_debug" if "batches" in subset else ""  # a --max-batches run never overwrites the real one
    npz = out_dir / "minnorm" / f"{model_name}_{attack.name}{debug}.npz"
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, **per_image, model=model_name, attack=attack.name,
                        params=json.dumps(attack.params()), subset=subset)
    path = out_dir / "results_minnorm.csv"
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": model_name, "group": spec.get("group", ""), "method": spec.get("method", ""),
        "arch": spec.get("arch", ""), "attack": attack.name, "params": json.dumps(attack.params()),
        "subset": subset,
        **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in summary.items()},
    }
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MINNORM_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return npz


# ============================================================================ chapter 8.4
# Track B: what happens to the REPRESENTATION z = f_theta(x) under a fixed-budget attack.
# Computed for the feature attacks (cos_pgd, svd_top, svd_tail) AND, for comparison, for FGSM / PGD
# of track A on the same images - one loop gives both the results.csv row and the feature metrics.

FEATURE_FIELDS = [
    "timestamp", "model", "group", "method", "arch", "attack", "eps", "eps_255", "params", "subset", "n",
    "k", "m", "clean_acc", "robust_acc", "asr",
    "cos_drift_mean", "cos_drift_median", "rel_feat_median",
    "top_ratio_median", "tail_ratio_median", "top_share_clean", "top_share_adv",
    "tail_share_clean", "tail_share_adv", "time_s",
]


@torch.no_grad()
def feature_metrics(clf, x: torch.Tensor, x_adv: torch.Tensor, basis: Dict[str, torch.Tensor],
                    k: int, m: int) -> Dict[str, torch.Tensor]:
    """
    Per-image quantities (all CENTRED with the train mean mu, like the SVD basis):
      cos_drift   = 1 - cos(z_adv, z)                          angular drift (plan: Cosine Representation Drift)
      rel_feat    = ||z_adv - z|| / ||z||                       relative change of the feature vector
      e_top_*     = ||V_k^T (z - mu)||^2                        energy in the k leading directions
      e_tail_*    = ||V_m^T (z - mu)||^2                        energy in the m weakest directions
      e_tot_*     = ||z - mu||^2                                total energy
    Ratios / shares (plan: Spectral Energy Loss) are formed from these in the summary.
    """
    z, z_adv = clf.features(x).float(), clf.features(x_adv).float()
    mu, V = basis["mu"], basis["V"]
    c, c_adv = z - mu, z_adv - mu
    Vk, Vm = V[:, :k], V[:, -m:]
    return {
        "cos_drift": 1 - torch.nn.functional.cosine_similarity(z_adv, z, dim=1),
        "rel_feat": (z_adv - z).norm(dim=1) / z.norm(dim=1).clamp_min(1e-12),
        "e_top_clean": ((c @ Vk) ** 2).sum(1), "e_top_adv": ((c_adv @ Vk) ** 2).sum(1),
        "e_tail_clean": ((c @ Vm) ** 2).sum(1), "e_tail_adv": ((c_adv @ Vm) ** 2).sum(1),
        "e_tot_clean": (c ** 2).sum(1), "e_tot_adv": (c_adv ** 2).sum(1),
    }


def evaluate_feature_attack(clf, attack, loader, device, basis: Dict[str, torch.Tensor], k: int, m: int,
                            indices: Optional[np.ndarray] = None, max_batches: Optional[int] = None):
    """
    Same loop as evaluate_attack (true labels y, same sanity checks) + feature metrics per image.
    Returns (metrics for results.csv, feature summary for results_feature.csv, per-image arrays).
    """
    rec = {k_: [] for k_ in ["y", "pred_clean", "pred_adv", "linf", "l2", "cos_drift", "rel_feat",
                             "e_top_clean", "e_top_adv", "e_tail_clean", "e_tail_adv",
                             "e_tot_clean", "e_tot_adv"]}
    t0 = time.time()
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.no_grad():
            pred = clf(x).argmax(1)
        x_adv = attack(x, y)
        check_adversarial(x, x_adv, attack)
        with torch.no_grad():
            pred_adv = clf(x_adv).argmax(1)
            fm = feature_metrics(clf, x, x_adv, basis, k, m)
        delta = (x_adv - x).flatten(1)
        rec["y"].append(y.cpu())
        rec["pred_clean"].append(pred.cpu())
        rec["pred_adv"].append(pred_adv.cpu())
        rec["linf"].append(delta.abs().amax(1).cpu())
        rec["l2"].append(delta.norm(dim=1).cpu())
        for key, v in fm.items():
            rec[key].append(v.cpu())
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    seconds = time.time() - t0
    per = {key: torch.cat(v).numpy() for key, v in rec.items()}
    n = len(per["y"])
    per["index"] = (np.asarray(indices)[:n] if indices is not None else np.arange(n)).astype(np.int64)
    ok_clean = per["pred_clean"] == per["y"]
    ok_adv = per["pred_adv"] == per["y"]
    metrics = {
        "n": n, "clean_acc": float(ok_clean.mean()), "robust_acc": float(ok_adv.mean()),
        "asr": float((ok_clean & ~ok_adv).sum() / max(ok_clean.sum(), 1)),
        "linf_mean": float(per["linf"].mean()), "linf_max": float(per["linf"].max()),
        "l2_mean": float(per["l2"].mean()), "l2_median": float(np.median(per["l2"])), "time_s": seconds,
    }
    tiny = 1e-12
    fsum = {
        "n": n, "k": int(k), "m": int(m), "clean_acc": metrics["clean_acc"],
        "robust_acc": metrics["robust_acc"], "asr": metrics["asr"],
        "cos_drift_mean": float(per["cos_drift"].mean()), "cos_drift_median": float(np.median(per["cos_drift"])),
        "rel_feat_median": float(np.median(per["rel_feat"])),
        "top_ratio_median": float(np.median(per["e_top_adv"] / np.maximum(per["e_top_clean"], tiny))),
        "tail_ratio_median": float(np.median(per["e_tail_adv"] / np.maximum(per["e_tail_clean"], tiny))),
        "top_share_clean": float(np.mean(per["e_top_clean"] / np.maximum(per["e_tot_clean"], tiny))),
        "top_share_adv": float(np.mean(per["e_top_adv"] / np.maximum(per["e_tot_adv"], tiny))),
        "tail_share_clean": float(np.mean(per["e_tail_clean"] / np.maximum(per["e_tot_clean"], tiny))),
        "tail_share_adv": float(np.mean(per["e_tail_adv"] / np.maximum(per["e_tot_adv"], tiny))),
        "time_s": seconds,
    }
    return metrics, fsum, per


def save_feature(out_dir: Path, model_name: str, spec: Dict[str, str], attack, subset: str,
                 fsum: Dict[str, float], per_image: Dict[str, np.ndarray]) -> Path:
    """Per-image arrays -> feature/<model>_<attack>_eps<e>.npz ; summary row -> results_feature.csv."""
    out_dir = Path(out_dir)
    debug = "_debug" if "batches" in subset else ""
    npz = out_dir / "feature" / f"{model_name}_{attack.name}_eps{attack.eps * 255:g}{debug}.npz"
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, **per_image, model=model_name, attack=attack.name, eps=attack.eps,
                        params=json.dumps(attack.params()), subset=subset)
    path = out_dir / "results_feature.csv"
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": model_name, "group": spec.get("group", ""), "method": spec.get("method", ""),
        "arch": spec.get("arch", ""), "attack": attack.name, "eps": attack.eps,
        "eps_255": round(attack.eps * 255, 4), "params": json.dumps(attack.params()), "subset": subset,
        **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in fsum.items()},
    }
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FEATURE_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return npz
