"""
CIFAR-10-C (Hendrycks & Dietterich, ICLR 2019) - natural corruptions, chapter 8.3.

The dataset (zenodo.org/records/2535967) is the CIFAR-10 TEST SET (same images, same order) after
15 standard corruptions x 5 severities. Layout of ./datasets/CIFAR-10-C:
    <corruption>.npy   uint8 (50000, 32, 32, 3)  - rows [10000*(s-1) : 10000*s] = severity s
    labels.npy         uint8 (50000,)            - the CIFAR-10 test labels repeated 5 times
The 4 extra corruptions (speckle_noise, gaussian_blur, spatter, saturate) were meant by the authors
for validation and are not used here.

No gradients are needed - only forward passes through the same RobustClassifier (normalisation +
frozen encoder + linear head) as in 8.1 / 8.2, so clean accuracy and all results are comparable.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch

C_ROOT = Path("./datasets/CIFAR-10-C")

# 15 standard corruptions in the 4 categories of the paper
CORRUPTIONS: Dict[str, List[str]] = {
    "noise": ["gaussian_noise", "shot_noise", "impulse_noise"],
    "blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
    "weather": ["snow", "frost", "fog", "brightness"],
    "digital": ["contrast", "elastic_transform", "pixelate", "jpeg_compression"],
}
CATEGORY_OF = {c: cat for cat, cs in CORRUPTIONS.items() for c in cs}
ALL_CORRUPTIONS = [c for cs in CORRUPTIONS.values() for c in cs]

CATEGORY_PL = {"noise": "szum", "blur": "rozmycie", "weather": "pogoda", "digital": "cyfrowe"}
CORRUPTION_PL = {
    "gaussian_noise": "szum gaussowski", "shot_noise": "szum śrutowy", "impulse_noise": "szum impulsowy",
    "defocus_blur": "rozogniskowanie", "glass_blur": "rozmycie szklane", "motion_blur": "rozmycie ruchu",
    "zoom_blur": "rozmycie zoom", "snow": "śnieg", "frost": "szron", "fog": "mgła", "brightness": "jasność",
    "contrast": "kontrast", "elastic_transform": "deformacja elastyczna", "pixelate": "pikselizacja",
    "jpeg_compression": "kompresja JPEG",
}


def resolve_corruptions(arg: str) -> List[str]:
    """'all' | a category ('noise', 'blur', 'weather', 'digital') | comma separated names."""
    if arg == "all":
        return list(ALL_CORRUPTIONS)
    if arg in CORRUPTIONS:
        return list(CORRUPTIONS[arg])
    names = [c.strip() for c in arg.split(",") if c.strip()]
    unknown = [c for c in names if c not in CATEGORY_OF]
    if unknown:
        raise ValueError(f"Unknown corruptions {unknown}. Available: {ALL_CORRUPTIONS}")
    return names


def check_dataset(root: Path = C_ROOT, test_labels: Optional[np.ndarray] = None) -> np.ndarray:
    """Fails loudly if the archive is incomplete or the labels do not match the CIFAR-10 test set."""
    root = Path(root)
    missing = [c for c in ALL_CORRUPTIONS + ["labels"] if not (root / f"{c}.npy").exists()]
    if missing:
        raise FileNotFoundError(f"CIFAR-10-C incomplete in {root}: missing {missing}")
    labels = np.load(root / "labels.npy").astype(np.int64)
    if labels.shape != (50000,):
        raise ValueError(f"labels.npy has shape {labels.shape}, expected (50000,)")
    if test_labels is not None and not np.array_equal(labels[:10000], np.asarray(test_labels)):
        raise ValueError("CIFAR-10-C labels do not match the CIFAR-10 test set order")
    return labels[:10000]


@torch.no_grad()
def accuracy_on_array(clf, images_uint8: np.ndarray, labels: np.ndarray, device,
                      batch_size: int = 500, max_batches: Optional[int] = None) -> Dict[str, float]:
    """images (N, 32, 32, 3) uint8 -> the same tensor format as ToTensor(): float (N, 3, 32, 32) in [0, 1]."""
    correct = n = 0
    for i, s in enumerate(range(0, len(images_uint8), batch_size)):
        if max_batches is not None and i >= max_batches:
            break
        xb = torch.from_numpy(np.ascontiguousarray(images_uint8[s:s + batch_size]))
        xb = xb.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
        yb = torch.from_numpy(labels[s:s + batch_size]).to(device)
        correct += (clf(xb).argmax(1) == yb).sum().item()
        n += yb.numel()
    return {"n": n, "acc": correct / max(n, 1)}


def evaluate_corruptions(clf, device, corruptions: Iterable[str], severities: Iterable[int],
                         root: Path = C_ROOT, labels: Optional[np.ndarray] = None, batch_size: int = 500,
                         max_batches: Optional[int] = None) -> List[Dict[str, float]]:
    """One row per (corruption, severity): accuracy of the classifier on 10 000 corrupted test images."""
    root = Path(root)
    labels = check_dataset(root) if labels is None else labels
    rows = []
    for c in corruptions:
        arr = np.load(root / f"{c}.npy", mmap_mode="r")      # 150 MB, read lazily
        for s in severities:
            if not 1 <= int(s) <= 5:
                raise ValueError(f"severity must be 1..5, got {s}")
            t0 = time.time()
            part = arr[10000 * (int(s) - 1): 10000 * int(s)]
            res = accuracy_on_array(clf, part, labels, device, batch_size, max_batches)
            rows.append({"corruption": c, "category": CATEGORY_OF[c], "severity": int(s), **res,
                         "time_s": time.time() - t0})
    return rows
