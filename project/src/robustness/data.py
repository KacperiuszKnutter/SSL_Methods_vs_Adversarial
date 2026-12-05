"""
Data utilities for the robustness experiments (Point 5 / chapter 8).

All images are returned as float tensors in [0, 1] (ToTensor only, no normalisation and
no augmentation). Normalisation happens INSIDE the model (RobustClassifier), so that the
attack budget epsilon is expressed directly in pixel units (e.g. 8/255).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# Same normalisation as the solo-learn CIFAR-10 pipeline used by the benchmark (chapter 6/7),
# so that the features seen by the encoders are identical to the ones analysed before.
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.247, 0.243, 0.261)

CLASS_NAMES_PL = ["samolot", "samochód", "ptak", "kot", "jeleń",
                  "pies", "żaba", "koń", "statek", "ciężarówka"]

DATA_ROOT = "./datasets"
OUT_ROOT = Path("./project/models_out/robustness")


def cifar10(train: bool, root: str = DATA_ROOT) -> datasets.CIFAR10:
    return datasets.CIFAR10(root=root, train=train, download=False, transform=transforms.ToTensor())


def make_loader(dataset, batch_size: int = 256, num_workers: int = 4,
                indices: Optional[Sequence[int]] = None, shuffle: bool = False) -> DataLoader:
    if indices is not None:
        dataset = Subset(dataset, [int(i) for i in indices])
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available())


def ensure_indices(out_root: Path = OUT_ROOT, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fixed test-set indices shared by ALL models and attacks (fair comparisons):
      - eval_subset_1000.npy : 100 images per class, for expensive attacks (DeepFool, C&W, track B)
      - gallery_10.npy       : 1 image per class (class order 0..9), for the visual gallery
    Created once and then only read, so every later run uses exactly the same images.
    """
    idx_dir = Path(out_root) / "indices"
    idx_dir.mkdir(parents=True, exist_ok=True)
    subset_path = idx_dir / "eval_subset_1000.npy"
    gallery_path = idx_dir / "gallery_10.npy"
    if subset_path.exists() and gallery_path.exists():
        return np.load(subset_path), np.load(gallery_path)

    labels = np.array(cifar10(train=False).targets)
    rng = np.random.default_rng(seed)
    subset = np.sort(np.concatenate([
        rng.choice(np.where(labels == c)[0], 100, replace=False) for c in range(10)
    ]))
    gallery = np.array([rng.choice(np.where(labels == c)[0]) for c in range(10)])
    np.save(subset_path, subset)
    np.save(gallery_path, gallery)
    return subset, gallery


def load_images(indices: Sequence[int], train: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    ds = cifar10(train)
    xs, ys = zip(*(ds[int(i)] for i in indices))
    return torch.stack(xs), torch.tensor(ys)


def gallery_image_index(out_root: Path = OUT_ROOT, seed: int = 0, override: Optional[int] = None) -> int:
    """
    Index of the single test image used by the visual gallery (same for every model and attack).
    Drawn at random once and stored in indices/gallery_one.npy; --gallery-index overrides it
    (e.g. to pick an image that all models classify correctly before the attack).
    """
    if override is not None:
        return int(override)
    path = Path(out_root) / "indices" / "gallery_one.npy"
    if path.exists():
        return int(np.load(path)[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    n_test = len(cifar10(train=False))
    idx = int(np.random.default_rng(seed + 1).integers(n_test))
    np.save(path, np.array([idx]))
    return idx
