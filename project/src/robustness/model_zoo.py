"""
Model zoo for the robustness experiments.

Every model is wrapped in a RobustClassifier:
    x in [0,1]  ->  normalise  ->  frozen encoder f_theta  ->  linear head g_phi  ->  logits
so that attacks operate in pixel space and the gradient flows through normalisation,
encoder and head (all parameters frozen, BatchNorm in eval mode).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from project.src.robustness.data import CIFAR10_MEAN, CIFAR10_STD, OUT_ROOT
from project.src.robustness.specs import (GALLERY_MODELS, MAIN_MODELS, MODEL_SPECS,  # noqa: F401
                                        resolve_models)


class RobustClassifier(nn.Module):
    """x in [0,1] -> normalise -> encoder -> (head). Gradients flow back to the input pixels."""

    def __init__(self, encoder: nn.Module, head: Optional[nn.Module] = None,
                 mean=CIFAR10_MEAN, std=CIFAR10_STD):
        super().__init__()
        self.encoder = encoder
        self.head = head
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Representation vector f_theta(x) (512-D for ResNet-18, 2048-D for ResNet-50) - track B."""
        out = self.encoder(self.normalize(x))
        if isinstance(out, dict):
            out = out["feats"]
        return torch.flatten(out, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits of the 10 CIFAR-10 classes - track A."""
        if self.head is None:
            raise RuntimeError("No linear head - run `--stage heads` first.")
        return self.head(self.features(x))


def load_encoder(name: str):
    """Builds the frozen encoder exactly like the benchmark / KD scripts do."""
    # heavy imports (solo-learn, umap, ...) only when a real model is needed
    from project.run_kd_ablation import build_teacher_base, load_flat_config
    from project.src.benchmark_runner import BenchmarkRunner

    spec = MODEL_SPECS[name]
    config = load_flat_config(spec["config"])
    runner = BenchmarkRunner(config)
    base = build_teacher_base(runner, config)
    # solo-learn models keep the ResNet in .backbone (fc = Identity); torch.hub models are the ResNet itself
    encoder = base.backbone if hasattr(base, "backbone") else base
    if hasattr(encoder, "fc") and not isinstance(encoder.fc, nn.Identity):
        encoder.fc = nn.Identity()
    encoder = encoder.to(runner.device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder, runner.device, config


def head_path(name: str, out_root: Path = OUT_ROOT) -> Path:
    return Path(out_root) / "heads" / f"{name}.pt"


def load_classifier(name: str, out_root: Path = OUT_ROOT):
    """Encoder + trained linear head, ready to be attacked."""
    path = head_path(name, out_root)
    if not path.exists():
        raise FileNotFoundError(f"No head for '{name}' ({path}). Run: python -m project.run_robustness --stage heads --models {name}")
    encoder, device, config = load_encoder(name)
    ckpt = torch.load(path, map_location=device)
    head = nn.Linear(ckpt["in_features"], ckpt["num_classes"])
    head.load_state_dict(ckpt["state_dict"])
    clf = RobustClassifier(encoder, head).to(device).eval()
    for p in clf.parameters():
        p.requires_grad_(False)
    return clf, device, config, ckpt
