"""
Differentiable linear probe g_phi for track A.

The benchmark used sklearn LogisticRegression (not differentiable, fitted on augmented
train features). Here the probe is a torch nn.Linear trained on CLEAN train features
(ToTensor only). Feature standardisation is folded into the weights, so the final head is a
single linear layer applied directly to f_theta(x).
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


@torch.no_grad()
def extract_features(clf, loader: DataLoader, device) -> Tuple[torch.Tensor, torch.Tensor]:
    feats, labels = [], []
    for x, y in loader:
        feats.append(clf.features(x.to(device, non_blocking=True)).float().cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def train_linear_head(train_f: torch.Tensor, train_y: torch.Tensor, num_classes: int = 10,
                      epochs: int = 100, lr: float = 1e-3, weight_decay: float = 1e-4,
                      batch_size: int = 1024, device="cpu", seed: int = 0) -> nn.Linear:
    torch.manual_seed(seed)
    f = train_f.to(device)
    y = train_y.to(device)
    mu = f.mean(0)
    sd = f.std(0) + 1e-6
    z = (f - mu) / sd

    lin = nn.Linear(f.shape[1], num_classes).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = z.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            loss = F.cross_entropy(lin(z[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

    # fold standardisation:  W((f - mu)/sd) + b  =  (W/sd) f + (b - sum_j W_j mu_j / sd_j)
    head = nn.Linear(f.shape[1], num_classes)
    with torch.no_grad():
        w = lin.weight.detach() / sd
        b = lin.bias.detach() - (lin.weight.detach() * (mu / sd)).sum(1)
        head.weight.copy_(w.cpu())
        head.bias.copy_(b.cpu())
    return head


@torch.no_grad()
def accuracy(clf, loader: DataLoader, device) -> float:
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        correct += (clf(x).argmax(1) == y).sum().item()
        total += y.numel()
    return correct / total
