"""
Visual gallery: ONE fixed random test image, attacked with every hyper-parameter value of a sweep.

Per (model, attack) we save:
  gallery/<model>/<attack>.npz           - x, y and every x_adv / prediction / confidence of the sweep
                                           (lets you redraw the figures for the thesis without re-running)
  figures/gallery_<model>_<attack>.png   - one row: [oryginał | eps_1 | eps_2 | ...]
                                           (+ optional second row with the amplified perturbation delta)
and, when several models were attacked in one run:
  figures/gallery_<attack>_models.png    - rows = models, columns = oryginał + sweep

The SAME image (indices/gallery_one.npy) is used for every model and every attack, so all
figures are directly comparable. Above each image: column header; below it: the class predicted
by the model and its softmax confidence (green = correct, red = wrong).

Minimum-norm attacks (chapter 8.2, DeepFool / C&W) have no eps to sweep - there the columns are the
ATTACKS (one GallerySweep "minnorm" per model) and the perturbation is shown as a heatmap of
|delta| per pixel together with ||delta||_2:
  figures/gallery_<model>_minnorm.png      - [oryginał | DeepFool | C&W] + row of delta heatmaps
  figures/gallery_minnorm_models.png       - rows = models, columns = oryginał | atak | delta | atak | delta
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from project.src.robustness.data import CLASS_NAMES_PL, OUT_ROOT  # noqa: E402

GREEN, RED = "#1a7f37", "#b42318"


def eps_tag(eps: float) -> str:
    return f"eps{eps * 255:g}"


def column_label(attack) -> str:
    """Header of a gallery column: the swept hyper-parameter value (or the attack for min-norm attacks)."""
    eps = getattr(attack, "eps", None)
    if eps is not None:
        return f"ε = {eps * 255:g}/255"
    return getattr(attack, "display_name", "") or attack.name


class GallerySweep:
    """
    Collects one image attacked with several hyper-parameter values (one column per value).

    Usage (see run_robustness.stage_attack):
        sweep = GallerySweep("r50_dino", "fgsm", x_one, y_one, image_index, out_dir)
        for eps in eps_list:
            sweep.add(clf, FGSM(clf, eps), device)
        sweep.save()
    """

    def __init__(self, model_name: str, attack_name: str, x: torch.Tensor, y: torch.Tensor,
                 image_index: int, out_root: Path = OUT_ROOT):
        if x.shape[0] != 1:
            raise ValueError(f"GallerySweep expects a single image, got batch of {x.shape[0]}")
        self.model_name, self.attack_name = model_name, attack_name
        self.x, self.y = x.detach().cpu(), y.detach().cpu()
        self.image_index = int(image_index)
        self.out_root = Path(out_root)
        self.labels: List[str] = []
        self.params: List[str] = []
        self.x_adv: List[np.ndarray] = []
        self.pred: List[int] = []
        self.conf: List[float] = []
        self.pred_clean: int | None = None
        self.conf_clean: float | None = None
        self.minimal = False  # True once a minimum-norm attack was added (delta drawn as a heatmap)

    @property
    def true_label(self) -> int:
        return int(self.y[0])

    @staticmethod
    @torch.no_grad()
    def _predict(clf, x):
        p = torch.softmax(clf(x), dim=1)
        conf, pred = p.max(1)
        return int(pred[0]), float(conf[0])

    def add(self, clf, attack, device) -> None:
        x, y = self.x.to(device), self.y.to(device)
        if self.pred_clean is None:
            self.pred_clean, self.conf_clean = self._predict(clf, x)
        if getattr(attack, "minimal", False):
            # min-norm attacks move away from the CLEAN PREDICTION (as in the evaluator)
            self.minimal = True
            y = torch.tensor([self.pred_clean], device=device)
        x_adv = attack(x, y)
        pred, conf = self._predict(clf, x_adv)
        self.labels.append(column_label(attack))
        self.params.append(str(attack.params()))
        self.x_adv.append(x_adv[0].detach().cpu().numpy().astype(np.float32))
        self.pred.append(pred)
        self.conf.append(conf)

    def save(self, with_delta: bool = False):
        if not self.x_adv:
            raise RuntimeError("GallerySweep.save() called before any add()")
        npz_path = self.out_root / "gallery" / self.model_name / f"{self.attack_name}.npz"
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        x_np = self.x[0].numpy().astype(np.float32)
        x_adv = np.stack(self.x_adv)
        np.savez_compressed(npz_path, image_index=self.image_index, x=x_np, y=self.true_label,
                            labels=np.array(self.labels), params=np.array(self.params),
                            x_adv=x_adv, delta=x_adv - x_np[None],
                            pred_clean=self.pred_clean, conf_clean=self.conf_clean,
                            pred_adv=np.array(self.pred), conf_adv=np.array(self.conf),
                            model=self.model_name, attack=self.attack_name)
        fig_path = self.out_root / "figures" / f"gallery_{self.model_name}_{self.attack_name}.png"
        plot_sweep(self, fig_path, with_delta=with_delta)
        return npz_path, fig_path


# ------------------------------------------------------------------ plotting helpers

def _show(ax, img_chw: np.ndarray) -> None:
    ax.imshow(np.clip(img_chw.transpose(1, 2, 0), 0, 1), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])


def _pred_text(pred: int, conf: float) -> str:
    return f"{CLASS_NAMES_PL[pred]} {conf * 100:.0f}%"


def _delta_heat(delta_chw: np.ndarray):
    """Per-pixel L2 norm over the colour channels, normalised to [0, 1] (each panel its own scale)."""
    h = np.sqrt((delta_chw ** 2).sum(0))
    return h / h.max() if h.max() > 0 else h


def _delta_vis(delta_chw: np.ndarray):
    """Amplify a perturbation to the full grey range (0.5 = no change)."""
    scale = float(np.abs(delta_chw).max())
    if scale == 0:
        return np.full_like(delta_chw, 0.5), 0.0
    return 0.5 + 0.5 * delta_chw / scale, scale


def _columns(sweep: GallerySweep):
    """(header, image, pred, conf) for the original + every sweep value."""
    cols = [("oryginał", sweep.x[0].numpy(), sweep.pred_clean, sweep.conf_clean)]
    cols += list(zip(sweep.labels, sweep.x_adv, sweep.pred, sweep.conf))
    return cols


def plot_sweep(sweep: GallerySweep, path: Path, with_delta: bool = False) -> None:
    """One row: original + attacked versions; optional second row: amplified delta."""
    cols = _columns(sweep)
    n, rows = len(cols), 2 if with_delta else 1
    fig, axes = plt.subplots(rows, n, figsize=(1.75 * n, 2.25 * rows + 0.5), squeeze=False)
    y = sweep.true_label
    x0 = sweep.x[0].numpy()
    for j, (header, img, pred, conf) in enumerate(cols):
        ax = axes[0, j]
        _show(ax, img)
        ax.set_title(header, fontsize=9, fontweight="bold" if j == 0 else "normal")
        ax.set_xlabel(_pred_text(pred, conf), fontsize=8.5, color=GREEN if pred == y else RED)
        if with_delta:
            axd = axes[1, j]
            if j == 0:
                axd.axis("off")
                continue
            if sweep.minimal:
                d = img - x0
                axd.imshow(_delta_heat(d), cmap="magma", vmin=0, vmax=1, interpolation="nearest")
                axd.set_xticks([])
                axd.set_yticks([])
                axd.set_xlabel(f"‖δ‖₂ = {np.sqrt((d ** 2).sum()):.3f}".replace(".", ","), fontsize=7.5)
            else:
                d_vis, scale = _delta_vis(img - x0)
                _show(axd, d_vis)
                axd.set_xlabel(f"max|δ| = {scale * 255:.1f}/255", fontsize=7.5)
    if with_delta:
        axes[1, 1].set_ylabel("|δ| (mapa)" if sweep.minimal else "δ (wzmocnione)", fontsize=8.5)
    title_attack = "ataki o minimalnej normie (L2)" if sweep.minimal else sweep.attack_name.upper()
    fig.suptitle(f"{sweep.model_name} | {title_attack} | prawdziwa klasa: "
                 f"{CLASS_NAMES_PL[y]}  (obraz testowy #{sweep.image_index})", fontsize=10)
    _save(fig, path)


def plot_sweep_grid(sweeps: List[GallerySweep], path: Path) -> None:
    """Rows = models, columns = original + sweep (same image, same attack, same hyper-parameters)."""
    labels = sweeps[0].labels
    sweeps = [s for s in sweeps if s.labels == labels]
    n, rows = 1 + len(labels), len(sweeps)
    fig, axes = plt.subplots(rows, n, figsize=(1.75 * n, 2.05 * rows + 0.5), squeeze=False)
    y = sweeps[0].true_label
    for i, sweep in enumerate(sweeps):
        for j, (header, img, pred, conf) in enumerate(_columns(sweep)):
            ax = axes[i, j]
            _show(ax, img)
            if i == 0:
                ax.set_title(header, fontsize=9, fontweight="bold" if j == 0 else "normal")
            ax.set_xlabel(_pred_text(pred, conf), fontsize=8, color=GREEN if pred == y else RED)
        axes[i, 0].set_ylabel(sweep.model_name, fontsize=9)
    fig.suptitle(f"{sweeps[0].attack_name.upper()} | prawdziwa klasa: {CLASS_NAMES_PL[y]}  "
                 f"(obraz testowy #{sweeps[0].image_index})", fontsize=10)
    _save(fig, path)


def plot_minnorm_grid(sweeps: List[GallerySweep], path: Path) -> None:
    """
    Rows = models, columns = oryginał | attack_1 | |delta_1| | attack_2 | |delta_2| ...
    Under every heatmap: ||delta||_2 - how far the decision boundary is for that model.
    """
    labels = sweeps[0].labels
    sweeps = [s for s in sweeps if s.labels == labels]
    n_cols, rows = 1 + 2 * len(labels), len(sweeps)
    fig, axes = plt.subplots(rows, n_cols, figsize=(1.65 * n_cols, 2.05 * rows + 0.5), squeeze=False)
    y = sweeps[0].true_label
    for i, sweep in enumerate(sweeps):
        x0 = sweep.x[0].numpy()
        ax = axes[i, 0]
        _show(ax, x0)
        ax.set_xlabel(_pred_text(sweep.pred_clean, sweep.conf_clean), fontsize=8,
                      color=GREEN if sweep.pred_clean == y else RED)
        ax.set_ylabel(sweep.model_name, fontsize=9)
        if i == 0:
            ax.set_title("oryginał", fontsize=9, fontweight="bold")
        for j, (lab, img, pred, conf) in enumerate(zip(sweep.labels, sweep.x_adv, sweep.pred, sweep.conf)):
            a_img, a_d = axes[i, 1 + 2 * j], axes[i, 2 + 2 * j]
            _show(a_img, img)
            a_img.set_xlabel(_pred_text(pred, conf), fontsize=8, color=GREEN if pred == y else RED)
            d = img - x0
            a_d.imshow(_delta_heat(d), cmap="magma", vmin=0, vmax=1, interpolation="nearest")
            a_d.set_xticks([])
            a_d.set_yticks([])
            a_d.set_xlabel(f"‖δ‖₂ = {np.sqrt((d ** 2).sum()):.3f}".replace(".", ","), fontsize=8)
            if i == 0:
                a_img.set_title(lab, fontsize=9)
                a_d.set_title(f"|δ| – {lab}", fontsize=8)
    fig.suptitle(f"Ataki o minimalnej normie L2 | prawdziwa klasa: {CLASS_NAMES_PL[y]}  "
                 f"(obraz testowy #{sweeps[0].image_index})", fontsize=10)
    _save(fig, path)


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
