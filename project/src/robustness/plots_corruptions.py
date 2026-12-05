"""
Figures and table for chapter 8.3 (CIFAR-10-C) built from results_corruptions.csv - no model is loaded.

    python -m project.src.robustness.plots_corruptions

Outputs (project/models_out/robustness/figures/ch8/ and .../tables/):
  corruption_curves.png          - 5 panels (one per SSL method): mean accuracy over the 15 corruptions
                                   vs severity (0 = clean), lines = model groups      <- main figure of 8.3
  corruption_categories.png      - relative accuracy (corrupted / clean) per category and model group,
                                   averaged over SimCLR, DINO and Barlow Twins (methods present in all groups)
  corruption_examples.png        - the gallery image (#2373 by default) after all 15 corruptions at one severity
  tab_corruptions.tex, corruptions_summary.csv
  corruptions_vs_adversarial.csv - Spearman: relative robustness (8.3) vs median C&W distance (8.2)
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from project.src.robustness.plots import (GROUPS, INK, INK_2, METHODS, MODEL_LABELS_TEX, OUT_ROOT,  # noqa: E402
                                          PLOT_GROUPS, CONTROL_A, _fmt, _rc, group_rows, is_main, ordered_models)

CATEGORIES = ["noise", "blur", "weather", "digital"]
CATEGORY_PL = {"noise": "szum", "blur": "rozmycie", "weather": "pogoda", "digital": "cyfrowe"}
# copy of corruptions.CORRUPTIONS / CORRUPTION_PL - that module imports torch, this one must not
CORRUPTIONS = {
    "noise": ["gaussian_noise", "shot_noise", "impulse_noise"],
    "blur": ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
    "weather": ["snow", "frost", "fog", "brightness"],
    "digital": ["contrast", "elastic_transform", "pixelate", "jpeg_compression"],
}
CORRUPTION_PL = {
    "gaussian_noise": "szum gaussowski", "shot_noise": "szum śrutowy", "impulse_noise": "szum impulsowy",
    "defocus_blur": "rozogniskowanie", "glass_blur": "rozmycie szklane", "motion_blur": "rozmycie ruchu",
    "zoom_blur": "rozmycie zoom", "snow": "śnieg", "frost": "szron", "fog": "mgła", "brightness": "jasność",
    "contrast": "kontrast", "elastic_transform": "deformacja elast.", "pixelate": "pikselizacja",
    "jpeg_compression": "kompresja JPEG",
}
C_ROOT = Path("./datasets/CIFAR-10-C")
CIFAR_ROOT = Path("./datasets/cifar-10-batches-py")
SHARED_METHODS = ["SimCLR", "DINO", "Barlow Twins"]


def load_corruptions(path: Path = OUT_ROOT / "results_corruptions.csv", subset: str = "full") -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["subset"].astype(str) == subset]
    df = df.drop_duplicates(subset=["model", "corruption", "severity", "subset"], keep="last")
    df = df[df["group"].isin(PLOT_GROUPS)].copy()
    df["acc"] *= 100
    df["clean_acc"] *= 100
    return df


def _order(df: pd.DataFrame):
    return ordered_models(df)


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in _order(df):
        d = df[df["model"] == m]
        r = {"model": m, "group": d["group"].iloc[0], "method": d["method"].iloc[0], "arch": d["arch"].iloc[0],
             "clean": d["clean_acc"].iloc[0], "mean_c": d["acc"].mean()}
        r["relative"] = 100 * r["mean_c"] / r["clean"]
        for cat in CATEGORIES:
            r[cat] = d[d["category"] == cat]["acc"].mean()
            r[f"{cat}_rel"] = 100 * r[cat] / r["clean"]
        for s in sorted(d["severity"].unique()):
            r[f"sev{s}"] = d[d["severity"] == s]["acc"].mean()
        rows.append(r)
    return pd.DataFrame(rows)


def plot_severity_curves(tab: pd.DataFrame, out_dir: Path) -> Path:
    _rc()
    sev_cols = [c for c in tab.columns if c.startswith("sev")]
    xs = np.arange(len(sev_cols) + 1)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.4), sharey=True)
    for ax, method in zip(axes.flat, METHODS):
        for g, (label, color, marker) in PLOT_GROUPS.items():
            d = group_rows(tab, g, method)
            if d.empty:
                continue
            r = d.iloc[0]
            ax.plot(xs, [r["clean"]] + [r[c] for c in sev_cols], color=color, marker=marker, lw=2, ms=5.5)
        ax.set_title(method, color=INK)
        ax.set_xticks(xs)
        ax.set_xticklabels(["czysty"] + [c[3:] for c in sev_cols])
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 20))
    for ax in axes[1, :]:
        ax.set_xlabel("poziom zaburzenia (średnia z 15 zaburzeń)")
    for ax in axes[:, 0]:
        ax.set_ylabel("dokładność [%]")
    leg = axes.flat[len(METHODS)]
    leg.axis("off")
    leg.legend(handles=[Line2D([], [], color=c, marker=mk, lw=2, ms=6, label=lab) for lab, c, mk in PLOT_GROUPS.values()],
               loc="center", fontsize=8, handlelength=3.0, labelspacing=0.8, title="grupa modeli", title_fontsize=9)
    fig.suptitle("Dokładność na zbiorze CIFAR-10-C w funkcji poziomu zaburzenia (10 000 obrazów na poziom)",
                 fontsize=11, color=INK)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "corruption_curves.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_categories(tab: pd.DataFrame, out_dir: Path) -> Path:
    """Relative accuracy per category; groups compared on the SAME three methods (SimCLR, DINO, BT)."""
    _rc()
    t = tab[tab["method"].isin(SHARED_METHODS) | (tab["group"] == CONTROL_A)]   # A has no SSL method
    groups = [g for g in PLOT_GROUPS if (t["group"] == g).any()]
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    width = 0.8 / len(groups)
    x = np.arange(len(CATEGORIES))
    for i, g in enumerate(groups):
        tg = t[t["group"] == g]
        means = [tg[f"{c}_rel"].mean() for c in CATEGORIES]
        lo = [tg[f"{c}_rel"].min() for c in CATEGORIES]
        hi = [tg[f"{c}_rel"].max() for c in CATEGORIES]
        pos = x - 0.4 + width * (i + 0.5)
        ax.bar(pos, means, width=width * 0.92, color=PLOT_GROUPS[g][1], label=PLOT_GROUPS[g][0], zorder=2)
        ax.errorbar(pos, means, yerr=[np.subtract(means, lo), np.subtract(hi, means)], fmt="none",
                    ecolor=INK_2, elinewidth=1, capsize=2.5, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([CATEGORY_PL[c] for c in CATEGORIES])
    ax.set_ylabel("dokładność względna [%]\n(zaburzone / czyste)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    ax.set_title("Odporność względna według kategorii zaburzeń (średnia dla SimCLR, DINO i Barlow Twins; "
                 "C – DINO i Barlow Twins, A – jeden model; słupki błędu: min–maks)", fontsize=9, color=INK)
    fig.tight_layout()
    path = out_dir / "corruption_categories.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _clean_test_image(index: int, root: Path = CIFAR_ROOT) -> Optional[np.ndarray]:
    """Reads one CIFAR-10 test image from the original pickle (no torchvision needed)."""
    import pickle
    f = Path(root) / "test_batch"
    if not f.exists():
        return None
    with open(f, "rb") as fh:
        d = pickle.load(fh, encoding="latin1")
    return d["data"][index].reshape(3, 32, 32).transpose(1, 2, 0)


def plot_corruption_examples(out_dir: Path, index: Optional[int] = None, severity: int = 3,
                             c_root: Path = C_ROOT, out_root: Path = OUT_ROOT) -> Optional[Path]:
    """Clean image + 15 corruptions at one severity (2 x 8 tiles). index defaults to the gallery image."""
    _rc()
    if index is None:
        g = Path(out_root) / "indices" / "gallery_one.npy"
        index = int(np.load(g)[0]) if g.exists() else 0
    if not (Path(c_root) / "labels.npy").exists():
        return None
    tiles = [("czysty", _clean_test_image(index), INK)]
    cat_colors = {"noise": "#2a78d6", "blur": "#eb6834", "weather": "#1baf7a", "digital": "#7a4fc4"}
    for cat, cs in CORRUPTIONS.items():
        for c in cs:
            arr = np.load(Path(c_root) / f"{c}.npy", mmap_mode="r")
            tiles.append((CORRUPTION_PL[c], np.asarray(arr[10000 * (severity - 1) + index]), cat_colors[cat]))
    fig, axes = plt.subplots(2, 8, figsize=(11.0, 3.9))
    for ax, (title, img, color) in zip(axes.flat, tiles):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(color)
            sp.set_linewidth(2.0)
        if img is not None:
            ax.imshow(img, interpolation="nearest")
        ax.set_title(title, fontsize=8, color=color)
    handles = [Line2D([], [], color=c, lw=4, label=CATEGORY_PL[k]) for k, c in cat_colors.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"Obraz testowy nr {index} po 15 zaburzeniach CIFAR-10-C (poziom {severity} z 5)",
                 fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.6)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "corruption_examples.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def latex_table(tab: pd.DataFrame, path: Path) -> Path:
    cols = [("clean", 1), ("mean_c", 1), ("relative", 1)] + [(c, 1) for c in CATEGORIES]
    best = {c: tab[c].max() for c, _ in cols}
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Dokładność [\%] na zbiorze CIFAR-10-C~\cite{hendrycks2019corruptions}: średnia z 15 zaburzeń "
        r"i 5 poziomów (po 10\,000 obrazów), odporność względna (średnia na CIFAR-10-C / dokładność czysta) "
        r"oraz średnia dokładność w czterech kategoriach zaburzeń. Pogrubiono najlepszy wynik w kolumnie.}",
        r"\label{tab:cifar10c}",
        r"\begin{tabular}{ll rrr rrrr}",
        r"\toprule",
        r" & & & & & \multicolumn{4}{c}{kategoria zaburzeń} \\",
        r"\cmidrule(lr){6-9}",
        r"Grupa & Metoda & Czysta & CIFAR-10-C & względna & " + " & ".join(CATEGORY_PL[c] for c in CATEGORIES) + r" \\",
        r"\midrule",
    ]
    prev = None
    for _, r in tab.iterrows():
        g = MODEL_LABELS_TEX.get(r["group"], r["group"])
        if prev is not None and g != prev:
            lines.append(r"\midrule")
        cells = []
        for c, nd in cols:
            s = _fmt(r[c], nd)
            if np.isclose(r[c], best[c]):
                s = r"\textbf{" + s + "}"
            cells.append(s)
        lines.append(f"{g if g != prev else ''} & {r['method']} & " + " & ".join(cells) + r" \\")
        prev = g
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _spearman(a, b) -> float:
    return float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])


def correlations(tab: pd.DataFrame, minnorm_csv: Optional[Path]) -> pd.DataFrame:
    """Does the ranking under natural corruptions agree with the adversarial ranking (C&W median, 8.2)?"""
    if minnorm_csv is None or not Path(minnorm_csv).exists():
        return pd.DataFrame()
    mn = pd.read_csv(minnorm_csv)[["model", "cw_l2_median"]]
    t = tab.merge(mn, on="model", how="inner")
    rows = []
    main = t["group"].map(is_main)
    r18 = t["arch"] == "ResNet-18"
    for subset_name, d in [("wszystkie", t[main]), ("ResNet-18", t[main & r18]),
                           ("wszystkie + kontrola A, C", t), ("ResNet-18 + kontrola A, C", t[r18])]:
        for col in ["relative"] + [f"{c}_rel" for c in CATEGORIES]:
            rows.append({"models": subset_name, "measure": col, "n": len(d),
                         "spearman_vs_cw": round(_spearman(d[col], d["cw_l2_median"]), 3)})
    return pd.DataFrame(rows)


def make_section_8_3(out_root: Path = OUT_ROOT):
    out_root = Path(out_root)
    fig_dir, tab_dir = out_root / "figures" / "ch8", out_root / "tables"
    df = load_corruptions(out_root / "results_corruptions.csv")
    tab = summary_table(df)
    tab_dir.mkdir(parents=True, exist_ok=True)
    tab.round(3).to_csv(tab_dir / "corruptions_summary.csv", index=False)
    paths = [plot_severity_curves(tab, fig_dir), plot_categories(tab, fig_dir),
             latex_table(tab, tab_dir / "tab_corruptions.tex")]
    ex = plot_corruption_examples(fig_dir, out_root=out_root)
    if ex is not None:
        paths.append(ex)
    corr = correlations(tab, tab_dir / "minnorm_summary.csv")
    if not corr.empty:
        corr.to_csv(tab_dir / "corruptions_vs_adversarial.csv", index=False)
        paths.append(tab_dir / "corruptions_vs_adversarial.csv")
        print(corr.to_string(index=False))
    for p in paths:
        print(f"[PLOTS] {p}")
    return df, tab, corr


if __name__ == "__main__":
    make_section_8_3()
