"""
Figures and tables for chapter 8 built from results.csv (no model is loaded here).

    python -m project.src.robustness.plots            # all figures + LaTeX tables for section 8.1

Outputs (project/models_out/robustness/figures/ch8/ and .../tables/):
  eps_curves_pgd.png          - 5 panels (one per SSL method): accuracy under PGD-20 vs eps,
                                lines = model groups (R50 SSL / R18 SSL / D / F)      <- main figure of 8.1
  eps_curves_fgsm.png         - the same for FGSM
  eps_curves_fgsm_pgd.png     - both attacks in one figure (solid = PGD, dashed = FGSM)
  tab_gradient_attacks.tex    - booktabs table: clean | FGSM eps sweep | PGD eps sweep | eps_1/2 (PGD)
  gradient_attacks_summary.csv
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

try:
    from project.src.robustness.data import OUT_ROOT
except Exception:  # allows running the plotting code without torch installed
    OUT_ROOT = Path("./project/models_out/robustness")

# ---------------------------------------------------------------- presentation constants

METHODS = ["SimCLR", "DINO", "VICReg", "Barlow Twins", "SimSiam"]

# group key in results.csv -> (legend label, colour, marker). Colours: validated categorical
# slots (blue / orange / aqua) + neutral dark grey for the teacher (reference) group.
GROUPS: Dict[str, tuple] = {
    "R50 SSL":               ("R50 SSL (ImageNet) – nauczyciel", "#52514e", "o"),
    "R18 SSL (STL-10)":      ("R18 SSL (STL-10) – od zera",      "#2a78d6", "s"),
    "D: uczeń z etykietami": ("D: uczeń (CE + KL + MSE)",        "#eb6834", "^"),
    "F: bez etykiet":        ("F: uczeń bez etykiet (MSE cech)", "#1baf7a", "D"),
}
# Control models (chapter 7.3), shown next to the 16 main models but NOT used in the correlations reported for
# the main set. A has no SSL method (method "---"): in per-method panels it is drawn in EVERY panel as a reference.
# Colours as in chapter 7 (A gold, C teal).
CONTROL_GROUPS: Dict[str, tuple] = {
    "A: samo CE":       ("A: samo CE, bez nauczyciela (kontrola)", "#e8a317", "X"),
    "C: CE + MSE cech": ("C: uczeń CE + MSE cech (kontrola)",      "#17a2b8", "v"),
}
INCLUDE_CONTROL = True                                   # set to False to reproduce the figures of version 1.6
PLOT_GROUPS: Dict[str, tuple] = {**GROUPS, **(CONTROL_GROUPS if INCLUDE_CONTROL else {})}
CONTROL_A = "A: samo CE"
NO_METHOD = "---"                                        # method of the control A in specs.py


def group_rows(df: pd.DataFrame, group: str, method: str) -> pd.DataFrame:
    """Rows of one group for one SSL-method panel; the method-free control A belongs to every panel."""
    if group == CONTROL_A:
        return df[df["group"] == group]
    return df[(df["group"] == group) & (df["method"] == method)]


def ordered_models(df: pd.DataFrame, groups=None):
    """Model order used in all tables: groups (main, then control), inside a group the SSL methods."""
    groups = PLOT_GROUPS if groups is None else groups
    return [m for g in groups for meth in METHODS + [NO_METHOD]
            for m in df[(df["group"] == g) & (df["method"] == meth)]["model"].unique()]


def is_main(group: str) -> bool:
    return group in GROUPS
ATTACK_STYLE = {"pgd": ("-", 2.0, "PGD-20"), "fgsm": ("--", 1.4, "FGSM")}
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
STYLE_KEY = "#9a9893"  # neutral grey for the solid/dashed key - distinct from the teacher's dark grey


def _num(v) -> str:
    """Polish decimal comma for tick labels: 0.5 -> 0,5."""
    return f"{v:g}".replace(".", ",")


def _rc():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "legend.frameon": False, "savefig.dpi": 300,
    })


# ---------------------------------------------------------------- data

def load_results(path: Path = OUT_ROOT / "results.csv", subset: str = "full") -> pd.DataFrame:
    """results.csv -> clean DataFrame. Re-runs of the same (model, attack, eps) keep the LAST row."""
    df = pd.read_csv(path)
    df = df[df["subset"] == subset].copy()
    df = df.drop_duplicates(subset=["model", "attack", "eps_255", "subset"], keep="last")
    for c in ["clean_acc", "robust_acc", "asr"]:
        df[c] = df[c] * 100.0
    return df


def eps_half(eps: np.ndarray, acc: np.ndarray, clean: float) -> float:
    """
    eps_1/2 - budget at which robust accuracy falls to HALF of the clean accuracy,
    linearly interpolated in log2(eps) between the measured points (eps in 1/255 units).
    Censored values (no extrapolation outside the sweep):
      -e_min  if accuracy is already below clean/2 at the smallest eps   (printed as "<e_min")
      nan     if accuracy never falls below clean/2 in the sweep          (printed as "--")
    """
    order = np.argsort(eps)
    e, a = np.asarray(eps, float)[order], np.asarray(acc, float)[order]
    target = clean / 2
    if a[0] <= target:
        return -float(e[0])
    for i in range(1, len(e)):
        if a[i] <= target < a[i - 1]:
            l0, l1 = np.log2(e[i - 1]), np.log2(e[i])
            t = (a[i - 1] - target) / max(a[i - 1] - a[i], 1e-12)
            return float(2 ** (l0 + t * (l1 - l0)))
    return float("nan")


def summary_table(df: pd.DataFrame, attacks: Iterable[str] = ("fgsm", "pgd"),
                  models: Optional[List[str]] = None) -> pd.DataFrame:
    """One row per model: clean acc, robust acc per (attack, eps), eps_1/2 per attack."""
    rows = []
    order = models or list(dict.fromkeys(df["model"]))
    for m in order:
        d = df[df["model"] == m]
        if d.empty:
            continue
        r = {"model": m, "group": d["group"].iloc[0], "method": d["method"].iloc[0],
             "arch": d["arch"].iloc[0], "clean": d["clean_acc"].iloc[0]}
        for a in attacks:
            da = d[d["attack"] == a].sort_values("eps_255")
            for e, acc in zip(da["eps_255"], da["robust_acc"]):
                r[f"{a}_{e:g}"] = acc
            if not da.empty:
                r[f"{a}_eps_half"] = eps_half(da["eps_255"].values, da["robust_acc"].values, r["clean"])
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures

def _panel(ax, df: pd.DataFrame, method: str, attacks, eps_values):
    xs = np.arange(len(eps_values) + 1)  # position 0 = clean
    for g, (label, color, marker) in PLOT_GROUPS.items():
        d = group_rows(df, g, method)
        if d.empty:
            continue
        clean = d["clean_acc"].iloc[0]
        for a in attacks:
            da = d[d["attack"] == a].set_index("eps_255")["robust_acc"]
            ys = [clean] + [da.get(e, np.nan) for e in eps_values]
            ls, lw, _ = ATTACK_STYLE[a]
            filled = a == "pgd"
            ax.plot(xs, ys, ls=ls, lw=lw, color=color, marker=marker, ms=5.5 if filled else 4.5,
                    mfc=color if filled else "white", mec=color, mew=1.2, zorder=3 if filled else 2,
                    alpha=1.0 if filled else 0.85)
    ax.set_title(method, color=INK)
    ax.set_xticks(xs)
    ax.set_xticklabels(["0"] + [_num(e) for e in eps_values])
    ax.set_ylim(-2, 90)
    ax.set_yticks(range(0, 91, 20))
    ax.set_xlim(-0.25, xs[-1] + 0.25)


def _legend_handles(attacks):
    h = [Line2D([], [], color=c, marker=mk, lw=2, ms=6, label=lab) for lab, c, mk in PLOT_GROUPS.values()]
    if len(attacks) > 1:
        h += [Line2D([], [], color=STYLE_KEY, ls=ATTACK_STYLE[a][0], lw=ATTACK_STYLE[a][1],
                     label=ATTACK_STYLE[a][2] + (" (pełne znaczniki)" if a == "pgd" else " (puste znaczniki)"))
              for a in attacks]
    return h


def plot_eps_curves(df: pd.DataFrame, out_dir: Path, attacks=("pgd",), methods=METHODS,
                    fname: Optional[str] = None, title: Optional[str] = None) -> Path:
    """Small multiples: one panel per SSL method; the 6th cell holds the legend."""
    _rc()
    eps_values = sorted(df["eps_255"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.4), sharey=True)
    for ax, m in zip(axes.flat, methods):
        _panel(ax, df, m, attacks, eps_values)
    for ax in axes[1, :]:
        ax.set_xlabel("ε · 255   (0 = obraz czysty)")
    for ax in axes[:, 0]:
        ax.set_ylabel("dokładność [%]")
    leg_ax = axes.flat[len(methods)]
    leg_ax.axis("off")
    leg_ax.legend(handles=_legend_handles(attacks), loc="center", fontsize=8 if INCLUDE_CONTROL else 8.5,
                  handlelength=3.2, labelspacing=0.8 if INCLUDE_CONTROL else 0.9, title="grupa modeli",
                  title_fontsize=9)
    names = " i ".join(ATTACK_STYLE[a][2] for a in attacks)
    fig.suptitle(title or f"Dokładność pod atakiem {names} (L∞) w funkcji budżetu ε  "
                          f"(CIFAR-10, 10 000 obrazów testowych)", fontsize=11, color=INK)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / (fname or f"eps_curves_{'_'.join(sorted(attacks))}.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------- LaTeX

MODEL_LABELS_TEX = {
    "R50 SSL": "R50", "R18 SSL (STL-10)": "R18 SSL", "D: uczeń z etykietami": "D", "F: bez etykiet": "F",
    "A: samo CE": "A (kontrola)", "C: CE + MSE cech": "C (kontrola)",
}


def _fmt(v, nd=1):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    if v < 0:  # censored eps_1/2 (see eps_half)
        return "$<$" + f"{-v:g}".replace(".", "{,}")
    return f"{v:.{nd}f}".replace(".", "{,}")


def latex_table(tab: pd.DataFrame, eps_values, path: Path, attacks=("fgsm", "pgd")) -> Path:
    """booktabs table, Polish decimal commas, the best value in every column in bold."""
    cols = ["clean"] + [f"{a}_{e:g}" for a in attacks for e in eps_values] + [f"{attacks[-1]}_eps_half"]
    # bold only where "best" is meaningful: clean, PGD and eps_1/2 (FGSM is just an upper bound)
    best = {c: tab[c].max() for c in cols if c in tab and not c.startswith("fgsm")}
    n_eps = len(eps_values)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Dokładność [\%] modeli pod atakami FGSM i PGD-20 ($L_\infty$) dla budżetów "
        r"$\varepsilon \in \{0{,}5;1;2;4;8\}/255$ (CIFAR-10, 10\,000 obrazów testowych). "
        r"$\varepsilon_{1/2}$ -- budżet, przy którym dokładność pod atakiem PGD spada do połowy dokładności "
        r"czystej (interpolacja w skali $\log_2\varepsilon$; $<0{,}5$ -- spadek poniżej połowy już przy najmniejszym "
        r"budżecie). Pogrubiono najlepszy wynik w kolumnach dokładności czystej, PGD i $\varepsilon_{1/2}$.}",
        r"\label{tab:ataki-gradientowe}",
        r"\begin{tabular}{ll r " + "r" * n_eps + " " + "r" * n_eps + " r}",
        r"\toprule",
        r" & & & \multicolumn{" + str(n_eps) + r"}{c}{FGSM, $\varepsilon\cdot 255$} & \multicolumn{"
        + str(n_eps) + r"}{c}{PGD-20, $\varepsilon\cdot 255$} & \\",
        r"\cmidrule(lr){4-" + str(3 + n_eps) + r"} \cmidrule(lr){" + str(4 + n_eps) + "-" + str(3 + 2 * n_eps) + "}",
        r"Grupa & Metoda & Czysta & " + " & ".join(_fmt(e, 1).replace("{,}0", "") for e in eps_values) + " & "
        + " & ".join(_fmt(e, 1).replace("{,}0", "") for e in eps_values) + r" & $\varepsilon_{1/2}\cdot 255$ \\",
        r"\midrule",
    ]
    prev = None
    for _, r in tab.iterrows():
        g = MODEL_LABELS_TEX.get(r["group"], r["group"])
        if prev is not None and g != prev:
            lines.append(r"\midrule")
        cells = []
        for c in cols:
            v = r.get(c, np.nan)
            nd = 2 if c.endswith("eps_half") else 1
            s = _fmt(v, nd)
            if c in best and not np.isnan(v) and np.isclose(v, best[c]) and best[c] > 0.05:
                s = r"\textbf{" + s + "}"
            cells.append(s)
        lines.append(f"{g if g != prev else ''} & {r['method']} & " + " & ".join(cells) + r" \\")
        prev = g
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------- entry point

def make_section_8_1(results_csv: Path = OUT_ROOT / "results.csv", out_root: Path = OUT_ROOT):
    df = load_results(results_csv)
    df = df[df["attack"].isin(["fgsm", "pgd"])]
    df = df[df["group"].isin(PLOT_GROUPS)]  # 16 main models (+ controls A and C if INCLUDE_CONTROL)
    eps_values = sorted(df["eps_255"].unique())
    fig_dir, tab_dir = Path(out_root) / "figures" / "ch8", Path(out_root) / "tables"
    order = ordered_models(df)
    tab = summary_table(df, models=order)
    tab_dir.mkdir(parents=True, exist_ok=True)
    tab.round(3).to_csv(tab_dir / "gradient_attacks_summary.csv", index=False)
    figs = [plot_eps_curves(df, fig_dir, attacks=("pgd",)),
            plot_eps_curves(df, fig_dir, attacks=("fgsm",)),
            plot_eps_curves(df, fig_dir, attacks=("pgd", "fgsm"), fname="eps_curves_fgsm_pgd.png")]
    tex = latex_table(tab, eps_values, tab_dir / "tab_gradient_attacks.tex")
    for f in figs + [tex, tab_dir / "gradient_attacks_summary.csv"]:
        print(f"[PLOTS] {f}")
    return df, tab


if __name__ == "__main__":
    make_section_8_1()
