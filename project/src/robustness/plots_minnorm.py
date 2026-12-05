"""
Figures, tables and sanity checks for chapter 8.2 (minimum-norm attacks: DeepFool, C&W L2).
Reads results_minnorm.csv + minnorm/<model>_<attack>.npz - no model is loaded here.

    python -m project.src.robustness.plots_minnorm

Outputs (project/models_out/robustness/figures/ch8/ and .../tables/):
  l2_curves_cw.png / l2_curves_deepfool.png
        5 panels (one per SSL method): accuracy vs L2 budget read off the per-image minimal distances
        (acc(b) = correct AND ||delta_min|| > b), same layout as the eps curves of 8.1
  l2_boxplot.png        distribution of the minimal ||delta||_2 per model (C&W boxes, DeepFool medians)
  geometry_scatter.png  effective rank (chapters 6-7) vs median C&W distance and vs eps_1/2 of PGD (8.1)
  tab_minnorm_attacks.tex, minnorm_summary.csv
  sanity_checks.csv     checks of Maciag & Sarwas (VISAPP 2026) for 8.1 + checks of the min-norm attacks
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from project.src.robustness.plots import (GROUPS, INK, INK_2, METHODS, MODEL_LABELS_TEX,  # noqa: E402
                                          OUT_ROOT, PLOT_GROUPS, _fmt, _rc, group_rows, is_main, load_results,
                                          ordered_models)

ATTACK_LABELS = {"cw": "C&W L2", "deepfool": "DeepFool"}
#: reference L2 norms: the same change on EVERY pixel (sqrt(3072) * k / 255)
L2_REFERENCES = {"1/255 na każdym pikselu": np.sqrt(3072) / 255, "8/255 na każdym pikselu": 8 * np.sqrt(3072) / 255}


# ---------------------------------------------------------------- data

def load_minnorm(out_root: Path = OUT_ROOT, subset: str = "1000") -> Tuple[pd.DataFrame, Dict]:
    """Summary rows (last run per model/attack) + per-image arrays {(model, attack): dict}."""
    out_root = Path(out_root)
    summary = pd.read_csv(out_root / "results_minnorm.csv")
    summary = summary[summary["subset"].astype(str) == subset]
    summary = summary.drop_duplicates(subset=["model", "attack", "subset"], keep="last")
    per = {}
    for _, r in summary.iterrows():
        npz = out_root / "minnorm" / f"{r['model']}_{r['attack']}.npz"
        if npz.exists():
            with np.load(npz, allow_pickle=False) as z:
                per[(r["model"], r["attack"])] = {k: z[k] for k in z.files}
    return summary, per


def accuracy_vs_l2(p: Dict[str, np.ndarray], budgets: np.ndarray) -> np.ndarray:
    """Upper bound of the robust accuracy at every L2 budget (attack gives an upper bound of d*)."""
    survives = p["correct"][None, :] & (~p["success"][None, :] | (p["l2"][None, :] > budgets[:, None]))
    return 100.0 * survives.mean(1)


def _ok_l2(p):
    return p["l2"][p["correct"] & p["success"]]


def _order(summary: pd.DataFrame):
    return ordered_models(summary)


# ---------------------------------------------------------------- figures

def plot_l2_curves(summary: pd.DataFrame, per: Dict, attack: str, out_dir: Path) -> Path:
    _rc()
    budgets = np.geomspace(1e-3, 3.0, 300)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.4), sharey=True)
    s = summary[summary["attack"] == attack]
    for ax, method in zip(axes.flat, METHODS):
        for g, (label, color, marker) in PLOT_GROUPS.items():
            for m in group_rows(s, g, method)["model"]:
                if (m, attack) not in per:
                    continue
                acc = accuracy_vs_l2(per[(m, attack)], budgets)
                ax.plot(budgets, acc, color=color, lw=2)
                med = np.median(_ok_l2(per[(m, attack)]))
                ax.plot([med], [np.interp(np.log(med), np.log(budgets), acc)], marker=marker, color=color,
                        ms=6, mec="white", mew=0.8, zorder=4)
        for lab, v in L2_REFERENCES.items():
            ax.axvline(v, color=INK_2, lw=0.8, ls=":", zorder=1)
        ax.set_xscale("log")
        ax.set_title(method, color=INK)
        ax.set_ylim(-2, 90)
        ax.set_yticks(range(0, 91, 20))
    for ax in axes[1, :]:
        ax.set_xlabel("budżet ‖δ‖₂ (skala log)")
    for ax in axes[:, 0]:
        ax.set_ylabel("dokładność [%]")
    leg = axes.flat[len(METHODS)]
    leg.axis("off")
    handles = [Line2D([], [], color=c, lw=2, marker=mk, ms=6, mec="white", label=lab) for lab, c, mk in PLOT_GROUPS.values()]
    handles += [Line2D([], [], color=INK_2, lw=0.8, ls=":", label="‖δ‖∞ = 1/255 i 8/255\nna każdym pikselu (L2: 0,22 i 1,74)")]
    leg.legend(handles=handles, loc="center", fontsize=8, handlelength=3.0, labelspacing=0.8,
               title="grupa modeli (znacznik = mediana ‖δ‖₂)", title_fontsize=8.5)
    fig.suptitle(f"Dokładność w funkcji budżetu L2 wyznaczona z minimalnych zaburzeń {ATTACK_LABELS.get(attack, attack)} "
                 f"(CIFAR-10, 1000 obrazów)", fontsize=11, color=INK)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"l2_curves_{attack}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_l2_box(summary: pd.DataFrame, per: Dict, out_dir: Path, attack: str = "cw",
                overlay: Optional[str] = "deepfool") -> Path:
    _rc()
    order = [m for m in _order(summary) if (m, attack) in per]
    fig, ax = plt.subplots(figsize=(max(7.0, 0.62 * len(order) + 2), 4.4))
    data = [np.clip(_ok_l2(per[(m, attack)]), 1e-4, None) for m in order]
    groups = [summary[summary["model"] == m]["group"].iloc[0] for m in order]
    # whiskers = 5th / 95th percentile: the default 1.5 IQR rule is computed on the LINEAR scale and
    # on a log axis it stretches the lower whisker down to the smallest value
    bp = ax.boxplot(data, positions=range(len(order)), widths=0.6, showfliers=False, patch_artist=True, whis=(5, 95),
                    medianprops=dict(color=INK, lw=1.4), whiskerprops=dict(color=INK_2), capprops=dict(color=INK_2))
    for box, g in zip(bp["boxes"], groups):
        box.set_facecolor(PLOT_GROUPS[g][1])
        box.set_alpha(0.75)
        box.set_edgecolor(INK_2)
    if overlay:
        for i, m in enumerate(order):
            if (m, overlay) in per:
                ax.plot(i, np.median(_ok_l2(per[(m, overlay)])), marker="D", color="white", mec=INK, ms=5.5, zorder=4)
    ax.set_yscale("log")
    ax.set_xticks(range(len(order)))
    methods = [summary[summary["model"] == m]["method"].iloc[0] for m in order]
    ax.set_xticklabels([f"{MODEL_LABELS_TEX.get(g, g)}\n{me if me != '---' else ''}" for g, me in zip(groups, methods)],
                       fontsize=7.5)
    ax.set_ylabel("minimalne ‖δ‖₂ (skala log)")
    ax.grid(axis="x", visible=False)
    handles = [Line2D([], [], color=c, lw=8, alpha=0.75, label=lab) for lab, c, _ in PLOT_GROUPS.values()]
    if overlay:
        handles += [Line2D([], [], ls="", marker="D", color="white", mec=INK, label=f"mediana {ATTACK_LABELS[overlay]}")]
    ax.legend(handles=handles, fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
    ax.set_title(f"Rozkład minimalnej normy zaburzenia {ATTACK_LABELS.get(attack, attack)} "
                 f"(pudełko: kwartyle, wąsy: 5.–95. percentyl)", fontsize=10, color=INK)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "l2_boxplot.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


_COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def _spearman(a, b) -> float:
    ra, rb = pd.Series(a).rank(), pd.Series(b).rank()
    return float(np.corrcoef(ra, rb)[0, 1])


def plot_geometry(tab: pd.DataFrame, out_dir: Path) -> Optional[Path]:
    """r_eff (chapters 6-7) vs median C&W distance and vs eps_1/2 of PGD (8.1). Needs columns r_eff, cw_l2_median."""
    if "r_eff" not in tab or tab["r_eff"].isna().all():
        return None
    _rc()
    panels = [("cw_l2_median", "mediana minimalnego ‖δ‖₂ (C&W)")]
    if "pgd_eps_half" in tab:
        panels.append(("pgd_eps_half", "ε½ · 255  (PGD, podrozdział 8.1)"))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.0 * len(panels), 4.0), squeeze=False)
    for ax, (col, ylabel) in zip(axes[0], panels):
        d_all = tab.dropna(subset=["r_eff", col])
        d = d_all[d_all["group"].map(is_main)]            # correlations: the 16 main models only (as in v1.6)
        for g, (label, color, marker) in PLOT_GROUPS.items():
            dg = d_all[d_all["group"] == g]
            if g in GROUPS:
                dg = d[d["group"] == g]
            vals = dg[col].to_numpy(dtype=float)
            cens = vals < 0                                  # eps_1/2 below the sweep: "< |value|"
            ax.scatter(dg["r_eff"][~cens], vals[~cens], color=color, marker=marker, s=46, edgecolor="white",
                       linewidth=0.7, label=label, zorder=3)
            if cens.any():
                ax.scatter(dg["r_eff"][cens], -vals[cens], color=color, marker="v", s=46, edgecolor="white",
                           linewidth=0.7, zorder=3, label=None if (~cens).any() else label)
        rho_all = _spearman(d["r_eff"], d[col].where(d[col] >= 0, d[col].abs() / 2))
        r18 = d[d["arch"] == "ResNet-18"]
        rho_18 = _spearman(r18["r_eff"], r18[col]) if len(r18) > 2 else float("nan")
        ax.set_xscale("log")
        ax.set_xlabel("rząd efektywny przestrzeni cech (rozdz. 6–7, skala log)")
        ax.set_ylabel(ylabel)
        ax.yaxis.set_major_formatter(_COMMA)
        ax.set_title(f"Spearman (16 modeli głównych): wszystkie {rho_all:+.2f}  |  ResNet-18 {rho_18:+.2f}"
                     .replace(".", ","), fontsize=8.5, color=INK)
    axes[0][0].legend(fontsize=7.5, loc="upper right")
    fig.suptitle("Geometria przestrzeni cech a odporność (▼ = wartość poniżej najmniejszego badanego ε; "
                 "modele kontrolne A i C pokazano, lecz nie wliczono do korelacji)", fontsize=10, color=INK)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "geometry_scatter.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------- tables / checks

def geometry_spearman(tab: pd.DataFrame) -> pd.DataFrame:
    """Spearman r_eff vs robustness: 16 main models (as in the text) and the same with the controls A and C."""
    rows = []
    for col in ("cw_l2_median", "pgd_eps_half"):
        if col not in tab:
            continue
        d = tab.dropna(subset=["r_eff", col])
        y = d[col].where(d[col] >= 0, d[col].abs() / 2)
        main = d["group"].map(is_main)
        r18 = d["arch"] == "ResNet-18"
        for name, sel in [("16 modeli głównych", main), ("ResNet-18 (główne)", main & r18),
                          ("wszystkie + kontrola A, C", main | ~main), ("ResNet-18 + kontrola A, C", r18)]:
            if sel.sum() >= 3:
                rows.append({"measure": col, "models": name, "n": int(sel.sum()),
                             "spearman_vs_r_eff": round(_spearman(d.loc[sel, "r_eff"], y[sel]), 3)})
    return pd.DataFrame(rows)


def minnorm_table(summary: pd.DataFrame, per: Dict) -> pd.DataFrame:
    rows = []
    for m in _order(summary):
        s = summary[summary["model"] == m]
        r = {"model": m, "group": s["group"].iloc[0], "method": s["method"].iloc[0], "arch": s["arch"].iloc[0],
             "clean": 100 * s["clean_acc"].iloc[0]}
        for a in ("deepfool", "cw"):
            sa = s[s["attack"] == a]
            if sa.empty:
                continue
            sa = sa.iloc[0]
            r[f"{a}_l2_median"] = sa["l2_median"]
            r[f"{a}_rho_adv"] = sa["rho_adv"]
            r[f"{a}_success"] = 100 * sa["success_rate"]
            r[f"{a}_success_q8"] = 100 * sa["success_rate_q8"]
            r[f"{a}_n_iter"] = sa.get("n_iter_mean", np.nan)
        if (m, "cw") in per and (m, "deepfool") in per:
            pc, pd_ = per[(m, "cw")], per[(m, "deepfool")]
            both = pc["correct"] & pc["success"] & pd_["success"]
            r["cw_le_df"] = 100 * float(np.mean(pc["l2"][both] <= pd_["l2"][both] * (1 + 1e-6))) if both.any() else np.nan
            r["cw_df_ratio"] = r.get("cw_l2_median", np.nan) / r.get("deepfool_l2_median", np.nan)
        rows.append(r)
    return pd.DataFrame(rows)


def sanity_checks(results_81: Optional[pd.DataFrame], tab82: Optional[pd.DataFrame],
                  results_81_subset: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """
    8.1 - Maciag & Sarwas (VISAPP 2026), Sec. 5: (i) robust accuracy non-increasing in eps,
    (ii) PGD not weaker than FGSM at the same eps, (iii) R restarts not weaker than 1 run.
    8.2 - success rate ~100 %, C&W not worse than DeepFool for most images.
    """
    rows = []
    if results_81 is not None and not results_81.empty:
        for (m, a), d in results_81[results_81["attack"].isin(["fgsm", "pgd"])].groupby(["model", "attack"]):
            acc = d.sort_values("eps_255")["robust_acc"].to_numpy()
            worst = float(np.max(np.diff(acc))) if len(acc) > 1 else 0.0
            rows.append({"check": "(i) monotonic in eps", "model": m, "attack": a, "ok": worst <= 0.05,
                         "value": round(worst, 3), "note": "max increase of robust acc [pp] between eps"})
        piv = results_81.pivot_table(index=["model", "eps_255"], columns="attack", values="robust_acc")
        if {"fgsm", "pgd"} <= set(piv.columns):
            for m, d in piv.groupby(level=0):
                gap = float((d["pgd"] - d["fgsm"]).max())
                rows.append({"check": "(ii) PGD <= FGSM", "model": m, "attack": "pgd", "ok": gap <= 0.05,
                             "value": round(gap, 3), "note": "max(PGD - FGSM) [pp]"})
    if results_81_subset is not None and not results_81_subset.empty:
        piv = results_81_subset.pivot_table(index=["model", "eps_255"], columns="attack", values="robust_acc")
        rcols = [c for c in piv.columns if str(c).startswith("pgd_r")]
        if "pgd" in piv.columns:
            for rc in rcols:
                for m, d in piv.groupby(level=0):
                    d = d.dropna(subset=[rc, "pgd"])
                    if d.empty:
                        continue
                    gap = float((d[rc] - d["pgd"]).max())
                    rows.append({"check": f"(iii) {rc} <= pgd", "model": m, "attack": rc, "ok": gap <= 0.5,
                                 "value": round(gap, 3), "note": "max(restarts - single) [pp], subset 1000"})
    if tab82 is not None and not tab82.empty:
        for _, r in tab82.iterrows():
            for a in ("deepfool", "cw"):
                if f"{a}_success" in r and not pd.isna(r[f"{a}_success"]):
                    rows.append({"check": f"success {a}", "model": r["model"], "attack": a,
                                 "ok": r[f"{a}_success"] >= 99.0, "value": round(r[f"{a}_success"], 2),
                                 "note": "% of correctly classified images fooled"})
            if "cw_le_df" in r and not pd.isna(r["cw_le_df"]):
                rows.append({"check": "C&W <= DeepFool", "model": r["model"], "attack": "cw",
                             "ok": r["cw_le_df"] >= 80.0, "value": round(r["cw_le_df"], 1),
                             "note": "% of images where C&W found a perturbation not larger than DeepFool"})
    return pd.DataFrame(rows)


def latex_minnorm_table(tab: pd.DataFrame, path: Path) -> Path:
    cols = [("clean", 1), ("deepfool_l2_median", 3), ("deepfool_rho_adv", 2), ("deepfool_n_iter", 1),
            ("cw_l2_median", 3), ("cw_rho_adv", 2), ("cw_success_q8", 1), ("cw_df_ratio", 2)]
    best = {c: tab[c].max() for c, _ in cols if c in tab and c in ("clean", "deepfool_l2_median", "cw_l2_median")}
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Ataki o minimalnej normie $L_2$ (CIFAR-10, 1000 obrazów testowych, po 100 z każdej klasy). "
        r"Mediana minimalnego $\|\delta\|_2$ i $\rho_{\text{adv}} = \mathbb{E}\,\|\delta\|_2 / \|x\|_2$ "
        r"(w \%) wyznaczono dla obrazów poprawnie klasyfikowanych przed atakiem. Sukces 8-bit -- odsetek przykładów, "
        r"które pozostają skuteczne po zaokrągleniu do 256 poziomów jasności. C\&W/DF -- stosunek median. "
        r"Pogrubiono największą odległość w kolumnie.}",
        r"\label{tab:ataki-minimalne}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{ll r rrr rrrr}",
        r"\toprule",
        r" & & & \multicolumn{3}{c}{DeepFool} & \multicolumn{4}{c}{C\&W $L_2$} \\",
        r"\cmidrule(lr){4-6} \cmidrule(lr){7-10}",
        r"Grupa & Metoda & Czysta & med. $\|\delta\|_2$ & $\rho_{\text{adv}}$ [\%] & iter. & "
        r"med. $\|\delta\|_2$ & $\rho_{\text{adv}}$ [\%] & sukces 8-bit [\%] & C\&W/DF \\",
        r"\midrule",
    ]
    prev = None
    for _, r in tab.iterrows():
        g = MODEL_LABELS_TEX.get(r["group"], r["group"])
        if prev is not None and g != prev:
            lines.append(r"\midrule")
        cells = []
        for c, nd in cols:
            v = r.get(c, np.nan)
            v = 100 * v if c.endswith("rho_adv") and not pd.isna(v) else v
            s = _fmt(v, nd)
            if c in best and not pd.isna(v) and np.isclose(v, best[c]):
                s = r"\textbf{" + s + "}"
            cells.append(s)
        lines.append(f"{g if g != prev else ''} & {r['method']} & " + " & ".join(cells) + r" \\")
        prev = g
    lines += [r"\bottomrule", r"\end{tabular}%", "}", r"\end{table}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def effective_ranks(models) -> Dict[str, Optional[float]]:
    """r_eff from the benchmark reports of chapters 6-7 (None if the report is missing)."""
    try:
        from project.src.robustness.specs import benchmark_metric
    except Exception:
        return {m: None for m in models}
    out = {}
    for m in models:
        try:
            out[m] = benchmark_metric(m, "Effective rank")
        except Exception:
            out[m] = None
    return out


# ---------------------------------------------------------------- entry point

def make_section_8_2(out_root: Path = OUT_ROOT, r_eff: Optional[Dict[str, float]] = None):
    out_root = Path(out_root)
    fig_dir, tab_dir = out_root / "figures" / "ch8", out_root / "tables"
    summary, per = load_minnorm(out_root)
    summary = summary[summary["group"].isin(PLOT_GROUPS)]
    tab = minnorm_table(summary, per)
    r_eff = r_eff if r_eff is not None else effective_ranks(tab["model"])
    tab["r_eff"] = tab["model"].map(r_eff).astype(float)
    grad = tab_dir / "gradient_attacks_summary.csv"
    if grad.exists():
        g = pd.read_csv(grad)[["model", "pgd_eps_half"]]
        tab = tab.merge(g, on="model", how="left")
    tab_dir.mkdir(parents=True, exist_ok=True)
    tab.round(5).to_csv(tab_dir / "minnorm_summary.csv", index=False)

    paths = [plot_l2_curves(summary, per, a, fig_dir) for a in ("cw", "deepfool") if (summary["attack"] == a).any()]
    paths.append(plot_l2_box(summary, per, fig_dir))
    geo = plot_geometry(tab, fig_dir)
    if geo:
        paths.append(geo)
        gs = geometry_spearman(tab)
        gs.to_csv(tab_dir / "geometry_spearman.csv", index=False)
        paths.append(tab_dir / "geometry_spearman.csv")
        print(gs.to_string(index=False))
    paths.append(latex_minnorm_table(tab, tab_dir / "tab_minnorm_attacks.tex"))
    try:
        res81 = load_results(out_root / "results.csv")
        res81_1000 = load_results(out_root / "results.csv", subset="1000")
    except Exception:
        res81, res81_1000 = None, None
    checks = sanity_checks(res81, tab, res81_1000)
    checks.to_csv(tab_dir / "sanity_checks.csv", index=False)
    paths.append(tab_dir / "sanity_checks.csv")
    for p in paths:
        print(f"[PLOTS] {p}")
    if not checks.empty and (~checks["ok"].astype(bool)).any():
        print("[CHECKS] failed:")
        print(checks[~checks["ok"].astype(bool)].to_string(index=False))
    return summary, per, tab, checks


if __name__ == "__main__":
    make_section_8_2()
