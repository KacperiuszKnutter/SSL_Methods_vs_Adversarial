"""
Figures and table for chapter 8.4 (track B - attacks on the representation), built from
results.csv (accuracy of the frozen head) and results_feature.csv (feature metrics). No model is loaded.

    python -m project.src.robustness.plots_feature

All numbers come from the SAME fixed subset of 1000 test images (100 per class) and the same eps sweep;
PGD of track A is re-run on that subset in the same command, so both tracks are directly comparable.

Outputs (project/models_out/robustness/figures/ch8/ and .../tables/):
  feature_acc_curves.png       - accuracy of the frozen linear head vs eps: PGD (track A, labels) and the three
                                 label-free attacks; line = median over the SSL methods of a group, band = min-max
  feature_metrics_curves.png   - what happens to the representation: 1-cos (Cosine-PGD vs PGD),
                                 E_top(adv)/E_top(clean) under SVD top-k, E_tail(adv)/E_tail(clean) under SVD tail-m
  feature_geometry.png         - r_eff (chapter 6) vs eps_1/2 under SVD top-k and Cosine-PGD; eps_1/2 PGD vs Cosine-PGD
  tab_feature_attacks.tex, feature_summary.csv, feature_spearman.csv
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from project.src.robustness.plots import (GROUPS, INK, INK_2, METHODS, MODEL_LABELS_TEX, OUT_ROOT,  # noqa: E402
                                          PLOT_GROUPS, _fmt, _num, _rc, eps_half, is_main, ordered_models)

ATTACKS_B = ["pgd", "cos_pgd", "svd_top", "svd_tail"]
ATTACK_PL = {"pgd": "PGD-20 (tor A, z etykietami)", "cos_pgd": "Cosine-PGD", "svd_top": "SVD top-k",
             "svd_tail": "SVD tail-m"}
ATTACK_TEX = {"pgd": "PGD", "cos_pgd": "Cosine-PGD", "svd_top": "SVD top-$k$", "svd_tail": "SVD tail-$m$"}


# ---------------------------------------------------------------- data

def _read(path: Path, subset: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["subset"].astype(str) == subset]
    df = df.drop_duplicates(subset=["model", "attack", "eps_255", "subset"], keep="last")
    return df[df["group"].isin(PLOT_GROUPS)].copy()


def load_track_b(out_root: Path = OUT_ROOT, subset: str = "1000"):
    """(accuracy rows from results.csv for the 4 attacks, feature rows from results_feature.csv) - in %."""
    out_root = Path(out_root)
    acc = _read(out_root / "results.csv", subset)
    acc = acc[acc["attack"].isin(ATTACKS_B)]
    for c in ["clean_acc", "robust_acc", "asr"]:
        acc[c] = acc[c] * 100
    feat = _read(out_root / "results_feature.csv", subset)
    for c in ["clean_acc", "robust_acc", "asr"]:
        feat[c] = feat[c] * 100
    return acc, feat


def _order(df: pd.DataFrame):
    return ordered_models(df)


def _censor_num(v: float, e_max: float) -> float:
    """eps_1/2 for ranking / plotting: '<e_min' -> e_min/2, 'never below half' -> 2*e_max."""
    if v is None or np.isnan(v):
        return 2 * e_max
    return abs(v) / 2 if v < 0 else v


def r_eff_values(models, out_root: Path = OUT_ROOT) -> pd.DataFrame:
    """r_eff of chapter 6 (benchmark reports, test set) and r_eff of the train basis of 8.4 (svd/basis_summary.csv)."""
    try:
        from project.src.robustness.specs import benchmark_metric
    except Exception:  # pragma: no cover
        benchmark_metric = None
    rows = []
    for m in models:
        try:
            v = benchmark_metric(m, "Effective rank") if benchmark_metric else None
        except Exception:
            v = None
        rows.append({"model": m, "r_eff": v})
    out = pd.DataFrame(rows)
    mn = Path(out_root) / "tables" / "minnorm_summary.csv"          # fallback: r_eff already collected in 8.2
    if out["r_eff"].isna().any() and mn.exists():
        prev = pd.read_csv(mn)
        if "r_eff" in prev:
            out["r_eff"] = out["r_eff"].fillna(out["model"].map(prev.set_index("model")["r_eff"]))
    bs = Path(out_root) / "svd" / "basis_summary.csv"
    if bs.exists():
        b = pd.read_csv(bs).drop_duplicates("model", keep="last")
        out = out.merge(b[["model", "r_eff_train", "share_top10", "k_90"]], on="model", how="left")
    return out


def summary_table(acc: pd.DataFrame, feat: pd.DataFrame, eps_ref: float = 1.0,
                  r_eff: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    rows = []
    for m in _order(acc):
        d = acc[acc["model"] == m]
        r = {"model": m, "group": d["group"].iloc[0], "method": d["method"].iloc[0], "arch": d["arch"].iloc[0],
             "clean": d["clean_acc"].iloc[0]}
        for a in ATTACKS_B:
            da = d[d["attack"] == a].sort_values("eps_255")
            if da.empty:
                continue
            for e, v in zip(da["eps_255"], da["robust_acc"]):
                r[f"{a}_{e:g}"] = v
            r[f"{a}_eps_half"] = eps_half(da["eps_255"].values, da["robust_acc"].values, r["clean"])
        f = feat[(feat["model"] == m) & np.isclose(feat["eps_255"], eps_ref)].set_index("attack")
        for a, col, key in [("cos_pgd", "cos_drift_median", "cos_drift"), ("pgd", "cos_drift_median", "pgd_cos_drift"),
                            ("svd_top", "top_ratio_median", "top_ratio"), ("svd_tail", "tail_ratio_median", "tail_ratio"),
                            ("svd_top", "top_share_clean", "top_share_clean")]:
            r[key] = f.loc[a, col] if a in f.index else np.nan
        rows.append(r)
    tab = pd.DataFrame(rows)
    if r_eff is not None and not tab.empty:
        tab = tab.merge(r_eff, on="model", how="left")
    return tab


# ---------------------------------------------------------------- figures

def _group_band(ax, xs, curves, color, marker):
    """curves: list of y-arrays (one per SSL method of the group) -> median line + min-max band."""
    Y = np.array(curves, dtype=float)
    med = np.nanmedian(Y, 0)
    ax.fill_between(xs, np.nanmin(Y, 0), np.nanmax(Y, 0), color=color, alpha=0.13, lw=0)
    ax.plot(xs, med, color=color, marker=marker, lw=2, ms=5.5, zorder=3)


def plot_acc_curves(acc: pd.DataFrame, out_dir: Path) -> Path:
    _rc()
    eps_values = sorted(acc["eps_255"].unique())
    xs = np.arange(len(eps_values) + 1)
    attacks = [a for a in ATTACKS_B if (acc["attack"] == a).any()]
    fig, axes = plt.subplots(1, len(attacks), figsize=(3.2 * len(attacks) + 0.6, 3.9), sharey=True, squeeze=False)
    for ax, a in zip(axes[0], attacks):
        for g, (label, color, marker) in PLOT_GROUPS.items():
            curves = []
            for m in acc[acc["group"] == g]["model"].unique():
                d = acc[(acc["model"] == m) & (acc["attack"] == a)].set_index("eps_255")["robust_acc"]
                if d.empty:
                    continue
                clean = acc[acc["model"] == m]["clean_acc"].iloc[0]
                curves.append([clean] + [d.get(e, np.nan) for e in eps_values])
            if curves:
                _group_band(ax, xs, curves, color, marker)
        ax.set_title(ATTACK_PL[a], color=INK)
        ax.set_xticks(xs)
        ax.set_xticklabels(["0"] + [_num(e) for e in eps_values])
        ax.set_xlabel("ε · 255   (0 = obraz czysty)")
        ax.set_ylim(-2, 90)
        ax.set_yticks(range(0, 91, 20))
    axes[0][0].set_ylabel("dokładność głowicy liniowej [%]")
    handles = [Line2D([], [], color=c, marker=mk, lw=2, ms=6, label=lab) for lab, c, mk in PLOT_GROUPS.values()]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Tor A (PGD z etykietami) i tor B (ataki na reprezentację bez etykiet): dokładność zamrożonej "
                 "głowicy w funkcji ε (linia – mediana metod SSL w grupie, pas – min–maks)", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "feature_acc_curves.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_metric_curves(feat: pd.DataFrame, out_dir: Path) -> Path:
    _rc()
    eps_values = sorted(feat["eps_255"].unique())
    xs = np.arange(len(eps_values))
    panels = [("cos_pgd", "cos_drift_median", "mediana 1 − cos(z̃, z)", "Cosine-PGD (linia ciągła) i PGD (przerywana)",
               False),
              ("svd_top", "top_ratio_median", "E_top(z̃) / E_top(z)  (skala log)", "SVD top-k: energia k wiodących "
               "kierunków", True),
              ("svd_tail", "tail_ratio_median", "E_tail(z̃) / E_tail(z)  (skala log)", "SVD tail-m: energia m "
               "najsłabszych kierunków", True)]
    panels = [p for p in panels if (feat["attack"] == p[0]).any()]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.9), squeeze=False)
    for ax, (a, col, ylabel, title, logy) in zip(axes[0], panels):
        for g, (label, color, marker) in PLOT_GROUPS.items():
            curves, ref = [], []
            for m in feat[feat["group"] == g]["model"].unique():
                d = feat[(feat["model"] == m) & (feat["attack"] == a)].set_index("eps_255")[col]
                if not d.empty:
                    curves.append([d.get(e, np.nan) for e in eps_values])
                if a == "cos_pgd":
                    dp = feat[(feat["model"] == m) & (feat["attack"] == "pgd")].set_index("eps_255")[col]
                    if not dp.empty:
                        ref.append([dp.get(e, np.nan) for e in eps_values])
            if curves:
                _group_band(ax, xs, curves, color, marker)
            if ref:
                ax.plot(xs, np.nanmedian(np.array(ref, float), 0), color=color, ls="--", lw=1.3, alpha=0.85)
        if logy:
            ax.set_yscale("log")
            ax.axhline(1, color=INK_2, lw=0.8, ls=":")
        ax.set_xticks(xs)
        ax.set_xticklabels([_num(e) for e in eps_values])
        ax.set_xlabel("ε · 255")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=9, color=INK)
    handles = [Line2D([], [], color=c, marker=mk, lw=2, ms=6, label=lab) for lab, c, mk in PLOT_GROUPS.values()]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Zmiana reprezentacji pod atakami toru B (mediana po obrazach; linia – mediana metod w grupie, "
                 "pas – min–maks)", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    path = out_dir / "feature_metrics_curves.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _spearman(a, b) -> float:
    a, b = pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float))
    ok = a.notna() & b.notna()
    if ok.sum() < 3 or a[ok].nunique() < 2 or b[ok].nunique() < 2:
        return float("nan")
    return float(np.corrcoef(a[ok].rank(), b[ok].rank())[0, 1])


def _points(ax, x, y, cens, color, marker, label=None):
    """Measured values - filled markers; censored eps_1/2 (outside the eps sweep) - hollow markers."""
    x, y, cens = np.asarray(x, float), np.asarray(y, float), np.asarray(cens, bool)
    ax.scatter(x[~cens], y[~cens], color=color, marker=marker, s=46, edgecolor="white", linewidth=0.7,
               label=label if (~cens).any() else None, zorder=3)  # no legend entry for an empty scatter
    if cens.any():
        ax.scatter(x[cens], y[cens], facecolor="white", edgecolor=color, marker=marker, s=46, linewidth=1.3,
                   zorder=3, label=None if (~cens).any() else label)


def _cens(v) -> bool:
    return bool(v is None or np.isnan(v) or v < 0)


def plot_geometry(tab: pd.DataFrame, out_dir: Path, e_min: float, e_max: float) -> Optional[Path]:
    """
    Left/middle: r_eff (chapter 6) vs eps_1/2 under SVD top-k and Cosine-PGD.  Right: track A vs track B.
    Censored eps_1/2 are drawn hollow: at e_min/2 ('below the smallest eps') or 2*e_max ('never below half').
    """
    if "r_eff" not in tab or tab["r_eff"].isna().all():
        return None
    _rc()
    cen = lambda v: _censor_num(v, e_max)  # noqa: E731
    panels = [(a, f"ε½ · 255  ({ATTACK_PL[a]})") for a in ("svd_top", "cos_pgd") if f"{a}_eps_half" in tab]
    fig, axes = plt.subplots(1, len(panels) + 1, figsize=(4.4 * (len(panels) + 1), 3.9), squeeze=False)
    main = tab["group"].map(is_main)                   # correlations: the 16 main models only (as in v1.6)
    for ax, (a, ylabel) in zip(axes[0], panels):
        col = f"{a}_eps_half"
        y = tab[col].map(cen)
        for g, (label, color, marker) in PLOT_GROUPS.items():
            d = tab["group"] == g
            _points(ax, tab.loc[d, "r_eff"], y[d], tab.loc[d, col].map(_cens), color, marker, label)
        r18 = main & (tab["arch"] == "ResNet-18")
        ax.set_title(f"Spearman (16 gł.): wszystkie {_spearman(tab.loc[main, 'r_eff'], y[main]):+.2f} | ResNet-18 "
                     f"{_spearman(tab.loc[r18, 'r_eff'], y[r18]):+.2f}".replace(".", ","), fontsize=8.5, color=INK)
        ax.set_xscale("log")
        ax.set_yscale("log", base=2)
        ax.set_xlabel("rząd efektywny (rozdz. 6–7, skala log)")
        ax.set_ylabel(ylabel)
    ax = axes[0][-1]
    if "pgd_eps_half" in tab and "cos_pgd_eps_half" in tab:
        xs, ys = tab["pgd_eps_half"].map(cen), tab["cos_pgd_eps_half"].map(cen)
        cens = tab["pgd_eps_half"].map(_cens) | tab["cos_pgd_eps_half"].map(_cens)
        for g, (label, color, marker) in PLOT_GROUPS.items():
            d = tab["group"] == g
            _points(ax, xs[d], ys[d], cens[d], color, marker)
        lo, hi = min(xs.min(), ys.min()) / 1.3, max(xs.max(), ys.max()) * 1.3
        ax.plot([lo, hi], [lo, hi], color=INK_2, lw=0.8, ls=":")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_xlabel("ε½ · 255  (PGD, tor A)")
        ax.set_ylabel("ε½ · 255  (Cosine-PGD, tor B)")
        ax.set_title(f"Spearman (16 gł.) {_spearman(xs[main], ys[main]):+.2f}  (linia: y = x)".replace(".", ","),
                     fontsize=9, color=INK)
    axes[0][0].legend(fontsize=7, loc="best")
    fig.suptitle("Geometria przestrzeni cech a odporność reprezentacji (puste znaczniki – ε½ poza badanym zakresem: "
                 f"poniżej {_num(e_min)}/255 lub powyżej {_num(e_max)}/255; kontrole A i C nie są wliczane "
                 "do korelacji)", fontsize=9.5, color=INK)
    fig.tight_layout()
    path = out_dir / "feature_geometry.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------- tables

def _fmt_half(v: float, e_max: float) -> str:
    if v is None or np.isnan(v):
        return "$>$" + _num(e_max).replace(",", "{,}")
    return _fmt(v, 2)


def latex_table(tab: pd.DataFrame, path: Path, eps_ref: float, e_max: float) -> Path:
    eref = _num(eps_ref).replace(",", "{,}")
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Ataki na reprezentację (tor B, bez głowicy i etykiet) na tle PGD z etykietami (tor A); "
        r"1000 obrazów testowych, PGD-20 w normie $L_\infty$. $\varepsilon_{1/2}$ -- budżet, przy którym dokładność "
        r"zamrożonej głowicy liniowej spada do połowy dokładności czystej ($\cdot 255$). Dryf -- mediana "
        r"$1-\cos(\tilde z, z)$ pod atakiem Cosine-PGD, $E_{\text{top}}$ -- mediana stosunku energii w $k$ wiodących "
        r"kierunkach SVD po ataku SVD top-$k$ do energii przed atakiem; obie wielkości dla $\varepsilon = " + eref +
        r"/255$. $r_{\text{eff}}$ -- rząd efektywny z rozdziału~6.}",
        r"\label{tab:ataki-cechy}",
        r"\begin{tabular}{ll r r rrrr rr}",
        r"\toprule",
        r" & & & & \multicolumn{4}{c}{$\varepsilon_{1/2} \cdot 255$} & \multicolumn{2}{c}{$\varepsilon = " + eref +
        r"/255$} \\",
        r"\cmidrule(lr){5-8} \cmidrule(lr){9-10}",
        r"Grupa & Metoda & Czysta & $r_{\text{eff}}$ & PGD & Cosine-PGD & top-$k$ & tail-$m$ & dryf & "
        r"$E_{\text{top}}$ \\",
        r"\midrule",
    ]
    prev = None
    for _, r in tab.iterrows():
        g = MODEL_LABELS_TEX.get(r["group"], r["group"])
        if prev is not None and g != prev:
            lines.append(r"\midrule")
        cells = [_fmt(r["clean"], 1), _fmt(r.get("r_eff", np.nan), 1)]
        cells += [_fmt_half(r.get(f"{a}_eps_half", np.nan), e_max) for a in ATTACKS_B]
        cells += [_fmt(r.get("cos_drift", np.nan), 3), _fmt(r.get("top_ratio", np.nan), 2)]
        lines.append(f"{g if g != prev else ''} & {r['method']} & " + " & ".join(cells) + r" \\")
        prev = g
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def spearman_table(tab: pd.DataFrame, e_max: float) -> pd.DataFrame:
    """r_eff vs eps_1/2 of every attack: all models, ResNet-18, inside every group; + track A vs track B."""
    rows = []
    main = tab["group"].map(is_main)
    r18 = tab["arch"] == "ResNet-18"
    subsets = [("wszystkie", tab[main]), ("ResNet-18", tab[main & r18])] + \
              [(g, tab[tab["group"] == g]) for g in GROUPS] + \
              [("wszystkie + kontrola A, C", tab), ("ResNet-18 + kontrola A, C", tab[r18])]
    for a in ATTACKS_B:
        col = f"{a}_eps_half"
        if col not in tab:
            continue
        for name, d in subsets:
            y = d[col].map(lambda v: _censor_num(v, e_max))
            rows.append({"attack": a, "models": name, "n": len(d), "vs": "r_eff",
                         "spearman": round(_spearman(d.get("r_eff", pd.Series(dtype=float)), y), 3)})
            if a != "pgd" and "pgd_eps_half" in d:
                rows.append({"attack": a, "models": name, "n": len(d), "vs": "pgd_eps_half",
                             "spearman": round(_spearman(d["pgd_eps_half"].map(lambda v: _censor_num(v, e_max)), y), 3)})
    return pd.DataFrame(rows)


def checks(acc: pd.DataFrame, feat: pd.DataFrame) -> pd.DataFrame:
    """Sanity checks of track B: accuracy does not grow with eps; every attack moves ITS OWN objective."""
    rows = []
    for (m, a), d in acc.groupby(["model", "attack"]):
        s = d.sort_values("eps_255")["robust_acc"].to_numpy()
        rows.append({"model": m, "attack": a, "check": "accuracy non-increasing in eps (tol. 0.5 p.p.)",
                     "ok": bool(np.all(np.diff(s) <= 0.5))})
    piv = feat.pivot_table(index=["model", "eps_255"], columns="attack", values="cos_drift_median")
    if {"cos_pgd", "pgd"} <= set(piv.columns):
        for m, d in piv.dropna(subset=["cos_pgd", "pgd"]).groupby(level=0):
            rows.append({"model": m, "attack": "cos_pgd", "check": "drift Cosine-PGD >= drift PGD (same eps)",
                         "ok": bool((d["cos_pgd"] >= d["pgd"] - 1e-6).all())})
    for (m, a), d in feat.groupby(["model", "attack"]):
        if a == "svd_top":
            rows.append({"model": m, "attack": a, "check": "E_top ratio < 1",
                         "ok": bool((d["top_ratio_median"] < 1).all())})
        if a == "svd_tail":
            rows.append({"model": m, "attack": a, "check": "E_tail ratio > 1",
                         "ok": bool((d["tail_ratio_median"] > 1).all())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- entry point

def make_section_8_4(out_root: Path = OUT_ROOT, subset: str = "1000", eps_ref: float = 1.0,
                     r_eff: Optional[Dict[str, float]] = None):
    out_root = Path(out_root)
    fig_dir, tab_dir = out_root / "figures" / "ch8", out_root / "tables"
    acc, feat = load_track_b(out_root, subset)
    reff = r_eff_values(_order(acc), out_root)
    if r_eff is not None:
        reff["r_eff"] = reff["model"].map(r_eff)
    tab = summary_table(acc, feat, eps_ref, reff)
    e_values = sorted(acc["eps_255"].unique())
    e_min, e_max = float(e_values[0]), float(e_values[-1])
    tab_dir.mkdir(parents=True, exist_ok=True)
    tab.round(5).to_csv(tab_dir / "feature_summary.csv", index=False)
    sp = spearman_table(tab, e_max)
    sp.to_csv(tab_dir / "feature_spearman.csv", index=False)
    chk = checks(acc, feat)
    chk.to_csv(tab_dir / "feature_checks.csv", index=False)
    paths = [plot_acc_curves(acc, fig_dir), plot_metric_curves(feat, fig_dir),
             latex_table(tab, tab_dir / "tab_feature_attacks.tex", eps_ref, e_max)]
    geo = plot_geometry(tab, fig_dir, e_min, e_max)
    if geo:
        paths.append(geo)
    for p in paths:
        print(f"[PLOTS] {p}")
    bad = chk[~chk["ok"]]
    print(f"[CHECKS] {len(chk) - len(bad)}/{len(chk)} OK" + ("" if bad.empty else f"\n{bad.to_string(index=False)}"))
    return acc, feat, tab, sp, chk


if __name__ == "__main__":
    make_section_8_4()
