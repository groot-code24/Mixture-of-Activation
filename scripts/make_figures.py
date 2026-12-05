"""Report figures (static PNG; every figure has a CSV table next to it in results/qa/aggregate_<split>/).

    python scripts/make_figures.py --runs moa_s1 moa_s2 moa_s3 --split test
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from moa_causal.models import ACT_NAMES  # noqa: E402
from moa_causal.statistics.inference import SESOI  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# Reference palette (dataviz skill), validated: slots 1-3 pass (contrast WARN -> legend + markers + tables)
SEEDS = [("#257de0", "o"), ("#f47230", "s"), ("#00b894", "D")]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff", "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 9, "legend.frameon": False, "legend.fontsize": 8,
})

ORDER = [
    ("E1a_global_mean", "E1a global mean gate"), ("E1b_layer_mean", "E1b layer mean gate"),
    ("E1c_freq_weighted", "E1c frequency-weighted"), ("E1d_optimal_const", "E1d optimal constant (PE-A)"),
    ("E1e_token_table", "E1e token-ID table"), ("E3_gain_fixed", "E3 gain fixed, comp. native"),
    ("E3_comp_fixed", "E3 comp. fixed, gain native"), ("E3_swap_dominant", "E3 swap dominant"),
    ("E2_across_joint", "E2 shuffle across, joint"), ("E2_across_indep", "E2 shuffle across, indep."),
    ("E2_within_joint", "E2 shuffle within window"), ("E2_position_joint", "E2 shuffle same position"),
    ("E2_token_joint", "E2 shuffle same token, joint"), ("E2_token_indep", "E2 shuffle same token, indep."),
]


def load_summaries(runs, split):
    dfs = []
    for r in runs:
        df = pd.read_csv(ROOT / "results/qa" / r / split / "summary.csv")
        df["run"] = r
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)
    df["key"] = df.condition.str.replace(r"_s\d+$", "", regex=True)
    return df


def fig_hierarchy(df, runs, out):
    rows = []
    for key, label in ORDER:
        for r in runs:
            sub = df[(df.key == key) & (df.run == r)]
            if len(sub):
                rows.append({"label": label, "run": r, "mean": sub["mean"].mean(),
                             "lo": sub.ci_low.min(), "hi": sub.ci_high.max(), "n_perm": len(sub)})
    t = pd.DataFrame(rows)
    t.to_csv(out / "fig1_hierarchy.csv", index=False)
    labels = [l for _, l in ORDER if l in set(t.label)]
    fig, ax = plt.subplots(figsize=(7.2, 0.32 * len(labels) + 1.2))
    for i, r in enumerate(runs):
        s = t[t.run == r].set_index("label").reindex(labels)
        y = np.arange(len(labels)) + (i - 1) * 0.22
        c, m = SEEDS[i % 3]
        ax.errorbar(s["mean"], y, xerr=[s["mean"] - s.lo, s.hi - s["mean"]], fmt=m, color=c, ms=4.5,
                    elinewidth=1.2, capsize=0, label=r)
    ax.axvline(0, color=AXIS, lw=1)
    ax.axvline(SESOI, color=INK2, lw=1, ls="--")
    ax.text(SESOI, -0.9, " SESOI", color=INK2, fontsize=8, va="center")
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("ΔNLL vs native (nats/token, test); 95% window-bootstrap CI")
    ax.set_title("Gate interventions applied to all layers", loc="left", color=INK)
    ax.legend(loc="lower right", title="training seed")
    fig.tight_layout()
    fig.savefig(out / "fig1_hierarchy.png", dpi=200)
    plt.close(fig)


def fig_layers(df, runs, out):
    kinds = [("E1d", "optimal constant"), ("E2across", "shuffle across"), ("E3gain", "gain fixed"), ("E3comp", "composition fixed")]
    e4 = df[df.family == "E4"].copy()
    parts = e4.condition.str.extract(r"E4_L(\d)_(total|direct)_(\w+?)(?:_s\d+)?$")
    e4["layer"], e4["mode"], e4["kind"] = parts[0].astype(int), parts[1], parts[2]
    t = e4.groupby(["run", "kind", "mode", "layer"])["mean"].mean().reset_index()
    t.to_csv(out / "fig2_layers.csv", index=False)
    fig, axes = plt.subplots(1, len(kinds), figsize=(9, 2.6), sharey=True)
    for ax, (k, title) in zip(axes, kinds):
        for j, (mode, c, ls) in enumerate((("total", "#257de0", "-"), ("direct", "#f47230", "--"))):
            s = t[(t.kind == k) & (t["mode"] == mode)]
            piv = s.pivot(index="layer", columns="run", values="mean")
            for r in piv.columns:
                ax.plot(piv.index, piv[r], color=c, lw=0.8, alpha=0.35, marker=".", ms=3)
            ax.plot(piv.index, piv.mean(1), color=c, lw=2, ls=ls, marker="o", ms=4, label=f"{mode} effect")
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlabel("layer")
        ax.set_xticks(sorted(t.layer.unique()))
    axes[0].set_ylabel("ΔNLL (nats/token)")
    axes[0].legend(loc="upper right")
    fig.suptitle("Single-layer interventions (thin: individual seeds; thick: mean)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig2_layers.png", dpi=200)
    plt.close(fig)


def fig_dose(df, out):
    d = df[df.family == "E3dose"].copy()
    if d.empty:
        return
    p = d.condition.str.extract(r"E3dose_L(\d)_k(\d+)_d([+-][\d.]+)")
    d["layer"], d["k"], d["delta"] = p[0].astype(int), p[1].astype(int), p[2].astype(float)
    # local slope: least-squares dNLL/d(delta) through the origin over the dose grid
    sl = d.groupby(["layer", "k"]).apply(lambda g: (g.delta * g["mean"]).sum() / (g.delta ** 2).sum()).unstack()
    sl.to_csv(out / "fig3_dose_slopes.csv")
    lim = np.nanmax(np.abs(sl.values))
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    im = ax.imshow(sl.values, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "div", ["#1757ac", "#efefef", "#c8302f"]), vmin=-lim, vmax=lim, aspect="auto")
    K = len(ACT_NAMES)
    ax.set_xticks(range(2 * K), [f"{n}\n{'y' if i < K else 'z'}" for i, n in enumerate(list(ACT_NAMES) * 2)], fontsize=7)
    ax.set_yticks(range(sl.shape[0]), [f"layer {i}" for i in sl.index])
    ax.grid(False)
    ax.axvline(K - 0.5, color="#ffffff", lw=2)
    cb = fig.colorbar(im, ax=ax, fraction=0.03)
    cb.set_label("dΔNLL / dδ  (red: raising the gate hurts)", color=INK2)
    ax.set_title("Dose-response slope per gate coordinate (seed 1, 128 test windows)", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig3_dose.png", dpi=200)
    plt.close(fig)


def fig_composition(out):
    p = out / "routing_composition.csv"
    if not p.exists():
        return
    c = pd.read_csv(p).groupby(["branch", "layer", "activation"])["mean_comp"].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3), sharey=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", BLUE_RAMP)
    for ax, br in zip(axes, ("y", "z")):
        piv = c[c.branch == br].pivot(index="layer", columns="activation", values="mean_comp")[list(ACT_NAMES)]
        im = ax.imshow(piv.values, cmap=cmap, vmin=0, vmax=max(0.35, piv.values.max()), aspect="auto")
        for (i, j), v in np.ndenumerate(piv.values):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="#ffffff" if v > 0.25 else INK)
        ax.set_xticks(range(len(ACT_NAMES)), ACT_NAMES, rotation=30, fontsize=7)
        ax.set_yticks(range(piv.shape[0]), [f"layer {i}" for i in piv.index])
        ax.grid(False)
        ax.set_title(f"branch {br}: mean composition (seed mean)", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig4_composition.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    out = ROOT / "results/qa" / f"aggregate_{a.split}"
    out.mkdir(parents=True, exist_ok=True)
    df = load_summaries(a.runs, a.split)
    fig_hierarchy(df, a.runs, out)
    fig_layers(df, a.runs, out)
    fig_dose(df, out)
    fig_composition(out)
    print("figures written to", out)
