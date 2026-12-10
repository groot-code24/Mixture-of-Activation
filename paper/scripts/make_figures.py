"""Generate Figures 1-9 of paper/manuscript.md from tracked result files.

- Read-only with respect to results/: opens tracked aggregate files only (no arrays, no checkpoints, no test data).
- Writes paper/figures/figNN_*.png, paper/figures/data/figNN_*.csv (every plotted value, with its source file),
  and paper/figures/MANIFEST.json (source paths and SHA-256 of their bytes as read).
- Figures 1 and 2 are schematics: they plot no data. Their numbers come from prereg/FROZEN.json and run manifests.

Colour encoding (validated with the dataviz palette validator, light mode; all checks pass, contrast WARN relieved by
marker shapes, legends and the companion CSV/table view): training seed 1 = blue circle, seed 2 = orange square,
seed 3 = aqua triangle. The colour follows the seed in every figure.

Usage: python paper/scripts/make_figures.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
OUT = ROOT / "paper" / "figures"
DATA = OUT / "data"
RUNS = ("moa_s1", "moa_s2", "moa_s3")
SESOI = 0.005

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEED = {"moa_s1": ("#257de0", "o", "seed 1"), "moa_s2": ("#f47230", "s", "seed 2"),
        "moa_s3": ("#00b894", "^", "seed 3")}
BOX_FILL, BOX_EDGE = "#f9f9f9", "#c2c2c2"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "legend.fontsize": 8, "savefig.dpi": 300, "figure.dpi": 100,
})

SOURCES: dict[str, str] = {}
MANIFEST: dict[str, dict] = {}


def src(rel: str) -> Path:
    """Register a source file (path relative to the repo root) and return its path."""
    p = ROOT / rel
    if rel not in SOURCES:
        SOURCES[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p


def style(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.6)


def save(fig, name: str, rows: list[dict], sources: list[str], note: str):
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    if rows:
        pd.DataFrame(rows).to_csv(DATA / f"{name}.csv", index=False, lineterminator="\n")
    MANIFEST[name] = {"png": f"paper/figures/{name}.png",
                      "data": f"paper/figures/data/{name}.csv" if rows else None,
                      "sources": {s: SOURCES[s] for s in sources}, "note": note, "n_values": len(rows)}


def seed_dotplot(ax, cats, getter, rows, fig_name, xlabel, value_fmt="{:.3f}", label_values=True):
    """Dot plot: one row per category, three seeds offset vertically, 95% CI whiskers."""
    offs = {"moa_s1": -0.22, "moa_s2": 0.0, "moa_s3": 0.22}
    for i, (cat, label) in enumerate(cats):
        for run in RUNS:
            m, lo, hi, source = getter(cat, run)
            c, mk, lab = SEED[run]
            y = i + offs[run]
            ax.plot([lo, hi], [y, y], color=c, linewidth=1.4, solid_capstyle="round", zorder=2)
            ax.plot(m, y, marker=mk, color=c, markersize=5.5, markeredgecolor="white", markeredgewidth=0.8,
                    linestyle="none", zorder=3, label=lab if i == 0 else None)
            if label_values:
                ax.annotate(value_fmt.format(m), (hi, y), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=6.5, color=INK2)
            rows.append({"figure": fig_name, "category": cat, "run": run, "mean": m, "ci_low": lo, "ci_high": hi,
                         "source": source})
    ax.set_yticks(range(len(cats)), [lab for _, lab in cats])
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    style(ax, "x")


# --------------------------------------------------------------------------------------------- schematic helpers
def box(ax, x, y, w, h, text, fs=7.5, weight="normal", fill=BOX_FILL, edge=BOX_EDGE, color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012", facecolor=fill,
                                edgecolor=edge, linewidth=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight=weight, color=color,
            linespacing=1.35)


def arrow(ax, p, q, color=INK2, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, color=color, linewidth=0.9,
                                 linestyle=ls, shrinkA=0, shrinkB=0))


# --------------------------------------------------------------------------------------------- Figure 1
def fig01():
    frozen = json.loads(src("prereg/FROZEN.json").read_text())
    pea = json.loads(src("results/qa/aggregate_test/primary.json").read_text())
    fam = json.loads(src("results/qa/aggregate_test/exploratory_family.json").read_text())
    man = json.loads(src("results/runs/moa_s1/manifest.json").read_text())
    sp = frozen["splits"]
    nwin = pea["per_seed"][0]["n_windows"]
    steps = man["total_steps"]
    tok = man["config"]["total_tokens"]

    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    ax.set_xlim(-0.005, 1.005), ax.set_ylim(0, 1), ax.axis("off")
    W, X = 0.2, (0.0, 0.26, 0.52, 0.78)
    for x, h in zip(X, ("1  Data splits", "2  Training", "3  Gate interventions", "4  Evaluation on test")):
        ax.text(x, 0.985, h, fontsize=8.5, fontweight="bold", color=INK, va="top")
    ax.text(X[2], 0.935, "weights frozen; constants and tables\nfrom the calibration split", fontsize=6.4,
            color=INK2, style="italic", va="top")
    ax.text(X[3], 0.935, f"{nwin:,} windows per model; the window\nis the unit of analysis", fontsize=6.4,
            color=INK2, style="italic", va="top")
    # column 1: splits (pinned dataset revision)
    for t_, y in ((f"train\n{sp['train']['articles']:,} articles\n{sp['train']['tokens'] / 1e6:.1f}M tokens", 0.70),
                  (f"calibration (train articles\nheld out; never trained on)\n{sp['calibration']['tokens'] / 1e6:.2f}M tokens",
                   0.52),
                  (f"dev (official validation)\n{sp['dev']['tokens']:,} tokens\nused for LR and λ selection", 0.34),
                  (f"test (official test)\n{sp['test']['tokens']:,} tokens", 0.16)):
        box(ax, X[0], y, W, 0.13, t_, fs=6.6)
    # lane A: Q-A
    box(ax, X[1], 0.40, W, 0.40, f"Q-A: bi-MoA\nseeds 1, 2, 3\n\n{tok / 1e6:.0f}M tokens\n{steps:,} steps each",
        fs=7.2, weight="bold")
    ys3 = (0.74, 0.61, 0.48, 0.35)
    for t_, y in zip(("E1  constant gates (E1d fitted:\nPE-A) and token table (E1e)",
                      "E2  gate shuffling (across,\nwithin, position, token)",
                      "E3  fix gain or composition;\nswap; dose",
                      "E4  one layer at a time\n(total and direct effects)"), ys3):
        box(ax, X[2], y, W, 0.11, t_, fs=6.5)
    ys4 = (0.71, 0.55, 0.39)
    for t_, y in zip(("PE-A (confirmatory)\nHolm across 3 seeds", "S1–S3 (secondary)\nHolm within each seed",
                      "exploratory: one BH family\n" + f"{fam['n_tests']} tests"), ys4):
        box(ax, X[3], y, W, 0.12, t_, fs=6.6)
    for y in ys3:
        arrow(ax, (X[1] + W, 0.60), (X[2], y + 0.055))
        ax.plot([X[2] + W, 0.755], [y + 0.055] * 2, color=INK2, linewidth=0.9)
    ax.plot([0.755, 0.755], [ys3[-1] + 0.055, ys3[0] + 0.055], color=INK2, linewidth=0.9)
    for y in ys4:
        arrow(ax, (0.755, y + 0.06), (X[3], y + 0.06))
    # lane B: Q-B pilot and D7
    box(ax, X[1], 0.17, W, 0.12, "Q-B pilot (seed 1)\nla, swiglu, gain, comp\nsame data, steps and LR", fs=6.5)
    box(ax, X[1], 0.025, W, 0.12, "D7 (exploratory, post hoc)\nswiglu seeds 2 and 3", fs=6.5)
    box(ax, X[2], 0.10, W, 0.11, "no gate intervention:\nnative test NLL per model", fs=6.5)
    box(ax, X[3], 0.10, W, 0.11, "Q-B and D7: NLL differences\nwith intervals; no test", fs=6.5)
    arrow(ax, (X[1] + W, 0.23), (X[2], 0.17), ls="--")
    arrow(ax, (X[1] + W, 0.085), (X[2], 0.13), ls="--")
    arrow(ax, (X[2] + W, 0.155), (X[3], 0.155), ls="--")
    # train -> all training runs (bus)
    ax.plot([X[0] + W, 0.23], [0.765, 0.765], color=INK2, linewidth=0.9)
    ax.plot([0.23, 0.23], [0.085, 0.765], color=INK2, linewidth=0.9)
    for y in (0.60, 0.225, 0.085):
        arrow(ax, (0.23, y), (X[1], y))
    ax.plot([0.245, 1.0], [0.315, 0.315], color=AXIS, linewidth=0.6, linestyle=(0, (2, 2)))
    ax.text(1.0, 0.322, "Q-A (solid arrows)", fontsize=6.3, color=INK2, ha="right", va="bottom")
    ax.text(1.0, 0.308, "Q-B pilot and D7 (dashed arrows)", fontsize=6.3, color=INK2, ha="right", va="top")
    save(fig, "fig01_design", [], ["prereg/FROZEN.json", "results/qa/aggregate_test/primary.json",
                                   "results/qa/aggregate_test/exploratory_family.json",
                                   "results/runs/moa_s1/manifest.json"],
         "Schematic; no data plotted. Split sizes, windows, steps, tokens and test count read from the sources.")


# --------------------------------------------------------------------------------------------- Figure 2
def fig02():
    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    ax.set_xlim(-0.005, 1.005), ax.set_ylim(-0.04, 1), ax.axis("off")
    box(ax, 0.0, 0.42, 0.12, 0.16, "a = RMSNorm(h)\n(FFN input)", fs=7)
    box(ax, 0.17, 0.72, 0.07, 0.13, "W₁", fs=8)
    box(ax, 0.17, 0.15, 0.07, 0.13, "W₂", fs=8)
    box(ax, 0.29, 0.69, 0.29, 0.19, "Σₖ ρₖ(a) φₖ(y)\nφ₁…φ₆: GELU, SiLU, ReLU²,\nLeakyReLU (0.01), tanh, ReLU", fs=6.6)
    box(ax, 0.29, 0.12, 0.29, 0.19, "Σₖ πₖ(a) φₖ(z)\n(the same six activations)", fs=6.6)
    box(ax, 0.17, 0.42, 0.41, 0.16, "gates per token: ρₖ(a) = σ(vₖᵀa), πₖ(a) = σ(uₖᵀa)\n"
        "12 scalars per layer (6 per branch), shared across\nhidden channels; no bias, no weight decay", fs=6.4,
        fill="#eef5fd", edge="#84b9f3")
    box(ax, 0.63, 0.43, 0.06, 0.14, "⊙", fs=12)
    box(ax, 0.73, 0.43, 0.07, 0.14, "W₃", fs=8)
    box(ax, 0.85, 0.43, 0.13, 0.14, "FFN(a)", fs=7.2, weight="bold")
    arrow(ax, (0.12, 0.54), (0.17, 0.785))
    arrow(ax, (0.12, 0.46), (0.17, 0.215))
    arrow(ax, (0.24, 0.785), (0.29, 0.785)), ax.text(0.265, 0.80, "y", fontsize=7, color=INK2, ha="center")
    arrow(ax, (0.24, 0.215), (0.29, 0.215)), ax.text(0.265, 0.23, "z", fontsize=7, color=INK2, ha="center")
    arrow(ax, (0.145, 0.50), (0.17, 0.50))
    arrow(ax, (0.50, 0.58), (0.50, 0.69), color="#84b9f3")
    arrow(ax, (0.50, 0.42), (0.50, 0.31), color="#84b9f3")
    arrow(ax, (0.58, 0.785), (0.66, 0.57))
    arrow(ax, (0.58, 0.215), (0.66, 0.43))
    arrow(ax, (0.69, 0.50), (0.73, 0.50))
    arrow(ax, (0.80, 0.50), (0.85, 0.50))
    ax.text(0.64, 0.97, "Gain / composition decomposition (per branch)", fontsize=7.6, fontweight="bold", va="top")
    ax.text(0.64, 0.90, "gain s = Σₖ gₖ;  composition p = g / s\n"
            "g = s · p exactly, so either part can be fixed:\n"
            "E3-gain fixes s at the calibration mean (keeps p);\n"
            "E3-comp fixes p at the calibration mean (keeps s).", fontsize=6.6, color=INK2, va="top",
            linespacing=1.4)
    ax.text(0.0, -0.03, "y = W₁a and z = W₂a have d_ff = 512 entries; model width d = 192. "
            "Gates are computed from the FFN input a.", fontsize=6.4, color=INK2)
    save(fig, "fig02_moa_ffn", [], [], "Schematic of manuscript §5.2; no data.")


# --------------------------------------------------------------------------------------------- Figure 3
def fig03():
    rel = "results/qa/aggregate_test/primary.json"
    pe = {r["run"]: r for r in json.loads(src(rel).read_text())["per_seed"]}
    fig, ax = plt.subplots(figsize=(6.4, 2.2))
    rows = []
    seed_dotplot(ax, [("PE-A", "")], lambda c, r: (pe[r]["mean"], pe[r]["ci_low"], pe[r]["ci_high"], rel),
                 rows, "fig03_pea", "ΔNLL = NLL(fitted constant gates) − NLL(native gates), nats/token",
                 value_fmt="{:.5f}")
    ax.set_yticks([])
    ax.axvline(0, color=AXIS, linewidth=0.8)
    ax.axvline(SESOI, color=INK2, linewidth=0.8, linestyle=(0, (3, 2)))
    ax.text(SESOI, 0.42, " SESOI 0.005", fontsize=7, color=INK2, va="center")
    ax.set_xlim(-0.005, 0.2)
    ax.set_ylim(0.45, -0.45)
    ax.legend(loc="upper right", ncol=3, handletextpad=0.3)
    ax.set_title("PE-A on test, by training seed (95% window-cluster CI; n = 1,256 windows each)")
    save(fig, "fig03_pea", rows, [rel], "Means and window-cluster 95% CIs exactly as in primary.json.")


# --------------------------------------------------------------------------------------------- Figure 4
def fig04():
    rels = {r: f"results/qa/{r}/test/summary.csv" for r in RUNS}
    summ = {r: pd.read_csv(src(rels[r])).set_index("condition") for r in RUNS}
    cats = [("E1a_global_mean", "E1a global mean"), ("E1b_layer_mean", "E1b per-layer mean"),
            ("E1c_freq_weighted", "E1c frequency-weighted"), ("E1d_optimal_const", "E1d fitted (PE-A)"),
            ("E1e_token_table", "E1e token table (S1)")]
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    rows = []
    seed_dotplot(ax, cats, lambda c, r: (summ[r].loc[c, "mean"], summ[r].loc[c, "ci_low"],
                                         summ[r].loc[c, "ci_high"], rels[r]), rows, "fig04_static_gates",
                 "ΔNLL vs native gates, nats/token (95% window-cluster CI)")
    ax.axvline(0, color=AXIS, linewidth=0.8)
    ax.set_xlim(0, 0.36)
    ax.legend(loc="lower right", ncol=3, handletextpad=0.3)
    ax.set_title("Replacing native gates with constants or a token table (test)")
    save(fig, "fig04_static_gates", rows, list(rels.values()),
         "E1a-E1d exploratory except E1d (= PE-A, confirmatory); E1e = S1 (secondary).")


# --------------------------------------------------------------------------------------------- Figure 5
def fig05():
    rq, rs = "results/qa/aggregate_test/exploratory_qa.csv", "results/qa/aggregate_test/secondary.csv"
    eqa = pd.read_csv(src(rq)).set_index(["run", "test"])
    sec = pd.read_csv(src(rs)).set_index(["run", "test"])
    cats = [("E2_across_indep_avg5", "across, indep"), ("E2_across_joint_avg5", "across, joint"),
            ("E2_position_indep_avg5", "position, indep"), ("E2_position_joint_avg5", "position, joint"),
            ("E2_within_indep_avg5", "within window, indep"), ("E2_within_joint_avg5", "within window, joint"),
            ("E2_token_indep_avg5", "token-matched, indep"),
            ("S3_token_matched_shuffle_dNLL_avg5", "token-matched, joint (S3)")]

    def get(c, r):
        if c.startswith("S3"):
            row = sec.loc[(r, c)]
            return row["mean"], row["ci_low"], row["ci_high"], rs
        row = eqa.loc[(r, c)]
        return row["mean"], row["ci_low"], row["ci_high"], rq

    fig, ax = plt.subplots(figsize=(6.6, 3.7))
    rows = []
    seed_dotplot(ax, cats, get, rows, "fig05_shuffling", "ΔNLL vs native gates, nats/token (95% window-cluster CI)")
    ax.axvline(0, color=AXIS, linewidth=0.8)
    ax.set_xlim(0, 0.45)
    ax.legend(loc="lower right", ncol=3, handletextpad=0.3)
    ax.set_title("Permuting native gates among positions (test; average of 5 permutation seeds, D2)")
    save(fig, "fig05_shuffling", rows, [rq, rs],
         "Exploratory except the token-matched joint shuffle (S3, secondary). joint = one permutation for all "
         "layers; indep = each layer separately.")


# --------------------------------------------------------------------------------------------- Figure 6
def fig06():
    rels = {r: f"results/qa/{r}/test/summary.csv" for r in RUNS}
    summ = {r: pd.read_csv(src(rels[r])).set_index("condition") for r in RUNS}
    re_ = "results/qa/aggregate_test/exploratory_all.csv"
    e4 = pd.read_csv(src(re_))
    e4 = e4[e4.analysis == "E4_effect"].set_index(["run", "test"])
    fig = plt.figure(figsize=(7.0, 5.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.25], hspace=0.85, wspace=0.12)
    ax = fig.add_subplot(gs[0, :])
    rows = []
    cats = [("E3_gain_fixed", "E3-gain: fix gain, keep composition"),
            ("E3_comp_fixed", "E3-comp: fix composition, keep gain"),
            ("E1d_optimal_const", "E1d fitted constants (PE-A)")]
    seed_dotplot(ax, cats, lambda c, r: (summ[r].loc[c, "mean"], summ[r].loc[c, "ci_low"],
                                         summ[r].loc[c, "ci_high"], rels[r]), rows, "fig06_gain_comp",
                 "ΔNLL vs native gates, all layers, nats/token")
    ax.set_xlim(0, 0.32)
    ax.legend(loc="center right", ncol=3, handletextpad=0.3)
    ax.set_title("A  Whole model (test)")
    axes_b = []
    shared = None
    for j, (cond, lab) in enumerate((("E1d", "E1d per-layer fit"), ("E3gain", "E3-gain"), ("E3comp", "E3-comp"))):
        a = fig.add_subplot(gs[1, j], sharey=shared)
        shared = shared or a
        for run in RUNS:
            c, mk, sl = SEED[run]
            v = [e4.loc[(run, f"E4_L{l}_total_{cond}")] for l in range(4)]
            a.errorbar(range(4), [x["mean"] for x in v],
                       yerr=[[x["mean"] - x["ci_low"] for x in v], [x["ci_high"] - x["mean"] for x in v]],
                       color=c, marker=mk, markersize=5, markeredgecolor="white", markeredgewidth=0.7,
                       linewidth=1.3, elinewidth=1.0, capsize=0, label=sl)
            for l, x in enumerate(v):
                rows.append({"figure": "fig06_gain_comp", "category": f"E4_L{l}_total_{cond}", "run": run,
                             "mean": x["mean"], "ci_low": x["ci_low"], "ci_high": x["ci_high"], "source": re_})
        a.set_xticks(range(4), ["L0", "L1", "L2", "L3"])
        a.set_title(lab, fontsize=8.5, fontweight="normal")
        axes_b.append(a)
        style(a, "y")
        if j == 0:
            a.set_ylabel("ΔNLL, nats/token")
        else:
            plt.setp(a.get_yticklabels(), visible=False)
    pos = axes_b[0].get_position()
    fig.text(pos.x0, pos.y1 + 0.055, "B  One layer intervened, the others native (E4 total effect; exploratory)",
             fontsize=10, fontweight="bold")
    save(fig, "fig06_gain_comp", rows, list(rels.values()) + [re_],
         "Panel A: E3-gain and E3-comp means (S2 = their paired difference, secondary). Panel B: exploratory E4.")


# --------------------------------------------------------------------------------------------- Figure 7
def fig07():
    rel = "results/phase6_stage3/out/d1_independent.csv"
    d1 = pd.read_csv(src(rel)).set_index(["run", "condition"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.35})
    rows = []
    for i, run in enumerate(RUNS):
        r = d1.loc[(run, "E1d_optimal_const")]
        c, mk, lab = SEED[run]
        for dy, kind, fill in ((-0.15, "all", c), (0.15, "clean", "white")):
            m, lo, hi = r[f"mean_{kind}"], r[f"ci_low_{kind}"], r[f"ci_high_{kind}"]
            a1.plot([lo, hi], [i + dy, i + dy], color=c, linewidth=1.4)
            a1.plot(m, i + dy, marker=mk, color=c, markerfacecolor=fill, markersize=5.5, linestyle="none",
                    markeredgewidth=1.1)
            rows.append({"figure": "fig07_d1", "category": f"PE-A {kind} tokens", "run": run, "mean": m,
                         "ci_low": lo, "ci_high": hi, "source": rel})
        m, lo, hi = r["diff_clean_minus_all"], r["diff_ci_low"], r["diff_ci_high"]
        a2.plot([lo, hi], [i, i], color=c, linewidth=1.4)
        a2.plot(m, i, marker=mk, color=c, markersize=5.5, markeredgecolor="white", linestyle="none")
        rows.append({"figure": "fig07_d1", "category": "clean minus all", "run": run, "mean": m, "ci_low": lo,
                     "ci_high": hi, "source": rel})
    for a in (a1, a2):
        a.set_yticks(range(3), [SEED[r][2] for r in RUNS])
        a.invert_yaxis()
        style(a, "x")
    a1.set_xlabel("PE-A, nats/token (95% CI)")
    a1.set_title("A  All vs clean test tokens")
    a1.plot([], [], marker="o", color=INK2, linestyle="none", label="all tokens")
    a1.plot([], [], marker="o", color=INK2, markerfacecolor="white", linestyle="none", label="clean tokens")
    a1.legend(loc="lower right")
    a2.axvspan(-SESOI, SESOI, color="#efefef", zorder=0)
    a2.axvline(0, color=AXIS, linewidth=0.8)
    a2.text(0, -0.45, "shaded: ±SESOI", fontsize=6.8, color=INK2, ha="center", va="bottom")
    a2.set_xlim(-0.006, 0.006)
    a2.set_ylim(2.4, -0.6)
    a1.set_ylim(2.4, -0.6)
    a2.set_xticks([-0.005, 0, 0.005], ["−0.005", "0", "0.005"])
    a2.set_xlabel("clean − all, nats/token (95% CI)")
    a2.set_title("B  Change from excluding overlap")
    save(fig, "fig07_d1", rows, [rel],
         "D1 exploratory robustness. Clean = test targets whose preceding 13-gram does not occur in train "
         "(22,102 of 321,536 targets excluded). Values from the Stage 3 recomputation (as manuscript Table 7).")


# --------------------------------------------------------------------------------------------- Figure 8
def fig08():
    rp, rr = "results/qb/pilot_losses.csv", "results/qb_swiglu_rep/rep_losses_devtest.csv"
    pilot = pd.read_csv(src(rp))
    rep = pd.read_csv(src(rr))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.45})
    rows = []
    arms = ["la_s1", "comp_s1", "gain_s1", "swiglu_s1"]
    t = pilot[pilot.split == "test"].set_index("arm")
    c, mk, _ = SEED["moa_s1"]
    for i, arm in enumerate(arms):
        r = t.loc[arm]
        a1.plot([r.ci95_window_low, r.ci95_window_high], [i, i], color=c, linewidth=1.4)
        a1.plot(r.diff_vs_moa, i, marker=mk, color=c, markersize=5.5, markeredgecolor="white", linestyle="none")
        a1.annotate(f"{r.diff_vs_moa:+.4f}".replace("-", "−"), (max(r.ci95_window_high, r.diff_vs_moa), i),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=6.5, color=INK2)
        rows.append({"figure": "fig08_qb", "category": f"Q-B test {arm} − moa_s1", "run": arm,
                     "mean": r.diff_vs_moa, "ci_low": r.ci95_window_low, "ci_high": r.ci95_window_high,
                     "source": rp})
    a1.set_yticks(range(len(arms)), [a.split("_")[0] for a in arms])
    a1.invert_yaxis()
    a1.axvline(0, color=AXIS, linewidth=0.8)
    a1.set_xlim(-0.1, 0.07)
    a1.set_xlabel("test NLL(arm) − NLL(moa_s1), nats/token")
    a1.set_title("A  Q-B pilot, seed 1 (descriptive)")
    style(a1, "x")
    for i, k in enumerate((1, 2, 3)):
        run = f"moa_s{k}"
        c, mk, lab = SEED[run]
        for dy, split, fill in ((-0.15, "test", c), (0.15, "dev", "white")):
            df = pilot if k == 1 else rep
            r = df[(df.split == split) & (df.arm == f"swiglu_s{k}")].iloc[0]
            a2.plot([r.ci95_window_low, r.ci95_window_high], [i + dy, i + dy], color=c, linewidth=1.4)
            a2.plot(r.diff_vs_moa, i + dy, marker=mk, color=c, markerfacecolor=fill, markersize=5.5,
                    markeredgewidth=1.1, linestyle="none")
            rows.append({"figure": "fig08_qb", "category": f"D7 {split} swiglu_s{k} − moa_s{k}", "run": run,
                         "mean": r.diff_vs_moa, "ci_low": r.ci95_window_low, "ci_high": r.ci95_window_high,
                         "source": rp if k == 1 else rr})
    a2.plot([], [], marker="o", color=INK2, linestyle="none", label="test")
    a2.plot([], [], marker="o", color=INK2, markerfacecolor="white", linestyle="none", label="dev")
    a2.legend(loc="lower right")
    a2.set_yticks(range(3), ["seed 1", "seed 2", "seed 3"])
    a2.invert_yaxis()
    a2.axvline(0, color=AXIS, linewidth=0.8)
    a2.set_xlim(-0.1, 0.01)
    a2.set_xlabel("NLL(swiglu_sₖ) − NLL(moa_sₖ), nats/token")
    a2.set_title("B  D7 paired seeds (exploratory, post hoc)")
    style(a2, "x")
    fig.text(0.0, -0.06, "95% window-cluster intervals: evaluation-window uncertainty for fixed trained models, "
             "not training-seed uncertainty. Seed 1 in B is the Q-B pilot value.", fontsize=6.8, color=INK2)
    save(fig, "fig08_qb", rows, [rp, rr], "Q-B pilot (descriptive) and D7 (exploratory, post hoc).")


# --------------------------------------------------------------------------------------------- Figure 9
def fig09():
    rr, re5 = "results/qa/aggregate_test/routing_descriptives.csv", "results/qa/aggregate_test/e5_categories.csv"
    rout = pd.read_csv(src(rr))
    e5 = pd.read_csv(src(re5))
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.2), gridspec_kw={"hspace": 0.6, "wspace": 0.38})
    rows = []
    panels = [("r2_token_table", "A  Token table: R² of gates", (0, 1.02)),
              ("gain_cv", "B  Gain: coefficient of variation", (0, 0.8)),
              ("comp_entropy_mean", "C  Composition entropy / maximum", (0.5, 1.0))]
    for a, (col, title, ylim) in zip(axs.flat[:3], panels):
        for run in RUNS:
            c, mk, lab = SEED[run]
            for br, ls in (("y", "-"), ("z", "--")):
                d = rout[(rout.run == run) & (rout.branch == br)].sort_values("layer")
                a.plot(d.layer, d[col], color=c, marker=mk, linestyle=ls, linewidth=1.3, markersize=4.5,
                       markeredgecolor="white", markeredgewidth=0.6)
                rows += [{"figure": "fig09_routing", "category": f"{col} L{int(l)} branch {br}", "run": run,
                          "mean": v, "ci_low": None, "ci_high": None, "source": rr} for l, v in zip(d.layer, d[col])]
        a.set_xticks(range(4), ["L0", "L1", "L2", "L3"])
        a.set_ylim(*ylim)
        a.set_title(title, fontsize=8.8)
        style(a, "y")
    a = axs.flat[3]
    qs = [f"freq_q{i}" for i in range(1, 6)]
    for run in RUNS:
        c, mk, lab = SEED[run]
        d = e5[(e5.run == run) & (e5.condition == "E1d_optimal_const")].set_index("category").loc[qs]
        a.plot(range(5), d.raw_mean_in, color=c, marker=mk, linewidth=1.3, markersize=4.5, markeredgecolor="white",
               markeredgewidth=0.6, label=lab)
        rows += [{"figure": "fig09_routing", "category": f"E5 raw mean ΔNLL(E1d) {q}", "run": run, "mean": v,
                  "ci_low": None, "ci_high": None, "source": re5} for q, v in zip(qs, d.raw_mean_in)]
    a.set_xticks(range(5), ["q1\n(most\nfrequent)", "q2", "q3", "q4", "q5\n(least\nfrequent)"])
    a.set_ylabel("nats/token")
    a.set_title("D  Raw ΔNLL(E1d) by frequency quintile", fontsize=8.8)
    style(a, "y")
    handles = [plt.Line2D([], [], color=SEED[r][0], marker=SEED[r][1], label=SEED[r][2]) for r in RUNS]
    handles += [plt.Line2D([], [], color=INK2, linestyle="-", label="branch y"),
                plt.Line2D([], [], color=INK2, linestyle="--", label="branch z")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.03))
    fig.text(0.0, -0.08, "Test split, descriptive statistics with no test. Panel D: raw means within each quintile "
             "(not adjusted; exploratory E5; quintile boundaries are boundary-sensitive, §11.5).", fontsize=6.8,
             color=INK2)
    save(fig, "fig09_routing", rows, [rr, re5], "Descriptive; no inference.")


def main() -> int:
    for fn in (fig01, fig02, fig03, fig04, fig05, fig06, fig07, fig08, fig09):
        fn()
    (OUT / "MANIFEST.json").write_text(json.dumps({"generator": "paper/scripts/make_figures.py",
                                                   "figures": MANIFEST}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(MANIFEST)} figures to {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
