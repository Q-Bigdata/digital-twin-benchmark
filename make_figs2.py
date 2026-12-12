# -*- coding: utf-8 -*-
"""Generate six main and five supplementary figures in PDF and PNG format.

Use run_figures.py to load the data and compute the tables before plotting.
The EDFig prefix identifies supplementary figures in the archived files."""

import os, json
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from scipy import stats

try:
    apply_figure_style
except NameError:

    def apply_figure_style(sizes=(8, 7, 6)):
        mpl.rcParams.update(
            {
                "font.size": sizes[0],
                "axes.titlesize": sizes[0],
                "axes.labelsize": sizes[0],
                "legend.fontsize": sizes[1],
                "xtick.labelsize": sizes[2],
                "ytick.labelsize": sizes[2],
                "axes.spines.top": False,
                "axes.spines.right": False,
            }
        )

    def panel_letter(ax, letter, case="lower"):
        ax.text(
            -0.12,
            1.06,
            letter,
            transform=ax.transAxes,
            fontsize=10,
            fontweight="bold",
            va="bottom",
            ha="right",
        )


os.makedirs("figs2", exist_ok=True)
apply_figure_style(sizes=(7, 6, 6))
mpl.rcParams.update(
    {"pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 300, "font.family": "DejaVu Sans"}
)
COL = {
    "Human": "#000000",
    "Published clones": "#8c6d31",
    "Structural MNL": "#1f77b4",
    "Gradient boosting": "#ff7f0e",
    "GRU clone (val-NLL select)": "#6a3d9a",
    "GRU clone (paper-rule select)": "#b39ddb",
    "GRU clone (last ckpt)": "#9e9ac8",
    "Markov (offer-blind)": "#7f7f7f",
    "Null (marginal)": "#c7c7c7",
    "GRU clone (offer-shuffled control)": "#a6761d",
    "GRU clone (offer- and pool-masked)": "#e7298a",
    "Ensemble pessimistic (min)": "#17becf",
    "Ensemble mean": "#9edae5",
}
SHORT = {
    "Structural MNL": "Structural (MNL)",
    "Gradient boosting": "Gradient boosting",
    "GRU clone (val-NLL select)": "GRU clone",
    "GRU clone (paper-rule select)": "GRU clone (prior sel.)",
    "Markov (offer-blind)": "Offer-blind Markov",
    "Null (marginal)": "Marginal null",
    "GRU clone (offer-shuffled control)": "Offer-shuffled clone",
    "GRU clone (offer- and pool-masked)": "Offer/pool-masked clone",
    "Published clones": "Published clones",
    "Ensemble pessimistic (min)": "Pessimistic ensemble",
    "GRU clone (last ckpt)": "GRU clone (last ckpt)",
}
MLAB = {
    "Equal": "Equal",
    "Mixed": "Mixed",
    "Prop": "Proportional",
    "Interp": "Interpolating",
    "M1": "RL agent M1",
    "M2": "RL agent M2",
}
R2 = json.load(open("analysis2/rev_numbers.json"))
R3 = json.load(open("analysis2/rev_numbers_remote.json"))
ALARM = "#d62728"


def cell_label(c):
    p = c.split(":")
    s = f"{p[0]} {MLAB[p[1]]}"
    return s + (f", game {p[2][1]}" if len(p) == 3 else "")


def hum_ci(c):
    x = H[H.cellid == c].surplus.values
    m = x.mean()
    se = x.std(ddof=1) / np.sqrt(len(x))
    return m, 1.96 * se, len(x)


def save(fig, name):
    fig.savefig(f"figs2/{name}.pdf")
    fig.savefig(f"figs2/{name}.png", dpi=300)
    r = fig.canvas.get_renderer()
    texts = [
        (t, t.get_window_extent(r))
        for t in fig.findobj(mpl.text.Text)
        if t.get_text().strip() and t.get_visible()
    ]
    return [
        (a.get_text()[:25], b.get_text()[:25])
        for i, (a, ba) in enumerate(texts)
        for b, bb in texts[i + 1 :]
        if ba.overlaps(bb)
    ]


OV = {}
# Fig 1: staged record, regimes and information boundaries
fig = plt.figure(figsize=(7.2, 3.9))
ax = fig.add_axes([0.01, 0.01, 0.98, 0.95])
ax.set_xlim(0, 100)
ax.set_ylim(-6, 50)
ax.axis("off")
stages = [
    ("Pre-E1 (not public)", ["random allocator", "w-sweep", "early agent"], "537 games", 2),
    ("E1", ["Equal", "Mixed", "Proportional", "RL agent M1"], "4 × 40 groups", 22),
    ("E2 (+ explanations)", ["Proportional", "Interpolating", "RL agent M1"], "3 × 40 groups", 42),
    ("E3 (+ explanations)", ["Interpolating", "RL agent M2"], "2 × 80 groups", 62),
    ("E4 (3 games each)", ["Proportional+", "RL agent M2"], "2 × 40 groups × 3", 81),
]
for lab, ms, n, x in stages:
    grey = lab.startswith("Pre")
    ax.add_patch(
        FancyBboxPatch(
            (x, 23),
            17,
            19,
            boxstyle="round,pad=0.3",
            fc="#f0f0f0" if grey else "#ffffff",
            ec="#999999" if grey else "#333333",
            lw=0.8,
        )
    )
    ax.text(x + 8.5, 40, lab, ha="center", va="center", fontsize=6.5, fontweight="bold")
    for j, m in enumerate(ms):
        ax.text(
            x + 8.5,
            36.3 - j * 3.2,
            m,
            ha="center",
            va="center",
            fontsize=6,
            color="#555555" if grey else "#000000",
        )
    ax.text(x + 8.5, 24.5, n, ha="center", va="center", fontsize=6, color="#555555")
ax.text(
    30.5,
    44.2,
    "M1′ also tested; not in release",
    ha="center",
    va="center",
    fontsize=5.2,
    color="#777777",
    style="italic",
)
ax.add_patch(
    FancyArrowPatch(
        (2, 46.5), (98, 46.5), arrowstyle="-|>", mutation_scale=8, color="#333333", lw=0.8
    )
)
ax.text(
    50,
    48.3,
    "order of data collection; each stage was chosen with the simulators available at the time",
    ha="center",
    fontsize=6,
)
# regimes: solid = training data, dashed = forecast targets
reg = [
    ("T1: trained on E1", 22, 39, 19.0, "#6a3d9a"),
    ("T2: trained on E1–E2", 22, 59, 15.0, "#6a3d9a"),
    ("T3: trained on E1–E3", 22, 79, 11.0, "#6a3d9a"),
    ("Published BC1: trained on pre-E1 games only", 2, 19.5, 7.0, "#8c6d31"),
]
for lab, x0, x1, y, col in reg:
    ax.plot([x0 + 1, x1], [y, y], color=col, lw=2.2, solid_capstyle="butt")
    tgt_end = 59.5 if lab.startswith("Published") else 99
    ax.add_patch(
        FancyArrowPatch(
            (x1 + 0.5 if lab.startswith("Published") else x1, y),
            (tgt_end, y),
            arrowstyle="-|>",
            mutation_scale=7,
            color=col,
            lw=0.9,
            ls=(0, (3, 2)),
        )
    )
    ax.text(x0 + 1, y + 0.9, lab, fontsize=6, color=col, va="bottom")
# information boundary of the mechanism surrogates
ax.add_patch(Rectangle((22, -1.6), 76.5, 4.8, fc="#fdeee6", ec="#c05a1e", lw=0.6, ls=(0, (2, 1.5))))
ax.text(
    23,
    0.8,
    "Information boundary: the RL-mechanism surrogates were fitted to logged allocations (never to human returns); M1 epochs were\n"
    "chosen on E2 and M2 epochs on E4, then refitted on all records. Stage-restricted surrogates change forecasts by at most 1.9%.",
    fontsize=5.5,
    va="center",
    color="#7a3510",
)
ax.text(
    99,
    4.6,
    "solid: training data   dashed: held-out forecast targets",
    fontsize=5.8,
    ha="right",
    va="center",
    color="#333333",
)
OV["Fig1"] = save(fig, "Fig1_design")
plt.close(fig)

# Fig 2: forecasts and ranking variants
tcells = sorted(latest, key=lambda c: (c[:2], c))
show = ["Structural MNL", "Gradient boosting", "GRU clone (val-NLL select)", "Markov (offer-blind)"]
fig, axs = plt.subplots(
    1, 2, figsize=(7.2, 3.9), gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.6)
)
ax = axs[0]
ypos = np.arange(len(tcells))[::-1]
for y, c in zip(ypos, tcells):
    m, ci, n = hum_ci(c)
    ax.errorbar(m, y, xerr=ci, fmt="s", color="k", ms=3.5, lw=1, capsize=0, zorder=5)
    for k, mod in enumerate(show):
        v = FC[(FC.regime == latest[c]) & (FC.model == mod) & (FC.cell == c)].pred_surplus.iloc[0]
        ax.plot(v, y + (k - 1.5) * 0.14, "o", color=COL[mod], ms=3.2, mec="none", zorder=4)
    pb = PB[PB.cell == c]
    if len(pb):
        ax.plot(
            pb.pred_surplus.iloc[0],
            y,
            "D",
            color=COL["Published clones"],
            ms=3.4,
            mec="white",
            mew=0.4,
            zorder=6,
        )
ax.set_yticks(ypos)
ax.set_yticklabels([cell_label(c) for c in tcells])
ax.set_xlabel("Group surplus per game (coins)")
ax.set_title("Held-out forecasts against human outcomes", loc="left")
hand = [
    plt.Line2D([], [], marker="s", color="k", ls="", ms=3.5, label="Humans (mean, 95% CI)"),
    plt.Line2D(
        [], [], marker="D", color=COL["Published clones"], ls="", ms=3.4, label="Published clones"
    ),
] + [plt.Line2D([], [], marker="o", color=COL[m], ls="", ms=3.2, label=SHORT[m]) for m in show]
ax.legend(
    handles=hand,
    loc="lower right",
    frameon=False,
    fontsize=5.8,
    handletextpad=0.2,
    borderaxespad=0.2,
)
ax.margins(x=0.05, y=0.03)
panel_letter(ax, "a")
ax = axs[1]
RV = pd.read_csv("analysis2/ranking_coverage_variants.csv").set_index("model")
mk = pd.read_csv("analysis2/masked_ablation.csv")
RV.loc["GRU clone (offer- and pool-masked)"] = dict(
    tau_all11=R3["masked"]["tau_all"],
    tau_first_games7=R3["masked"]["tau_first"],
    tau_E2E3_5=R3["masked"]["tau_E2E3"],
    bias=float(mk.bias.mean() / 100),
)
order = [
    "GRU clone (offer-shuffled control)",
    "Null (marginal)",
    "Markov (offer-blind)",
    "GRU clone (offer- and pool-masked)",
    "Structural MNL",
    "GRU clone (paper-rule select)",
    "GRU clone (val-NLL select)",
    "Gradient boosting",
]
sets = [
    ("tau_all11", "all 11 cells", "o"),
    ("tau_first_games7", "7 first-game cells", "^"),
    ("tau_E2E3_5", "5 E2/E3 cells", "s"),
]
for i, m in enumerate(order):
    r = RV.loc[m]
    ax.plot(
        [min(r[s] for s, _, _ in sets), max(r[s] for s, _, _ in sets)],
        [i, i],
        color="#bbbbbb",
        lw=0.8,
        zorder=1,
    )
    for j, (s, lab, mk_) in enumerate(sets):
        ax.plot(
            r[s],
            i + (j - 1) * 0.16,
            mk_,
            color=COL[m],
            ms=3.6 if j == 0 else 3.0,
            mfc=COL[m] if j == 0 else "white",
            mew=0.8,
            zorder=3,
        )
    ax.text(
        1.03,
        i,
        f"{r.bias * 100:+.0f}%",
        va="center",
        fontsize=6,
        color="#333333",
        transform=ax.get_yaxis_transform(),
    )
ax.axvline(0, color="#888888", lw=0.6)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([SHORT[m] for m in order])
ax.set_xlim(-0.55, 1.0)
ax.set_xlabel("Kendall τ, predicted vs human surplus")
ax.set_title("Ranking accuracy (descriptive)", loc="left", pad=10)
ax.text(
    1.03,
    len(order) - 0.4,
    "bias",
    fontsize=6,
    transform=ax.get_yaxis_transform(),
    fontweight="bold",
)
hs = [
    plt.Line2D(
        [],
        [],
        marker=mk_,
        color="#555555",
        mfc="#555555" if j == 0 else "white",
        ls="",
        ms=3.2,
        label=lab,
    )
    for j, (s, lab, mk_) in enumerate(sets)
]
ax.legend(
    handles=hs,
    frameon=False,
    fontsize=5.6,
    loc="upper center",
    bbox_to_anchor=(0.4, -0.13),
    ncol=3,
    handletextpad=0.1,
    columnspacing=0.6,
)
panel_letter(ax, "b")
OV["Fig2"] = save(fig, "Fig2_forecasts")
plt.close(fig)

# Fig 3: fit versus outcomes
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw=dict(wspace=0.62))
d = CKS[CKS.regime == "T1"]
ax = axs[0]
ax.scatter(d.val_nll, d.target_nll, s=10, c="#6a3d9a", alpha=0.8, lw=0)
rho = stats.spearmanr(d.val_nll, d.target_nll).statistic
ax.set_xlabel("Validation NLL (E1 groups, nats)")
ax.set_ylabel("Held-out NLL (E2–E4, nats)")
ax.set_title("Fit transfers across cohorts", loc="left")
ax.text(
    0.95,
    0.05,
    f"ρ = {rho:.2f}\n52 checkpoints, 4 seeds",
    transform=ax.transAxes,
    fontsize=6,
    ha="right",
)
ax.margins(0.06)
panel_letter(ax, "a")
ax = axs[1]
seedcol = ["#3f007d", "#6a51a3", "#9e9ac8", "#54278f"]
for s in range(4):
    g = CKS[(CKS.regime == "T1") & (CKS.seed == s)].sort_values("epoch")
    ok = g.regret_pct == 0
    ax.plot(g.target_nll, g.mae / 10, "-", color=seedcol[s], lw=0.6, alpha=0.6)
    ax.scatter(g[ok].target_nll, g[ok].mae / 10, s=10, color=seedcol[s], lw=0, zorder=3)
    ax.scatter(
        g[~ok].target_nll,
        g[~ok].mae / 10,
        s=10,
        facecolors="white",
        edgecolors=seedcol[s],
        lw=0.7,
        zorder=3,
    )
ax.axvline(2.6, color="#999999", lw=0.5, ls=":")
ax.set_yscale("log")
ax.set_ylim(1.5, 130)
ax.set_yticks([2, 5, 10, 20, 50, 100])
ax.set_yticklabels(["2", "5", "10", "20", "50", "100"])
ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax.set_xlabel("Held-out NLL (nats)")
ax.set_ylabel("Mean |surplus error|\n(% of a 1,000-coin game)")
ax.set_title("Within seeds, fit stops tracking error", loc="left")
ax.text(
    0.03,
    0.04,
    "T1; lines join epochs of one seed;\nopen = ≥1 wrong menu choice",
    transform=ax.transAxes,
    fontsize=5.5,
)
ax.margins(0.05)
panel_letter(ax, "b")
ax = axs[2]
NW = pd.read_csv("analysis2/nll_weighting.csv").set_index("Unnamed: 0")
mods = [
    "Null (marginal)",
    "Markov (offer-blind)",
    "Structural MNL",
    "Gradient boosting",
    "GRU clone (val-NLL select)",
    "GRU clone (paper-rule select)",
    "GRU clone (offer-shuffled control)",
    "GRU clone (offer- and pool-masked)",
]
pts = {}
for m in mods:
    if m == "GRU clone (offer- and pool-masked)":
        x = R3["masked"]["nll_weighted"]
        b = abs(float(mk.bias.mean()))
    else:
        x = NW.loc[m, "decision_weighted"]
        b = abs(RV.loc[m, "bias"]) * 100
    pts[m] = (x, b)
    ax.plot(x, b, "o", color=COL[m], ms=5, zorder=3)
lab_pos = {
    "Gradient boosting": (2.02, 8.0),
    "GRU clone (val-NLL select)": (2.55, 3.4),
    "GRU clone (paper-rule select)": (2.55, 6.4),
    "Structural MNL": (2.55, 0.4),
    "Markov (offer-blind)": (2.32, 21.5),
    "GRU clone (offer- and pool-masked)": (2.55, 10.5),
    "Null (marginal)": (2.38, 42),
    "GRU clone (offer-shuffled control)": (2.30, 52),
}
for m, (x, b) in pts.items():
    ax.annotate(
        SHORT[m],
        (x, b),
        xytext=lab_pos[m],
        textcoords="data",
        fontsize=5.4,
        va="center",
        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.5, shrinkA=0, shrinkB=2),
    )
ax.set_xlabel("Held-out NLL (nats)")
ax.set_ylabel("|Mean bias| in held-out surplus (%)")
ax.set_title("Similar fit, different forecasts", loc="left")
ax.set_xlim(2.0, 3.0)
ax.set_ylim(-2, 55)
panel_letter(ax, "c")
OV["Fig3"] = save(fig, "Fig3_fit_vs_outcomes")
plt.close(fig)

# Fig 4: decisions under human uncertainty and welfare weighting
RU = pd.read_csv("analysis2/regret_uncertainty_human.csv")
DSS = pd.read_csv("analysis2/decision_robustness_summary.csv")
cols = [
    ("E2", "surplus"),
    ("E2", "sen"),
    ("E3", "surplus"),
    ("E3", "sen"),
    ("E4g1", "surplus"),
    ("E4g3", "surplus"),
]
collab = [
    "E2\nsurplus",
    "E2\nSen welfare",
    "E3\nsurplus",
    "E3\nSen welfare",
    "E4 game 1\nsurplus",
    "E4 game 3\nsurplus",
]
rowsm = [
    "Published clones",
    "Structural MNL",
    "Gradient boosting",
    "GRU clone (val-NLL select)",
    "GRU clone (paper-rule select)",
    "Markov (offer-blind)",
    "Ensemble pessimistic (min)",
    "GRU clone (offer-shuffled control)",
]
lat = {"E2": "T1", "E3": "T2", "E4g1": "T3", "E4g3": "T3"}
M = np.full((len(rowsm), len(cols)), np.nan)
FR = np.zeros_like(M, dtype=bool)
for i, m in enumerate(rowsm):
    for j, (mn, ob) in enumerate(cols):
        sub = (
            DEC2[
                (DEC2.menu == mn) & (DEC2.objective == ob) & DEC2.model.str.startswith("Published")
            ]
            if m == "Published clones"
            else DEC2[
                (DEC2.menu == mn)
                & (DEC2.objective == ob)
                & (DEC2.model == m)
                & (DEC2.regime == lat[mn])
            ]
        )
        if len(sub):
            M[i, j] = sub.regret_pct.iloc[0]
        rb = DSS[(DSS.menu == mn) & (DSS.criterion == ob) & (DSS.model == m)]
        if len(rb) and not (
            rb.status.iloc[0].endswith("stable")
            or rb.status.iloc[0] in ("robustly correct", "robustly wrong")
        ):
            FR[i, j] = True
fig = plt.figure(figsize=(7.2, 3.6))
ax = fig.add_axes([0.17, 0.12, 0.40, 0.62])
im = ax.imshow(M, cmap="Reds", vmin=0, vmax=20, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        if np.isnan(M[i, j]):
            ax.text(j, i, "n.a.", ha="center", va="center", fontsize=5.5, color="#777777")
        else:
            ax.text(
                j,
                i,
                f"{M[i, j]:.1f}" + ("†" if FR[i, j] else ""),
                ha="center",
                va="center",
                fontsize=6,
                color="white" if M[i, j] > 11 else "black",
            )
ax.set_xticks(range(len(cols)))
ax.set_xticklabels(collab, fontsize=5.5)
ax.xaxis.tick_top()
ax.set_yticks(range(len(rowsm)))
ax.set_yticklabels([SHORT[m] for m in rowsm])
ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(rowsm), 1), minor=True)
ax.grid(which="minor", color="white", lw=1)
ax.tick_params(which="minor", length=0)
sel = []
for mn, ob in cols:
    obk = "sen_cell" if ob == "sen" else ob
    r = RU[(RU.menu == mn) & (RU.objective == obk)]
    sel.append(r.sel_freq.max())
for j, s in enumerate(sel):
    ax.text(j, len(rowsm) - 0.35, f"{s:.2f}", ha="center", va="top", fontsize=5.5, color="#333333")
ax.text(
    -0.6,
    len(rowsm) - 0.35,
    "human best-option\nselection frequency",
    ha="right",
    va="top",
    fontsize=5.5,
    color="#333333",
)
cax = fig.add_axes([0.58, 0.12, 0.012, 0.62])
cb = fig.colorbar(im, cax=cax)
cb.set_label("Human-realized regret (%)", fontsize=6)
ax.set_title("Regret of each simulator's choice", loc="left", pad=30, fontsize=7)
panel_letter(ax, "a")
ax = fig.add_axes([0.76, 0.30, 0.23, 0.44])
lam = {"E2": R2["lamstar_E2"], "E3": R2["lamstar_E3"]}
sims = [
    "Structural MNL",
    "Gradient boosting",
    "GRU clone (val-NLL select)",
    "GRU clone (paper-rule select)",
    "Markov (offer-blind)",
    "Published clones",
]
for k, mn in enumerate(["E2", "E3"]):
    y0 = 1 - k
    h = lam[mn]
    lo, hi = h["human_ci_excl_dominance"]
    ax.plot([lo, hi], [y0 + 0.25, y0 + 0.25], color="k", lw=1.2)
    ax.plot(h["human"], y0 + 0.25, "s", color="k", ms=4)
    for i, m in enumerate(sims):
        v = h["sims"].get(m)
        if v is None or not np.isfinite(v):
            continue
        ax.plot(v, y0 - 0.05 - i * 0.05, "o", color=COL[m], ms=3.4, mec="white", mew=0.3)
ax.axvline(1, color="#888888", lw=0.6, ls=":")
ax.text(1.03, 1.38, "Sen (λ = 1)", fontsize=5.5, color="#555555")
ax.set_yticks([1, 0])
ax.set_yticklabels(["E2 menu", "E3 menu"])
ax.set_ylim(-0.45, 1.5)
ax.set_xlim(-0.25, 2.15)
ax.set_xlabel("Switch point λ* in W = S(1 − λG)")
ax.set_title("Inequality weight at which\nthe choice flips", loc="left", fontsize=7)
hh = [plt.Line2D([], [], marker="s", color="k", ms=3.5, label="humans, 95% CI")] + [
    plt.Line2D([], [], marker="o", color=COL[m], ls="", ms=3.2, label=SHORT[m]) for m in sims
]
ax.legend(
    handles=hh,
    frameon=False,
    fontsize=5.0,
    loc="upper left",
    bbox_to_anchor=(-0.05, -0.28),
    ncol=2,
    handletextpad=0.1,
    labelspacing=0.25,
    columnspacing=0.5,
)
panel_letter(ax, "b")
OV["Fig4"] = save(fig, "Fig4_decisions")
plt.close(fig)

# Fig 5: validation schemes, experience, carry-forward
fig, axs = plt.subplots(
    1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.6, width_ratios=[1.0, 1.15, 1.1])
)
ax = axs[0]
sch = ["Random split (CV)", "Held-out mechanism", "Temporal (latest)", "Temporal (E1 only)"]
schl = ["random split", "held-out mech.", "temporal (latest)", "temporal (E1)"]
for k, m in enumerate(ENS):
    v = [np.abs(VS[(VS.model == m) & (VS.scheme == s)].rel).mean() * 100 for s in sch]
    ax.plot(np.arange(4) + (k - 1.5) * 0.08, v, "-o", color=COL[m], ms=3, lw=0.8, label=SHORT[m])
ax.set_xticks(range(4))
ax.set_xticklabels(schl, fontsize=5.5, rotation=40, ha="right", rotation_mode="anchor")
ax.set_ylabel("Mean |surplus error| (%), 5 cells")
ax.set_title("Random splits give the lowest\npooled error", loc="left")
ax.legend(frameon=False, fontsize=5.3, loc="upper left", handletextpad=0.2)
ax.margins(0.08)
panel_letter(ax, "a")
ax = axs[1]
e4c = {"M2": COL["GRU clone (val-NLL select)"], "Prop": "#1f77b4"}
E4 = R2["E4"]
for mech, lab in [("M2", "RL agent M2"), ("Prop", "Proportional+")]:
    hm = [hum_ci(f"E4:{mech}:g{g}") for g in (1, 2, 3)]
    ax.errorbar(
        [1, 2, 3],
        [h[0] for h in hm],
        yerr=[h[1] for h in hm],
        fmt="-s",
        color="k",
        mfc="k" if mech == "M2" else "white",
        ms=4,
        lw=1,
        capsize=0,
    )
    pr = FC[(FC.regime == "T3") & FC.model.isin(ENS) & (FC.cell == f"E4:{mech}:g1")].pred_surplus
    ax.fill_between([0.8, 3.2], pr.min(), pr.max(), color=e4c[mech], alpha=0.25, lw=0)
    ax.text(3.3, hm[2][0], f"humans,\n{lab}", fontsize=5.6, va="center")
ax.text(
    0.05,
    0.97,
    f"change g1→g3, M2: {E4['M2_change']:+.0f} [{E4['M2_change_ci'][0]:.0f}, {E4['M2_change_ci'][1]:.0f}]\n"
    f"Proportional+: {E4['Prop_change']:+.0f} [{E4['Prop_change_ci'][0]:.0f}, {E4['Prop_change_ci'][1]:.0f}]\n"
    f"difference: {E4['interaction']:+.0f} [{E4['interaction_ci'][0]:.0f}, {E4['interaction_ci'][1]:.0f}]",
    transform=ax.transAxes,
    fontsize=5.3,
    va="top",
)
ax.set_xticks([1, 2, 3])
ax.set_xlabel("Game within session (E4)")
ax.set_ylabel("Surplus, first 25 rounds (coins)")
ax.set_title("Cross-game change that reset\nsimulators cannot represent", loc="left")
ax.set_xlim(0.7, 4.7)
ax.set_ylim(450, 1390)
panel_letter(ax, "b")
ax = axs[2]
CFS = pd.read_csv("analysis2/carry_forward_signed.csv")
x = np.arange(len(CFS))
lab = ["E2\nProp.", "E2\nM1", "E3\nInterp.", "E4 g1\nProp.+", "E4 g1\nM2"]
for i, r in CFS.iterrows():
    matched = r.comparability.startswith("matched")
    ax.errorbar(
        i - 0.15,
        r.cf_err,
        yerr=[[r.cf_err - r.cf_lo], [r.cf_hi - r.cf_err]],
        fmt="o",
        color="#555555",
        mfc="#555555" if matched else "white",
        ms=3.5,
        lw=0.8,
        capsize=0,
    )
    ax.errorbar(
        i + 0.15,
        r.sim_err,
        yerr=[[r.sim_err - r.sim_lo], [r.sim_hi - r.sim_err]],
        fmt="D",
        color="#6a3d9a",
        ms=3.2,
        lw=0.8,
        capsize=0,
    )
ax.axhline(0, color="#999999", lw=0.6)
ax.set_xticks(x)
ax.set_xticklabels(lab, fontsize=5.5)
ax.set_ylim(-32, 40)
ax.set_ylabel("Signed surplus error (%), 95% CI")
ax.set_title("Previous cohort and simulators\nare not distinguishable", loc="left")
hh = [
    plt.Line2D(
        [],
        [],
        marker="o",
        color="#555555",
        mfc="#555555",
        ls="",
        ms=3.5,
        label="previous cohort, matched text",
    ),
    plt.Line2D(
        [],
        [],
        marker="o",
        color="#555555",
        mfc="white",
        ls="",
        ms=3.5,
        label="previous cohort, changed text",
    ),
    plt.Line2D([], [], marker="D", color="#6a3d9a", ls="", ms=3.2, label="simulators (mean of 4)"),
]
ax.legend(handles=hh, frameon=False, fontsize=5.2, loc="upper left", handletextpad=0.1)
panel_letter(ax, "c")
OV["Fig5"] = save(fig, "Fig5_shifts")
plt.close(fig)

# Fig 6: design exponent with MC uncertainty
DD = pd.read_csv("analysis2/design_sweep_uncertainty.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.35))
ax = axs[0]
for m in [
    "Structural MNL",
    "Gradient boosting",
    "GRU clone (val-NLL select)",
    "GRU clone (paper-rule select)",
    "Markov (offer-blind)",
]:
    g = DD[DD.model == m].sort_values("k")
    ax.plot(g.k, g.surplus, "-o", color=COL[m], ms=2.5, lw=1, label=SHORT[m])
    ax.fill_between(
        g.k,
        g.surplus - 2 * g.se_diff / np.sqrt(2),
        g.surplus + 2 * g.se_diff / np.sqrt(2),
        color=COL[m],
        alpha=0.15,
        lw=0,
    )
    am = g.loc[g.surplus.idxmax()]
    ax.plot(am.k, am.surplus, "*", color=COL[m], ms=7, mec="k", mew=0.3)
for c in ["E2:Interp", "E3:Interp"]:
    m_, ci, n = hum_ci(c)
    ax.errorbar(
        22 * (1.08 if c.startswith("E3") else 0.92),
        m_,
        yerr=ci,
        fmt="s",
        color="k",
        mfc="k" if c.startswith("E2") else "white",
        ms=4,
        capsize=0,
        lw=1,
    )
ax.text(26, hum_ci("E2:Interp")[0] + 95, "humans at k = 22\n(E2 filled, E3 open)", fontsize=5.6)
ax.set_xscale("log")
ax.set_xticks([1, 2, 4, 8, 22, 45, 100])
ax.set_xticklabels(["1", "2", "4", "8", "22", "45", "100"])
ax.set_xlabel("Exponent k in w = round((R/200)^k, 1)")
ax.set_ylabel("Predicted surplus (coins)")
ax.set_title("Argmax is not resolved within the plateau", loc="left")
ax.legend(frameon=False, fontsize=5.3, loc="lower right")
ax.margins(0.05)
panel_letter(ax, "a")
ax = axs[1]
for m in [
    "Structural MNL",
    "Gradient boosting",
    "GRU clone (val-NLL select)",
    "GRU clone (paper-rule select)",
    "Markov (offer-blind)",
]:
    g = DD[DD.model == m].sort_values("k")
    ax.plot(g.k, g.w0_frac * 100, "-o", color=COL[m], ms=2.5, lw=1)
ax.set_xscale("log")
ax.set_xticks([1, 2, 4, 8, 22, 45, 100])
ax.set_xticklabels(["1", "2", "4", "8", "22", "45", "100"])
ax.set_xlabel("Exponent k")
ax.set_ylabel("Rounds with w = 0 (%)")
ax.set_title("Large k makes the rule mostly proportional", loc="left")
ax.set_ylim(0, 100)
panel_letter(ax, "b")
OV["Fig6"] = save(fig, "Fig6_design")
plt.close(fig)

# Supplementary Fig. 1: standardized errors with combined human + MC SE
fig, ax = plt.subplots(figsize=(5.4, 2.9))
mods = [
    "Gradient boosting",
    "GRU clone (val-NLL select)",
    "GRU clone (paper-rule select)",
    "Structural MNL",
    "Markov (offer-blind)",
]
for i, m in enumerate(mods):
    z = []
    for c in latest:
        r = FC[(FC.regime == latest[c]) & (FC.model == m) & (FC.cell == c)].iloc[0]
        n = r.n_hum
        sd_sim_mean = (r.pi90_hi - r.pi90_lo) / (2 * 1.645)
        mc = sd_sim_mean * np.sqrt(n / 512)
        z.append((r.pred_surplus - r.hum_surplus) / np.sqrt(r.hum_surplus_se**2 + mc**2))
    z = np.array(z)
    yy = i + np.random.default_rng(i).uniform(-0.15, 0.15, len(z))
    ax.scatter(z, yy, s=9, color=COL[m], lw=0)
    ax.plot([np.median(z)] * 2, [i - 0.28, i + 0.28], color="k", lw=1.2)
    ax.text(4.6, i, f"{(np.abs(z) <= 1.96).sum()}/11", fontsize=6, va="center")
ax.axvspan(-1.96, 1.96, color="#eeeeee", zorder=0)
ax.axvline(0, color="#999999", lw=0.6)
ax.set_yticks(range(len(mods)))
ax.set_yticklabels([SHORT[m] for m in mods])
ax.set_xlim(-10.5, 5.3)
ax.set_xlabel("(predicted − human) / √(SE²human + SE²Monte Carlo)")
ax.set_title("Held-out errors exceed sampling noise in about half of the cells", loc="left")
ax.text(4.6, len(mods) - 0.45, "|z|≤1.96", fontsize=5.5)
OV["ED1"] = save(fig, "EDFig1_standardized_errors")
plt.close(fig)

# Supplementary Fig. 2: decision robustness (MC bootstrap x surrogate variant)
DS = pd.read_csv("analysis2/decision_robustness.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, gridspec_kw=dict(wspace=0.08))
modsr = [
    "Structural MNL",
    "Gradient boosting",
    "GRU clone (val-NLL select)",
    "GRU clone (paper-rule select)",
    "Markov (offer-blind)",
]
varl = {"orig": "o", "stage0": "^", "stage1": "v", "stage2": "D"}
for a, cr, tt in [
    (axs[0], "surplus", "Surplus objective"),
    (axs[1], "sen", "Sen welfare objective"),
]:
    for j, mn in enumerate(["E2", "E3", "E4g1"]):
        for i, m in enumerate(modsr):
            s = DS[(DS.menu == mn) & (DS.criterion == cr) & (DS.model == m)]
            for k, (v, mk_) in enumerate(varl.items()):
                r = s[s.variant == v]
                if len(r):
                    a.plot(
                        j * 6 + i + (k - 1.5) * 0.17,
                        r.freq_pick_correct.iloc[0],
                        mk_,
                        color=COL[m],
                        ms=3,
                        mfc=COL[m] if v == "orig" else "white",
                        mew=0.7,
                    )
    a.axhline(0.5, color="#bbbbbb", lw=0.5, ls=":")
    a.set_xticks([2, 8, 14])
    a.set_xticklabels(["E2 menu", "E3 menu", "E4 game-1 menu"])
    a.set_title(tt, loc="left")
    a.set_ylim(-0.04, 1.04)
axs[0].set_ylabel("P(simulator picks the human-best option)\nover simulated-game resamples")
hh = [
    plt.Line2D([], [], marker="o", color=COL[m], ls="", ms=3.2, label=SHORT[m]) for m in modsr
] + [
    plt.Line2D(
        [],
        [],
        marker=mk_,
        color="#555555",
        mfc="#555555" if v == "orig" else "white",
        ls="",
        ms=3.2,
        label={
            "orig": "original surrogates",
            "stage0": "stage-restricted, seed 0",
            "stage1": "seed 1",
            "stage2": "seed 2",
        }[v],
    )
    for v, mk_ in varl.items()
]
axs[1].legend(handles=hh, frameon=False, fontsize=5.2, loc="center left", bbox_to_anchor=(1.0, 0.5))
OV["ED2"] = save(fig, "EDFig2_decision_robustness")
plt.close(fig)

# Supplementary Fig. 3: stratified conditional calibration (T1, held-out E2 decisions)
CAL = pd.read_csv("analysis2/calibration_stratified.csv")
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw=dict(wspace=0.45))
for a, (st, lev, xl) in zip(
    axs,
    [
        ("offer_bin", ["1-10", "10-25", "25-50", "50+"], "Offer (coins)"),
        ("pool_bin", ["<50", "50-100", "100-150", "150+"], "Pool (coins)"),
        ("prev_excluded", ["0.0", "1.0"], "Excluded in previous round"),
    ],
):
    c = CAL[(CAL.regime == "T1") & (CAL.stratum == st)]
    agg = (
        c.groupby(["model", "level"])
        .apply(
            lambda g: pd.Series(
                dict(
                    obs=(g.obs_c * g.n).sum() / g.n.sum(),
                    pred=(g.pred_unif * g.n).sum() / g.n.sum(),
                )
            ),
            include_groups=False,
        )
        .reset_index()
    )
    for i, m in enumerate(modsr):
        g = agg[agg.model == m].set_index("level").reindex(lev)
        a.plot(
            np.arange(len(lev)) + (i - 2) * 0.07,
            (g.pred - g.obs) / g.obs * 100,
            "o",
            color=COL[m],
            ms=3,
        )
    a.axhline(0, color="#999999", lw=0.6)
    a.set_xticks(range(len(lev)))
    a.set_xticklabels(lev if st != "prev_excluded" else ["no", "yes"])
    a.set_xlabel(xl)
axs[0].set_ylabel("Calibration error of mean\nreturn (%), teacher-forced")
axs[0].set_title("Offer", loc="left")
axs[1].set_title("Pool", loc="left")
axs[2].set_title("Re-entry after exclusion", loc="left")
axs[2].legend(
    handles=[
        plt.Line2D([], [], marker="o", color=COL[m], ls="", ms=3, label=SHORT[m]) for m in modsr
    ],
    frameon=False,
    fontsize=5.2,
    loc="upper left",
    bbox_to_anchor=(1.0, 1.0),
)
OV["ED3"] = save(fig, "EDFig3_calibration")
plt.close(fig)

# Supplementary Fig. 4: E2 trajectories
TRJ = pd.read_csv("analysis2/E2_trajectories.csv")
fig, axs = plt.subplots(
    2, 3, figsize=(7.2, 3.8), sharex=True, gridspec_kw=dict(hspace=0.25, wspace=0.3)
)
for j, c in enumerate(["E2:Prop", "E2:Interp", "E2:M1"]):
    for i, var, yl in [(0, "pool", "Pool (coins)"), (1, "active", "Players offered ≥1 coin")]:
        a = axs[i, j]
        for m in modsr + ["Human"]:
            g = TRJ[(TRJ.cell == c) & (TRJ.model == m)].sort_values("t")
            a.plot(
                g.t + 1,
                g[var],
                color=COL.get(m, "k"),
                lw=1.6 if m == "Human" else 0.9,
                zorder=5 if m == "Human" else 2,
            )
        if j == 0:
            a.set_ylabel(yl)
        if i == 0:
            a.set_title(cell_label(c), loc="left")
        if i == 1:
            a.set_xlabel("Round")
axs[0, 2].legend(
    handles=[plt.Line2D([], [], color="k", lw=1.6, label="Humans")]
    + [plt.Line2D([], [], color=COL[m], lw=0.9, label=SHORT[m]) for m in modsr],
    frameon=False,
    fontsize=5.2,
    loc="upper left",
    bbox_to_anchor=(1.0, 1.0),
)
OV["ED4"] = save(fig, "EDFig4_E2_trajectories")
plt.close(fig)

# Supplementary Fig. 5: welfare-weight and Gini-cap sweeps (agreement with human choice)
WW = pd.read_csv("analysis2/welfare_weight_sweep.csv")
GC = pd.read_csv("analysis2/gini_cap_sweep.csv")
fig, axs = plt.subplots(2, 2, figsize=(7.2, 3.9), gridspec_kw=dict(hspace=0.55, wspace=0.3))
sims = [
    "Structural MNL",
    "Gradient boosting",
    "GRU clone (val-NLL select)",
    "GRU clone (paper-rule select)",
    "Markov (offer-blind)",
    "Published clones",
]
for j, mn in enumerate(["E2", "E3"]):
    for i, (D_, xv, xl) in enumerate(
        [(WW, "lam", "Inequality weight λ in W = S(1 − λG)"), (GC, "cap", "Gini cap")]
    ):
        a = axs[i, j]
        d = D_[D_.menu == mn].sort_values(xv)
        a.plot(
            d[xv],
            d.human_sel_freq,
            color="k",
            lw=1.4,
            label="humans: selection frequency of best option",
        )
        for k, m in enumerate(sims):
            agree = (d[m] == d.human_best).astype(float)
            a.plot(
                d[xv],
                agree * (1 - 0.02 * k) + 0.0,
                color=COL[m],
                lw=0.9,
                drawstyle="steps-mid",
                label=f"{SHORT[m]} agrees",
            )
        a.set_ylim(-0.08, 1.08)
        a.set_xlabel(xl)
        a.set_title(f"{mn} menu", loc="left")
        if j == 0:
            a.set_ylabel("Agreement / frequency")
axs[0, 1].legend(frameon=False, fontsize=5.0, loc="upper left", bbox_to_anchor=(1.0, 1.05))
OV["ED5"] = save(fig, "EDFig5_objective_sweeps")
plt.close(fig)
print({k: v for k, v in OV.items() if v})
