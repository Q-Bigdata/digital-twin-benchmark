# -*- coding: utf-8 -*-
"""Rebuild baseline tables and game arrays from the original CSV and fitted models.

Run in a separate working directory with the baseline results in RESULTS/w/out_*.
Use python /path/to/code_analysis.py CSV RESULTS --no-figs. For the figures
distributed with this study, use run_figures.py from the repository root."""

import os, sys, json, math, glob
import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import mannwhitneyu

CSV = sys.argv[1] if len(sys.argv) > 1 else "data/sustainable_behavior.csv"
RES = sys.argv[2] if len(sys.argv) > 2 else "res"
os.makedirs("analysis", exist_ok=True)
os.makedirs("stage", exist_ok=True)

# parse games
df = pd.read_csv(CSV, low_memory=False)
df["cell"] = df["mech_name_by_player"]
hum = df[~df.cell.str.contains(" BC ")].copy()
bc = df[df.cell.str.contains(" BC ")].copy()


def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return 0.0 if x.sum() <= 0 else float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def outcomes(O, A, P):
    s = (O - A).sum(0)
    T = len(P)
    dep = np.where(P < 1)[0]
    dep = int(dep[0]) if len(dep) else T
    return dict(
        surplus=s.sum(),
        gini=gini(s),
        depletion=dep,
        active=(O >= 1).sum(1).mean(),
        T=T,
        sustained=int(P[-1] > 1),
    )


def cellinfo(c):
    exp = (
        "E4"
        if "Exp 4" in c
        else ("E" + c.split("Exp ")[1][0] if "Exp" in c else "BC" + c.split("BC ")[1])
    )
    mech = c.split(" Game")[0].split(" Exp")[0].split(" BC")[0]
    game = int(c.split("Game ")[1][0]) if "Game" in c else 1
    return exp, mech, game


OC = [f"offer_{p}" for p in range(4)]
AC = [f"player_action_{p}" for p in range(4)]
PC = "mechanism_observation.pool"
games = []
for (lid, cell), g in hum.sort_values("round_id").groupby(["launch_id", "cell"]):
    O_, A_, P_ = g[OC].to_numpy(float), g[AC].to_numpy(float), g[PC].to_numpy(float)
    e, m, gm = cellinfo(cell)
    games.append(
        dict(lid=lid, cell=cell, exp=e, mech=m, game=gm, O=O_, A=A_, P=P_, **outcomes(O_, A_, P_))
    )
G = pd.DataFrame([{k: v for k, v in d.items() if k not in "OAP"} for d in games])
bgames = []
for (ep, cell), g in bc.sort_values("round_id").groupby(["episode_id", "cell"]):
    O_, A_, P_ = g[OC].to_numpy(float), g[AC].to_numpy(float), g[PC].to_numpy(float)
    e, m, gm = cellinfo(cell)
    bgames.append(dict(ep=ep, cell=cell, exp=e, mech=m, O=O_, A=A_, P=P_, **outcomes(O_, A_, P_)))


# reproduction checks
def interp_w(R):
    return np.round((R / 200.0) ** 22, 1)


def baseline_offer(mech, R, cprev, t, rounded=True):
    if t == 0:
        return np.full(4, R / 4)
    w = {"Equal Baseline": 1.0, "Mixed Baseline": 0.5, "Proportional Baseline": 0.0}.get(mech)
    if w is None:
        w = interp_w(R) if rounded else (R / 200.0) ** 22
    S = cprev.sum()
    prop = cprev / S if S > 0 else np.full(4, 0.25)
    return w * R / 4 + (1 - w) * R * prop


chk = {}
for rounded in (True, False):
    for d in games + bgames:
        if "Baseline" not in d["mech"]:
            continue
        key = ("interp_" if "Interp" in d["mech"] else "fixed_") + (
            "rounded" if rounded else "unrounded"
        )
        err = max(
            np.abs(
                baseline_offer(d["mech"], d["P"][t], d["A"][t - 1] if t else None, t, rounded)
                - d["O"][t]
            ).max()
            for t in range(len(d["P"]))
        )
        chk[key] = max(chk.get(key, 0), float(err))
nxt = np.minimum(
    200,
    hum[PC].to_numpy(float) - hum[OC].to_numpy(float).sum(1) + 1.4 * hum[AC].to_numpy(float).sum(1),
)
chk["pool_update"] = float(
    np.nanmax(np.abs(nxt - hum["next_environment_state.pool"].astype(float).to_numpy()))
)
json.dump(chk, open("analysis/reproduction_checks.json", "w"), indent=1)


# compute inputs for bench.py
def pack(glist, Tmax):
    n = len(glist)
    O = np.zeros((n, Tmax, 4), np.float32)
    A = np.zeros_like(O)
    Pl = np.zeros((n, Tmax), np.float32)
    T = np.zeros(n, np.int16)
    for k, d in enumerate(glist):
        t = len(d["P"])
        O[k, :t] = d["O"]
        A[k, :t] = d["A"]
        Pl[k, :t] = d["P"]
        T[k] = t
    return O, A, Pl, T


Oh, Ah, Ph, Th = pack(games, 50)
meta = G[["lid", "cell", "exp", "mech", "game"]].copy()
meta["T"] = Th
bsel = [d for d in bgames if d["mech"] in ("RL Agent (M1)", "RL Agent (M2)")]
Ob, Ab, Pb, Tb = pack(bsel, 40)
np.savez_compressed("stage/games.npz", O=Oh, A=Ah, P=Ph, T=Th, Ob=Ob, Ab=Ab, Pb=Pb, Tb=Tb)
meta.to_csv("stage/meta.csv", index=False)
pd.DataFrame(
    [{"ep": d["ep"], "cell": d["cell"], "exp": d["exp"], "mech": d["mech"]} for d in bsel]
).to_csv("stage/bmeta.csv", index=False)

# published clone forecasts
H = pd.read_csv(glob.glob(f"{RES}/w/out_surr/human_outcomes.csv")[0])
MS = {
    "Equal Baseline": "Equal",
    "Mixed Baseline": "Mixed",
    "Proportional Baseline": "Prop",
    "Interpolating Baseline": "Interp",
    "RL Agent (M1)": "M1",
    "RL Agent (M2)": "M2",
}
Bo = []
for d in bgames:
    o = outcomes(d["O"], d["A"], d["P"])
    o["depletion"] = o["depletion"] / 40
    Bo.append(dict(exp=d["exp"], m=MS[d["mech"]], **o))
Bo = pd.DataFrame(Bo)
OUTC = ["surplus", "gini", "depletion", "active"]


def energy_distance(X, Y):
    md = lambda a, b: np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)).mean()
    return float(2 * md(X, Y) - md(X, X) - md(Y, Y))


def score_cell(sim, hum_):
    r = {}
    n = len(hum_)
    for o in OUTC + ["sustained"]:
        r[f"pred_{o}"] = float(sim[o].mean())
        r[f"hum_{o}"] = float(hum_[o].mean())
    rng = np.random.default_rng(0)
    bm = np.array([sim.surplus.values[rng.integers(0, len(sim), n)].mean() for _ in range(2000)])
    lo, hi = np.quantile(bm, [0.05, 0.95])
    r.update(pi90_lo=lo, pi90_hi=hi, covered90=float(lo <= hum_.surplus.mean() <= hi))
    r["hum_surplus_se"] = float(hum_.surplus.std(ddof=1) / math.sqrt(n))
    sc = np.array([400.0, 0.1, 0.3, 0.8])
    r["energy"] = energy_distance(sim[OUTC].values[:512] / sc, hum_[OUTC].values / sc)
    return r


rows = []
for bcx, cells in [
    ("BC1", ["E1:Equal", "E1:Mixed", "E1:Prop", "E1:M1", "E2:Prop", "E2:Interp", "E2:M1"]),
    ("BC2", ["E3:Interp", "E3:M2"]),
]:
    for c in cells:
        r = score_cell(Bo[(Bo.exp == bcx) & (Bo.m == c.split(":")[1])], H[H.cellid == c])
        r.update(model=f"Published clones ({bcx})", cell=c, n_hum=int((H.cellid == c).sum()))
        rows.append(r)
PB = pd.DataFrame(rows)
PB.to_csv("analysis/published_clone_forecasts.csv", index=False)
PBc = PB.copy()
PBc["regime"] = PBc.model.map({"Published clones (BC1)": "T0", "Published clones (BC2)": "T2pub"})


# merge benchmark outputs
def cat(name):
    fs = glob.glob(f"{RES}/w/out_*/{name}")
    return pd.concat([pd.read_csv(f) for f in fs if os.path.getsize(f) > 5], ignore_index=True)


FC = cat("forecasts.csv")
NLL = cat("action_nll.csv")
CK = cat("checkpoints.csv")
DK = cat("design_k.csv")
SEL = cat("selection_scores.csv")
SUR = pd.read_csv(f"{RES}/w/out_surr/surrogates.csv")
for nm, d_ in [
    ("forecasts_all_regimes", FC),
    ("action_nll", NLL),
    ("checkpoint_forecasts", CK),
    ("design_exponent", DK),
    ("selection_scores", SEL),
    ("mechanism_surrogates", SUR),
]:
    d_.to_csv(f"analysis/{nm}.csv", index=False)
H.to_csv("analysis/human_game_outcomes.csv", index=False)

# checkpoint summary
CK["err"] = CK.pred_surplus - CK.hum_surplus
menus = {
    "T1": {
        "E2": ["E2:Prop", "E2:Interp", "E2:M1"],
        "E3": ["E3:Interp", "E3:M2"],
        "E4": ["E4:Prop:g1", "E4:M2:g1"],
    },
    "T2": {"E3": ["E3:Interp", "E3:M2"], "E4": ["E4:Prop:g1", "E4:M2:g1"]},
}
rows = []
for (reg, s, ep), g in CK.groupby(["regime", "seed", "epoch"]):
    g = g.set_index("cell")
    r = dict(
        regime=reg,
        seed=s,
        epoch=ep,
        val_nll=g.val_nll.iloc[0],
        target_nll=g.target_nll.mean(),
        mae=np.abs(g.err).mean(),
        bias=g.err.mean(),
    )
    rg = 0
    nm_ = 0
    for mn, cells in menus[reg].items():
        pick = g.loc[cells].pred_surplus.idxmax()
        best = g.loc[cells].hum_surplus.max()
        rg += (best - g.loc[pick].hum_surplus) / best * 100
        nm_ += 1
    r["regret_pct"] = rg / nm_
    r["tau"] = stats.kendalltau(g.pred_surplus, g.hum_surplus).statistic
    rows.append(r)
CKS = pd.DataFrame(rows)
CKS.to_csv("analysis/checkpoint_summary.csv", index=False)


# decisions
def W(s, g):
    return s * (1 - g)


MENUS = [
    ("E2", ["E2:Prop", "E2:Interp", "E2:M1"], ["T1"], "T0"),
    ("E3", ["E3:Interp", "E3:M2"], ["T1", "T2"], "T2pub"),
    ("E4g1", ["E4:Prop:g1", "E4:M2:g1"], ["T1", "T2", "T3"], None),
    ("E4g3", ["E4:Prop:g3", "E4:M2:g3"], ["T1", "T2", "T3"], None),
]
rng = np.random.default_rng(1)
hb = {}
for name, cells, _, _ in MENUS:
    for obj in ["surplus", "sen"]:
        wins = np.zeros(len(cells))
        for b in range(4000):
            vals = []
            for c in cells:
                h = H[H.cellid == c]
                i = rng.integers(0, len(h), len(h))
                s = h.surplus.values[i].mean()
                g = h.gini.values[i].mean()
                vals.append(s if obj == "surplus" else W(s, g))
            wins[np.argmax(vals)] += 1
        hb[(name, obj)] = dict(zip(cells, wins / 4000))
ENS = [
    "Structural MNL",
    "Gradient boosting",
    "GRU clone (val-NLL select)",
    "GRU clone (paper-rule select)",
]
allfc = pd.concat([FC[FC.regime.isin(["T1", "T2", "T3"])], PBc], ignore_index=True)
dec = []
for name, cells, regs, pub in MENUS:
    hv = {c: (H[H.cellid == c].surplus.mean(), H[H.cellid == c].gini.mean()) for c in cells}
    for obj in ["surplus", "sen"]:
        truth = {c: (hv[c][0] if obj == "surplus" else W(*hv[c])) for c in cells}
        best = max(truth.values())
        for reg in regs + ([pub] if pub else []):
            sub = allfc[(allfc.regime == reg) & (allfc.cell.isin(cells))]
            for m, g in sub.groupby("model"):
                if len(g) < len(cells):
                    continue
                g = g.set_index("cell")
                pv = {
                    c: (
                        g.loc[c, "pred_surplus"]
                        if obj == "surplus"
                        else W(g.loc[c, "pred_surplus"], g.loc[c, "pred_gini"])
                    )
                    for c in cells
                }
                pick = max(pv, key=pv.get)
                dec.append(
                    dict(
                        menu=name,
                        objective=obj,
                        regime=reg,
                        model=m,
                        pick=pick.split(":")[1],
                        regret_pct=(best - truth[pick]) / best * 100,
                        p_best_human=hb[(name, obj)][pick],
                    )
                )
            if reg in regs:
                sub = FC[(FC.regime == reg) & (FC.cell.isin(cells)) & (FC.model.isin(ENS))]
                pv = {}
                for c in cells:
                    g = sub[sub.cell == c]
                    v = (
                        g.pred_surplus if obj == "surplus" else W(g.pred_surplus, g.pred_gini)
                    ).values
                    pv[c] = (v.min(), v.mean())
                for lab, j in [("Ensemble pessimistic (min)", 0), ("Ensemble mean", 1)]:
                    pick = max(cells, key=lambda c: pv[c][j])
                    dec.append(
                        dict(
                            menu=name,
                            objective=obj,
                            regime=reg,
                            model=lab,
                            pick=pick.split(":")[1],
                            regret_pct=(best - truth[pick]) / best * 100,
                            p_best_human=hb[(name, obj)][pick],
                        )
                    )
DEC2 = pd.DataFrame(dec)
DEC2.to_csv("analysis/decision_regret.csv", index=False)

# validation schemes
common = ["E2:Prop", "E2:Interp", "E2:M1", "E3:Interp", "E3:M2"]
MODELS = ENS + ["Markov (offer-blind)"]
hs = {
    c: (
        H[H.cellid == c].surplus.mean(),
        H[H.cellid == c].surplus.std(ddof=1) / np.sqrt((H.cellid == c).sum()),
    )
    for c in common
}
rows = []
for m in MODELS:
    for c in common:
        mech = c.split(":")[1]
        cv = FC[(FC.regime.str.startswith("CV")) & (FC.model == m) & (FC.cell == c)]
        pcv = np.average(cv.pred_surplus, weights=cv.n_hum)
        lomo = FC[
            (FC.regime == f"LOMO_{mech}") & (FC.model == m) & (FC.cell == c)
        ].pred_surplus.iloc[0]
        tmp = FC[
            (FC.regime == ("T1" if c.startswith("E2") else "T2")) & (FC.model == m) & (FC.cell == c)
        ].pred_surplus.iloc[0]
        t1 = FC[(FC.regime == "T1") & (FC.model == m) & (FC.cell == c)].pred_surplus.iloc[0]
        for lab, pv in [
            ("Random split (CV)", pcv),
            ("Held-out mechanism", lomo),
            ("Temporal (latest)", tmp),
            ("Temporal (E1 only)", t1),
        ]:
            rows.append(
                dict(
                    model=m,
                    cell=c,
                    scheme=lab,
                    pred=pv,
                    hum=hs[c][0],
                    z=(pv - hs[c][0]) / hs[c][1],
                    rel=(pv - hs[c][0]) / hs[c][0],
                )
            )
VS = pd.DataFrame(rows)
VS.to_csv("analysis/validation_scheme_comparison.csv", index=False)

# temporal summary
latest = {
    c: ("T1" if c.startswith("E2") else "T2" if c.startswith("E3") else "T3")
    for c in FC[FC.regime == "T1"].cell.unique()
}
rows = []
for m in FC.model.unique():
    for scheme in ["latest", "T1"]:
        sub = pd.concat(
            [
                FC[
                    (FC.model == m)
                    & (FC.cell == c)
                    & (FC.regime == (latest[c] if scheme == "latest" else "T1"))
                ]
                for c in latest
            ]
        )
        if len(sub) < 11:
            continue
        tau = stats.kendalltau(sub.pred_surplus, sub.hum_surplus)
        rows.append(
            dict(
                model=m,
                scheme=scheme,
                tau=tau.statistic,
                p=tau.pvalue,
                mean_rel_err=((sub.pred_surplus - sub.hum_surplus).abs() / sub.hum_surplus).mean(),
                bias=((sub.pred_surplus - sub.hum_surplus) / sub.hum_surplus).mean(),
                coverage=sub.covered90.mean(),
                energy=sub.energy.mean(),
            )
        )
TAU = pd.DataFrame(rows)
TAU.to_csv("analysis/temporal_summary_by_model.csv", index=False)


# carry-forward baseline
def surplus_first(d, T):
    return (d["O"][:T] - d["A"][:T]).sum()


cellid = H.cellid.values
cfr = []
for c_prev, c_tgt, T in [
    ("E1:Prop", "E2:Prop", 40),
    ("E1:M1", "E2:M1", 40),
    ("E2:Interp", "E3:Interp", 40),
    ("E2:Prop", "E4:Prop:g1", 25),
    ("E3:M2", "E4:M2:g1", 25),
]:
    v = np.mean([surplus_first(d, T) for d, cid in zip(games, cellid) if cid == c_prev])
    h = H[H.cellid == c_tgt].surplus.mean()
    sims = FC[(FC.regime == latest[c_tgt]) & (FC.cell == c_tgt) & FC.model.isin(ENS)].pred_surplus
    cfr.append(
        dict(
            cell=c_tgt,
            human=h,
            carry_forward=v,
            cf_rel_err=(v - h) / h,
            sim_mean=sims.mean(),
            sim_rel_err_mean=((sims - h).abs() / h).mean(),
        )
    )
CF = pd.DataFrame(cfr)
CF.to_csv("analysis/carry_forward_baseline.csv", index=False)

# Gini-cap sensitivity
sens = []
for thr in [0.25, 0.30]:
    for name, cells, regs, pub in MENUS[:2]:
        hv = {c: (H[H.cellid == c].surplus.mean(), H[H.cellid == c].gini.mean()) for c in cells}
        feas = [c for c in cells if hv[c][1] <= thr]
        hbest = max(feas, key=lambda c: hv[c][0])
        for reg in regs + [pub]:
            src = PBc if reg in ("T0", "T2pub") else FC
            sub = src[(src.regime == reg) & (src.cell.isin(cells))]
            for m, g in sub.groupby("model"):
                if len(g) < len(cells):
                    continue
                g = g.set_index("cell")
                f = [c for c in cells if g.loc[c, "pred_gini"] <= thr]
                pick = (
                    max(f, key=lambda c: g.loc[c, "pred_surplus"])
                    if f
                    else min(cells, key=lambda c: g.loc[c, "pred_gini"])
                )
                sens.append(
                    dict(
                        threshold=thr,
                        menu=name,
                        regime=reg,
                        model=m,
                        human_best=hbest.split(":")[1],
                        pick=pick.split(":")[1],
                        correct=pick == hbest,
                        regret_pct=(hv[hbest][0] - hv[pick][0]) / hv[hbest][0] * 100,
                    )
                )
pd.DataFrame(sens).to_csv("analysis/sensitivity_gini_constraint.csv", index=False)

# key numbers
N = {}
v4 = VS[VS.model.isin(ENS)]
N["scheme"] = (
    v4.groupby("scheme")
    .agg(abs_rel=("rel", lambda r: np.abs(r).mean() * 100), bias=("rel", lambda r: r.mean() * 100))
    .round(1)
    .to_dict("index")
)
for reg in ["T1", "T2"]:
    for thr in [2.55, 2.6, 2.65]:
        d = CKS[(CKS.regime == reg) & (CKS.target_nll < thr)]
        r = stats.spearmanr(d.target_nll, d.mae)
        N[f"h1_{reg}_{thr}"] = (len(d), round(float(r.statistic), 3), round(float(r.pvalue), 4))
d = CKS[CKS.regime == "T1"]
N["val_vs_target_nll_rho"] = round(float(stats.spearmanr(d.val_nll, d.target_nll).statistic), 3)
m_ = SEL[SEL.regime == "T1"].merge(CKS[CKS.regime == "T1"], on=["seed", "epoch"])
g_ = m_[m_.target_nll < 2.6]
N["prior_score_vs_mae"] = round(float(stats.spearmanr(g_.paper_score, g_.mae).statistic), 3)
N["prior_score_vs_bias"] = round(float(stats.spearmanr(g_.paper_score, g_.bias).statistic), 3)
nl = pd.concat([NLL[(NLL.cell == c) & (NLL.regime == latest[c])] for c in latest])
N["heldout_nll"] = {
    m: round(float((nl[m] * nl.n_decisions).sum() / nl.n_decisions.sum()), 3)
    for m in nl.columns
    if m not in ("regime", "cell", "n_decisions")
}
for a, b in [
    ("E2:M1", "E2:Interp"),
    ("E3:M2", "E3:Interp"),
    ("E2:Interp", "E3:Interp"),
    ("E1:Prop", "E2:Prop"),
]:
    N[f"ranksum_{a}_vs_{b}"] = round(
        float(mannwhitneyu(H[H.cellid == a].surplus, H[H.cellid == b].surplus).pvalue), 4
    )
N["reproduction_checks"] = chk
json.dump(N, open("analysis/key_numbers.json", "w"), indent=1, default=str)

# figures
if "--no-figs" not in sys.argv:
    exec(open("make_figs.py", encoding="utf-8").read())
print(json.dumps(N, default=str)[:1500])
