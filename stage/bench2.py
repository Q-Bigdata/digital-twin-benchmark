# -*- coding: utf-8 -*-
"""Robustness and calibration analyses for the digital-twin benchmark.

Usage:  python3 bench2.py <outdir> <mode> [args]
  surr  <variant> <seed>   stage-restricted mechanism surrogates (M1pre | M2preE3 | M2preE4) + held-out fidelity
  fid                      fidelity diagnostics of the original (all-record) surrogates
  eval  <REG>              menu forecasts with 2,048 games per cell, surrogate variants, decoder variants, per-game outputs
  masked <REG>             offer- and pool-masked GRU ablation (4 seeds) with held-out NLL and closed-loop forecasts
  design                   exponent sweep with per-game outcomes (T1)
  calib <REG>              teacher-forced decoded-contribution calibration, decision level (E2 under T1, E3 under T2)
Environment: SRC = directory holding out_surr/ and out_T*/ from the original bench.py run.
"""

import os, sys, json, time, math, copy
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

OUT = sys.argv[1]
MODE = sys.argv[2]
ARGS = sys.argv[3:]
import bench as B
from bench import (
    DEV,
    K,
    R0,
    GROWTH,
    HO,
    HA,
    HP,
    HT,
    BO,
    BA,
    BP,
    BT,
    meta,
    bmeta,
    hum_out,
    CELLS,
    CELL_MECH,
    CELL_T,
    Baseline,
    MechNet,
    NetMech,
    train_mechnet,
    mech_mae,
    Clone,
    CloneEnsemble,
    TabPolicy,
    fit_tab,
    tab_dataset,
    seq_dataset,
    to_class,
    game_outcomes,
    REGIMES,
    idx_of,
    EXP,
    cell_games,
    seq_nll,
    train_clone,
    T_E4,
    CKPTS,
    SEEDS,
    rot,
    tab_features,
)

SRC = os.environ.get("SRC", ".")
os.makedirs(OUT, exist_ok=True)
LOGF = open(os.path.join(OUT, f"log_{MODE}_{'_'.join(ARGS)}.txt"), "a")


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOGF.write(s + "\n")
    LOGF.flush()


NSIM2 = 2048
MENU_CELLS = {
    "T1": ["E2:Prop", "E2:Interp", "E2:M1", "E3:Interp", "E3:M2", "E4:Prop:g1", "E4:M2:g1"],
    "T2": ["E3:Interp", "E3:M2", "E4:Prop:g1", "E4:M2:g1"],
    "T3": ["E4:Prop:g1", "E4:M2:g1"],
}


# surrogates
def load_surr(path):
    n = MechNet()
    n.load_state_dict(torch.load(path, map_location="cpu"))
    return n.to(DEV).eval()


class NetMech2(NetMech):
    """As NetMech; full=True renormalizes over the four players (no retention)."""

    def __init__(self, net, full=False):
        super().__init__(net)
        self.full = full

    @torch.no_grad()
    def __call__(self, R, cprev, eprev):
        if self.t == 0:
            self.t += 1
            self.h, _ = self.net.step(self.h, R, cprev, eprev)
            return (R / 4)[:, None].repeat(1, 4)
        self.h, lg = self.net.step(self.h, R, cprev, eprev)
        self.t += 1
        p = torch.softmax(lg[:, :4], -1) if self.full else torch.softmax(lg, -1)[:, :4]
        return p * R[:, None]


@torch.no_grad()
def fidelity(net, gidx, src="human", full=False):
    """Teacher-forced allocation fidelity on human games gidx (or BC rollouts)."""
    O, A, P, T = (HO, HA, HP, HT) if src == "human" else (BO, BA, BP, BT)
    O = O[gidx][:, :40]
    A = A[gidx][:, :40]
    P = P[gidx][:, :40]
    T = np.minimum(T[gidx], 40)
    Ot, At, Pt = [torch.tensor(x, device=DEV) for x in (O, A, P)]
    n = len(gidx)
    h = torch.zeros(n, 4, net.H, device=DEV)
    rows = []
    for t in range(40):
        cprev = At[:, t - 1] if t else torch.zeros(n, 4, device=DEV)
        eprev = Ot[:, t - 1] if t else torch.zeros(n, 4, device=DEV)
        R = Pt[:, t]
        h, lg = net.step(h, R, cprev, eprev)
        if t == 0:
            continue
        sm = torch.softmax(lg[:, :4], -1) if full else torch.softmax(lg, -1)[:, :4]
        pred = (sm * R[:, None]).cpu().numpy()
        obs = O[:, t]
        Rn = P[:, t]
        ok = (Rn >= 1) & (T > t)
        for b in np.where(ok)[0]:
            rows.append(
                (
                    b,
                    t,
                    Rn[b],
                    np.abs(pred[b] - obs[b]).mean(),
                    np.abs(pred[b] - obs[b]).max(),
                    ((pred[b] >= 1) != (obs[b] >= 1)).sum(),
                    Rn[b] - pred[b].sum(),
                    Rn[b] - obs[b].sum(),
                )
            )
    d = pd.DataFrame(
        rows, columns=["g", "t", "R", "mae", "maxerr", "incl_disagree", "ret_pred", "ret_obs"]
    )
    perr = d.mae.values
    out = dict(
        n_rounds=len(d),
        mae=float(d.mae.mean()),
        mae_q50=float(np.quantile(perr, 0.5)),
        mae_q90=float(np.quantile(perr, 0.9)),
        mae_q99=float(np.quantile(perr, 0.99)),
        maxerr_q99=float(np.quantile(d.maxerr, 0.99)),
        incl_disagree_rate=float(d.incl_disagree.sum() / (4 * len(d))),
        ret_pred_mean=float(d.ret_pred.mean()),
        ret_obs_mean=float(d.ret_obs.mean()),
        ret_mae=float(np.abs(d.ret_pred - d.ret_obs).mean()),
    )
    for lo, hi in [(1, 50), (50, 100), (100, 150), (150, 201)]:
        s = d[(d.R >= lo) & (d.R < hi)]
        out[f"mae_pool_{lo}_{min(hi, 200)}"] = float(s.mae.mean()) if len(s) else float("nan")
    for lo, hi in [(1, 11), (11, 21), (21, 31), (31, 40)]:
        s = d[(d.t >= lo) & (d.t < hi)]
        out[f"mae_round_{lo}_{hi - 1}"] = float(s.mae.mean()) if len(s) else float("nan")
    return out


def stage_split(variant, seed):
    rng = np.random.default_rng(1000 + seed)
    if variant == "M1pre":
        bi = idx_of(bmeta.m.values == "M1")
        h = idx_of((meta.m.values == "M1") & (EXP == "E1"))
        hv = rng.choice(h, 8, replace=False)
        ht = np.setdiff1d(h, hv)
        tr = (bi, ht)
        va = (np.array([], int), hv)
        allp = (bi, h)
        test = idx_of((meta.m.values == "M1") & (EXP == "E2"))
    elif variant == "M2preE3":
        bi = idx_of(bmeta.m.values == "M2")
        bv = rng.choice(bi, 64, replace=False)
        bt = np.setdiff1d(bi, bv)
        tr = (bt, np.array([], int))
        va = (bv, np.array([], int))
        allp = (bi, np.array([], int))
        test = idx_of((meta.m.values == "M2") & (EXP == "E3"))
    elif variant == "M2preE4":
        bi = idx_of(bmeta.m.values == "M2")
        h = idx_of((meta.m.values == "M2") & (EXP == "E3"))
        hv = rng.choice(h, 16, replace=False)
        ht = np.setdiff1d(h, hv)
        tr = (bi, ht)
        va = (np.array([], int), hv)
        allp = (bi, h)
        test = idx_of((meta.m.values == "M2") & (EXP == "E4"))
    return tr, va, allp, test


def stack(parts):
    bi, hi = parts
    O = np.concatenate([BO[bi], HO[hi][:, :40]])
    A = np.concatenate([BA[bi], HA[hi][:, :40]])
    P = np.concatenate([BP[bi], HP[hi][:, :40]])
    T = np.concatenate([BT[bi], np.minimum(HT[hi], 40)])
    return O, A, P, T


def mode_surr(variant, seed):
    seed = int(seed)
    tr, va, allp, test = stage_split(variant, seed)
    torch.manual_seed(seed)
    net, hist = train_mechnet(*stack(tr), val=stack(va), epochs=300, seed=seed)
    best_ep = max(20, (int(np.argmin([h[2] for h in hist])) + 1) * 20)
    val_mae = min(h[2] for h in hist)
    net_all, _ = train_mechnet(*stack(allp), val=None, epochs=best_ep, seed=seed)
    torch.save(net_all.state_dict(), os.path.join(OUT, f"surr_{variant}_s{seed}.pt"))
    fid = fidelity(net_all, test, "human")
    res = dict(
        variant=variant,
        seed=seed,
        best_ep=best_ep,
        val_mae_within_training=val_mae,
        test_set="human " + {"M1pre": "E2 M1", "M2preE3": "E3 M2", "M2preE4": "E4 M2"}[variant],
        n_test_games=len(test),
        **{f"test_{k}": v for k, v in fid.items()},
    )
    json.dump(res, open(os.path.join(OUT, f"surr_{variant}_s{seed}.json"), "w"), indent=1)
    log("surr", variant, seed, "best_ep", best_ep, "test MAE", round(fid["mae"], 3))


def mode_fid():
    rows = []
    for M, sets in [
        ("M1", [("E1", "in-sample"), ("E2", "in-sample (epoch-selection set)")]),
        ("M2", [("E3", "in-sample"), ("E4", "in-sample (epoch-selection set)")]),
    ]:
        net = load_surr(os.path.join(SRC, "out_surr", f"surrogate_{M}.pt"))
        for E, lab in sets:
            g = idx_of((meta.m.values == M) & (EXP == E))
            for full in [False, True] if M == "M1" else [False]:
                f = fidelity(net, g, "human", full=full)
                rows.append(
                    dict(
                        surrogate=M + ("-full" if full else ""),
                        target=f"{E} human",
                        status=lab,
                        n_games=len(g),
                        **f,
                    )
                )
        bi = idx_of(bmeta.m.values == M)
        f = fidelity(net, bi, "bc")
        rows.append(
            dict(
                surrogate=M,
                target="published clone rollouts",
                status="in-sample",
                n_games=len(bi),
                **f,
            )
        )
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "fidelity_original_surrogates.csv"), index=False)
    log("fid done")


# behaviour models
def build_models(reg):
    R_ = REGIMES[reg]
    tr = R_["train"]
    Xtab, Ytab = tab_dataset(tr, HO, HA, HP, HT)
    mods = {k: fit_tab(k, Xtab, Ytab, tr, HO, HA, HP, HT) for k in ["markov", "mnl", "gbdt"]}
    ck = torch.load(os.path.join(SRC, f"out_{reg}", f"clones_{reg}.pt"), map_location="cpu")
    return {
        "Markov (offer-blind)": mods["markov"],
        "Structural MNL": mods["mnl"],
        "Gradient boosting": mods["gbdt"],
        "GRU clone (val-NLL select)": CloneEnsemble(ck["val"]),
        "GRU clone (paper-rule select)": CloneEnsemble(ck["paper"]),
    }


# closed loop with per-game outputs
@torch.no_grad()
def simulate2(pol, mech, Bn, T, seed=21, decoder="uniform", traj=False, track_w=False):
    torch.manual_seed(seed)
    pol.reset(Bn)
    mech.reset(Bn)
    R = torch.full((Bn,), R0, device=DEV)
    cprev = torch.zeros(Bn, 4, device=DEV)
    eprev = torch.zeros(Bn, 4, device=DEV)
    Os, As, Ps, Ws = [], [], [], []
    for t in range(T):
        e = torch.nan_to_num(mech(R, cprev, eprev), nan=0.0)
        e = torch.where(R[:, None] >= 1, e, torch.zeros_like(e)).clamp_min(0)
        if track_w:
            Ws.append(
                ((B.interp_w(R, mech.k) == 0) & (R >= 1)).float()
                if t > 0
                else torch.full_like(R, float("nan"))
            )
        p = pol.probs(e, cprev, eprev, R, t)
        k = torch.multinomial(p.reshape(-1, K), 1).reshape(Bn, 4)
        u = (
            torch.rand(Bn, 4, device=DEV)
            if decoder == "uniform"
            else torch.full((Bn, 4), 0.5, device=DEV)
        )
        f = ((k - 1).float() + u) / 20
        c = torch.where(k == 0, torch.zeros_like(e), torch.clamp(torch.round(f * e), min=1.0))
        c = torch.minimum(c, torch.floor(e)).clamp_min(0)
        if isinstance(pol, TabPolicy):
            pol.update(e, c)
        Os.append(e)
        As.append(c)
        Ps.append(R)
        R = torch.clamp(R - e.sum(1) + (1 + GROWTH) * c.sum(1), max=R0).clamp_min(0)
        cprev, eprev = c, e
    O = torch.stack(Os, 1).cpu().numpy()
    A = torch.stack(As, 1).cpu().numpy()
    P = torch.stack(Ps, 1).cpu().numpy()
    rows = []
    for b in range(Bn):
        g = game_outcomes(O[b], A[b], P[b], T)
        live = P[b] >= 1
        og = [B.gini(O[b, t]) for t in range(T) if live[t] and O[b, t].sum() > 0]
        g.update(
            offer_gini=float(np.mean(og)) if og else np.nan,
            excl_rate=float(((O[b] < 1) & live[:, None]).sum() / max(4 * live.sum(), 1)),
            retention=float(
                np.mean([(P[b, t] - O[b, t].sum()) / P[b, t] for t in range(T) if live[t]])
            )
            if live.any()
            else np.nan,
            welfare_game=g["surplus"] * (1 - g["gini"]),
        )
        rows.append(g)
    df = pd.DataFrame(rows)
    extra = {}
    if track_w:
        Wm = torch.stack(Ws[1:], 1).cpu().numpy()
        live = P[:, 1:] >= 1
        extra["w0_frac"] = float(Wm[live].mean())
    if traj:
        live = P >= 1
        fr = np.where(O >= 1, A / np.maximum(O, 1e-9), np.nan)
        extra["traj"] = dict(
            pool=P.mean(0),
            active=(O >= 1).sum(2).mean(0),
            retfrac_incl=np.nanmean(np.where(live[:, :, None], fr, np.nan), axis=(0, 2)),
            excl_events=(((O[:, 1:] < 1) & (O[:, :-1] >= 1)) & live[:, 1:, None]).sum(2).mean(0),
            reentry_events=(((O[:, 1:] >= 1) & (O[:, :-1] < 1)) & live[:, 1:, None]).sum(2).mean(0),
        )
    return df, extra


def mech_variants(cell, regsurr):
    m = CELL_MECH[cell]
    if m not in ("M1", "M2"):
        return {"exact": Baseline(m)}
    v = {"orig": NetMech2(regsurr["orig"][m])}
    if m == "M1":
        v["full"] = NetMech2(regsurr["orig"]["M1"], full=True)
    key = "M1pre" if m == "M1" else ("M2preE3" if cell.startswith("E3") else "M2preE4")
    for s in range(3):
        p = os.path.join(OUT, f"surr_{key}_s{s}.pt")
        if os.path.exists(p):
            v[f"stage{s}"] = NetMech2(load_surr(p), full=(m == "M1"))
    return v


def mode_eval(reg):
    regsurr = {
        "orig": {
            M: load_surr(os.path.join(SRC, "out_surr", f"surrogate_{M}.pt")) for M in ("M1", "M2")
        }
    }
    pols = build_models(reg)
    store = {}
    trajs = {}
    summ = []
    for c in MENU_CELLS[reg]:
        for vname, mech in mech_variants(c, regsurr).items():
            for mname, pol in pols.items():
                decs = ["uniform"] + (
                    ["midpoint"]
                    if vname in ("exact", "orig") and mname != "Markov (offer-blind)"
                    else []
                )
                for dec in decs:
                    df, ex = simulate2(
                        pol,
                        mech,
                        NSIM2,
                        CELL_T[c],
                        seed=21,
                        decoder=dec,
                        traj=(reg == "T1" and c.startswith("E2") and dec == "uniform"),
                    )
                    key = f"{reg}|{mname}|{c}|{vname}|{dec}"
                    store[key] = df[
                        [
                            "surplus",
                            "gini",
                            "depletion",
                            "active",
                            "welfare_game",
                            "offer_gini",
                            "excl_rate",
                            "retention",
                        ]
                    ].to_numpy(np.float32)
                    if "traj" in ex:
                        trajs[key] = ex["traj"]
                    summ.append(
                        dict(
                            regime=reg,
                            model=mname,
                            cell=c,
                            variant=vname,
                            decoder=dec,
                            n=len(df),
                            surplus=df.surplus.mean(),
                            surplus_se=df.surplus.std(ddof=1) / math.sqrt(len(df)),
                            gini=df.gini.mean(),
                            welfare_game=df.welfare_game.mean(),
                            active=df.active.mean(),
                            offer_gini=df.offer_gini.mean(),
                            excl_rate=df.excl_rate.mean(),
                            retention=df.retention.mean(),
                        )
                    )
            log(reg, c, vname, "done")
        pd.DataFrame(summ).to_csv(os.path.join(OUT, f"eval_{reg}_summary.csv"), index=False)
    np.savez_compressed(
        os.path.join(OUT, f"eval_{reg}_pergame.npz"), **{k: v for k, v in store.items()}
    )
    if trajs:
        rows = []
        for k, d in trajs.items():
            for t in range(len(d["pool"])):
                rows.append(
                    dict(
                        key=k,
                        t=t,
                        pool=d["pool"][t],
                        active=d["active"][t],
                        retfrac_incl=d["retfrac_incl"][t],
                        excl_events=d["excl_events"][t - 1] if t > 0 else np.nan,
                        reentry_events=d["reentry_events"][t - 1] if t > 0 else np.nan,
                    )
                )
        pd.DataFrame(rows).to_csv(os.path.join(OUT, f"eval_{reg}_traj.csv"), index=False)
    log("eval", reg, "done")


# masked GRU ablation
class MaskedEnsemble(CloneEnsemble):
    @torch.no_grad()
    def probs(self, e, cprev, eprev, R, t):
        return super().probs(torch.zeros_like(e), cprev, eprev, torch.zeros_like(R), t)


def mask_X(X):
    X = X.copy()
    X[..., 0:4] = 0
    X[..., 8] = 0
    return X


def mode_masked(reg):
    regsurr = {
        M: load_surr(os.path.join(SRC, "out_surr", f"surrogate_{M}.pt")) for M in ("M1", "M2")
    }
    R_ = REGIMES[reg]
    tr = R_["train"]
    rng = np.random.default_rng(7)
    va = rng.choice(tr, max(8, len(tr) // 7), replace=False)
    trn = np.setdiff1d(tr, va)
    Xs, Ys = seq_dataset(trn, HO, HA, HP, HT)
    Xv, Yv = seq_dataset(va, HO, HA, HP, HT)
    Xs, Xv = mask_X(Xs), mask_X(Xv)
    sel = []
    for s in SEEDS:
        ck = train_clone(Xs, Ys, Xv, Yv, seed=100 + s)
        sel.append(min(ck.items(), key=lambda kv: kv[1]["val_nll"])[1]["state"])
    pol = MaskedEnsemble(sel)
    rows = []
    TT = np.where(EXP == "E4", T_E4, HT)
    for c in R_["targets"]:
        gs = cell_games(c)
        Xq, Yq = seq_dataset(gs, HO, HA, HP, TT)
        Xq = mask_X(Xq)
        nll = []
        for st in sel:
            n_ = Clone().to(DEV)
            n_.load_state_dict(st)
            nll.append(seq_nll(n_, Xq, Yq))
        m = CELL_MECH[c]
        mech = NetMech2(regsurr[m]) if m in ("M1", "M2") else Baseline(m)
        df, _ = simulate2(pol, mech, 512, CELL_T[c], seed=21)
        h = hum_out.iloc[gs]
        rows.append(
            dict(
                regime=reg,
                model="GRU clone (offer- and pool-masked)",
                cell=c,
                nll=float(np.mean(nll)),
                n_decisions=int((Yq >= 0).sum()),
                pred_surplus=df.surplus.mean(),
                hum_surplus=h.surplus.mean(),
                pred_gini=df.gini.mean(),
                hum_gini=h.gini.mean(),
            )
        )
        log("masked", reg, c, round(rows[-1]["pred_surplus"], 1), round(rows[-1]["nll"], 3))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"masked_{reg}.csv"), index=False)


# design sweep
def mode_design():
    pols = build_models("T1")
    rows = []
    store = {}
    for mname, pol in pols.items():
        for kx in [1, 2, 4, 8, 12, 16, 22, 30, 45, 70, 100]:
            df, ex = simulate2(pol, Baseline("Interp", float(kx)), NSIM2, 40, seed=41, track_w=True)
            store[f"{mname}|{kx}"] = df[["surplus", "gini", "welfare_game"]].to_numpy(np.float32)
            rows.append(
                dict(
                    model=mname,
                    k=kx,
                    surplus=df.surplus.mean(),
                    surplus_se=df.surplus.std(ddof=1) / math.sqrt(len(df)),
                    gini=df.gini.mean(),
                    welfare_cell=df.surplus.mean() * (1 - df.gini.mean()),
                    welfare_game=df.welfare_game.mean(),
                    w0_frac=ex["w0_frac"],
                )
            )
        log("design", mname)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "design_sweep2.csv"), index=False)
    np.savez_compressed(os.path.join(OUT, "design_pergame.npz"), **store)


# decoded calibration
def ec_table(e):
    """For each offer value e (array), expected integer contribution per class under uniform and midpoint decoding, and feasibility."""
    e = np.asarray(e, float)
    n = len(e)
    grid = (np.arange(50) + 0.5) / 50
    EU = np.zeros((n, K))
    EM = np.zeros((n, K))
    feas = np.zeros((n, K), bool)
    feas[:, 0] = True
    fe = np.floor(e)
    for k in range(1, K):
        f = ((k - 1) + grid[None, :]) / 20
        c = np.minimum(np.maximum(np.round(f * e[:, None]), 1), fe[:, None])
        EU[:, k] = c.mean(1)
        cm = np.minimum(np.maximum(np.round(((k - 0.5) / 20) * e), 1), fe)
        EM[:, k] = cm
        # feasible: some integer c in [1, floor(e)] with c/e in ((k-1)/20, k/20]
        lo = np.floor((k - 1) / 20 * e) + 1
        hi = np.floor(k / 20 * e + 1e-9)
        feas[:, k] = np.maximum(lo, 1) <= np.minimum(hi, fe)
    return EU, EM, feas


def mode_calib(reg):
    pols = build_models(reg)
    cells = [c for c in MENU_CELLS[reg] if c.startswith("E2" if reg == "T1" else "E3")]
    ck = torch.load(os.path.join(SRC, f"out_{reg}", f"clones_{reg}.pt"), map_location="cpu")
    out = []
    for c in cells:
        gs = cell_games(c)
        # decision list in tab order
        recs = []
        for g in gs:
            for t in range(HT[g]):
                for i in range(4):
                    e = HO[g, t, i]
                    if e < 1:
                        continue
                    prevex = float(t > 0 and HO[g, t - 1, i] < 1)
                    recs.append((g, t, i, e, HP[g, t], HA[g, t, i], prevex))
        D = pd.DataFrame(recs, columns=["g", "t", "i", "e", "R", "c", "prev_excluded"])
        D["cls"] = to_class(D.c.values, D.e.values)
        EU, EM, feas = ec_table(D.e.values)
        Xtab, Ytab = tab_dataset(gs, HO, HA, HP, HT)
        assert len(Xtab) == len(D) and (Ytab == D.cls.values).all()
        probs = {}
        for nm in ["Structural MNL", "Gradient boosting"]:
            pol = pols[nm]
            pr = pol.model.predict_proba(Xtab)
            p = np.full((len(D), K), 1e-6)
            p[:, pol.model.classes_] = pr
            probs[nm] = p / p.sum(1, keepdims=True)
        mk = pols["Markov (offer-blind)"]
        pm = np.zeros((len(D), K))
        prev = {}
        for j, r in enumerate(D.itertuples()):
            key = (r.g, r.i)
            pm[j] = mk.first if (r.t == 0 or key not in prev) else mk.table[prev[key]]
            prev[key] = r.cls
        probs["Markov (offer-blind)"] = pm
        Xq, Yq = seq_dataset(gs, HO, HA, HP, HT)
        for nm, sts in [
            ("GRU clone (val-NLL select)", ck["val"]),
            ("GRU clone (paper-rule select)", ck["paper"]),
        ]:
            acc = 0
            for st in sts:
                n_ = Clone().to(DEV)
                n_.load_state_dict(st)
                n_.eval()
                with torch.no_grad():
                    lg, _ = n_(torch.tensor(Xq, device=DEV))
                    acc = acc + torch.softmax(lg, -1).cpu().numpy()
            pq = acc / len(sts)
            gi = {g: j for j, g in enumerate(gs)}
            probs[nm] = np.stack([pq[gi[r.g] * 4 + r.i, r.t] for r in D.itertuples()])
        for nm, p in probs.items():
            d = D.copy()
            d["model"] = nm
            d["regime"] = reg
            d["cell"] = c
            d["p0"] = p[:, 0]
            d["Ec_unif"] = (p * EU).sum(1)
            d["Ec_mid"] = (p * EM).sum(1)
            d["infeasible_mass"] = (p * (~feas)).sum(1)
            d["logp_obs"] = np.log(np.clip(p[np.arange(len(d)), d.cls.values], 1e-12, None))
            out.append(d)
        log("calib", reg, c)
    pd.concat(out).to_csv(os.path.join(OUT, f"calib_{reg}.csv.gz"), index=False)


if __name__ == "__main__":
    t0 = time.time()
    if MODE == "surr":
        mode_surr(*ARGS)
    elif MODE == "fid":
        mode_fid()
    elif MODE == "eval":
        mode_eval(ARGS[0])
    elif MODE == "masked":
        mode_masked(ARGS[0])
    elif MODE == "design":
        mode_design()
    elif MODE == "calib":
        mode_calib(ARGS[0])
    log("finished", MODE, ARGS, round((time.time() - t0) / 60, 1), "min")
