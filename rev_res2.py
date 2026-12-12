# -*- coding: utf-8 -*-
"""Evaluate simulation robustness, calibration and surrogate fidelity.

Read the simulation results in remote_outputs/ after running rev_local.py.
Write decision, ablation and trajectory tables to analysis2/."""

exec(open("rev_load.py", encoding="utf-8").read())
O = "remote_outputs/"
os.makedirs("analysis2", exist_ok=True)
R3 = {}
rng = np.random.default_rng(20261025)
NB = 2000
q = lambda x: (float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975)))
COLS = [
    "surplus",
    "gini",
    "depletion",
    "active",
    "welfare_game",
    "offer_gini",
    "excl_rate",
    "retention",
]
E = pd.concat(
    [pd.read_csv(O + f"eval_{r}_summary.csv") for r in ["T1", "T2", "T3"]], ignore_index=True
)
PG = {}
for r in ["T1", "T2", "T3"]:
    z = np.load(O + f"eval_{r}_pergame.npz")
    PG.update({k: z[k] for k in z.keys()})
key = lambda reg, mod, cell, var, dec: f"{reg}|{mod}|{cell}|{var}|{dec}"
MECH_CELLS = {"E2:M1", "E3:M2", "E4:M2:g1"}

# (1) Agreement between estimates from 2,048 and 512 simulated games
F = FC[FC.regime.isin(["T1", "T2", "T3"])][["regime", "model", "cell", "pred_surplus"]]
base = E[(E.decoder == "uniform") & E.variant.isin(["orig", "exact"])][
    ["regime", "model", "cell", "surplus", "surplus_se"]
]
m = F.merge(base, on=["regime", "model", "cell"])
d = m.surplus - m.pred_surplus
R3["rerun_vs_first"] = dict(
    n=int(len(m)),
    median_abs=float(d.abs().median()),
    max_abs=float(d.abs().max()),
    max_abs_pct=float((d.abs() / m.pred_surplus).max() * 100),
    median_se_2048=float(m.surplus_se.median()),
    implied_se_512=float(m.surplus_se.median() * 2),
)
m.assign(diff=d).to_csv("analysis2/rerun_vs_first_round.csv", index=False)

# (2) decision robustness: simulator MC bootstrap x surrogate variant
HUM = H.copy()
HUM["cell"] = HUM.apply(
    lambda r: f"{r.exp}:{r.m}" + (f":g{int(r.game)}" if r.exp == "E4" else ""), axis=1
)
hs = HUM.groupby("cell").agg(S=("surplus", "mean"), G=("gini", "mean"))
hs["sen"] = hs.S * (1 - hs.G)
MENUS = {
    "E2": ("T1", ["E2:Prop", "E2:Interp", "E2:M1"]),
    "E3": ("T2", ["E3:Interp", "E3:M2"]),
    "E4g1": ("T3", ["E4:Prop:g1", "E4:M2:g1"]),
}
HB = {
    (mn, cr): hs.loc[cells, "S" if cr == "surplus" else "sen"].idxmax()
    for mn, (_, cells) in MENUS.items()
    for cr in ["surplus", "sen"]
}
rows = []
for mn, (reg, cells) in MENUS.items():
    for mod in SIMS:
        for var in ["orig", "stage0", "stage1", "stage2"]:
            arrs = []
            for c in cells:
                v = "exact" if c not in MECH_CELLS else var
                k = key(reg, mod, c, v, "uniform")
                if k not in PG:
                    arrs = None
                    break
                arrs.append(PG[k])
            if arrs is None:
                continue
            boots = []
            for a in arrs:
                ii = rng.integers(0, len(a), (NB, len(a)))
                boots.append((a[:, 0].astype(float)[ii].mean(1), a[:, 1].astype(float)[ii].mean(1)))
            for cr in ["surplus", "sen"]:

                def val(a):
                    return (
                        a[:, 0].mean(0)
                        if cr == "surplus"
                        else a[:, 0].mean(0) * (1 - a[:, 1].mean(0))
                    )

                pt = np.array([val(a) for a in arrs])
                pick = cells[int(pt.argmax())]
                bv = np.stack([s if cr == "surplus" else s * (1 - g) for s, g in boots], 1)
                bp = np.bincount(bv.argmax(1), minlength=len(cells)).astype(float)
                srt = np.sort(pt)[::-1]
                rows.append(
                    dict(
                        menu=mn,
                        criterion=cr,
                        regime=reg,
                        model=mod,
                        variant=var,
                        pick=pick,
                        human_best=HB[(mn, cr)],
                        correct=pick == HB[(mn, cr)],
                        margin=float(srt[0] - srt[1]),
                        freq_pick_correct=float(bp[cells.index(HB[(mn, cr)])] / NB),
                    )
                )
DS = pd.DataFrame(rows)
DS.to_csv("analysis2/decision_robustness.csv", index=False)
agg = (
    DS.groupby(["menu", "criterion", "model"])
    .agg(
        orig_pick=("pick", lambda s: s.iloc[0]),
        human_best=("human_best", "first"),
        variants_correct=("correct", "sum"),
        n_variants=("correct", "size"),
        mc_freq_correct_orig=("freq_pick_correct", lambda s: s.iloc[0]),
        mc_freq_correct_min=("freq_pick_correct", "min"),
        mc_freq_correct_max=("freq_pick_correct", "max"),
    )
    .reset_index()
)
agg["status"] = np.where(
    agg.mc_freq_correct_min >= 0.9,
    "robustly correct",
    np.where(agg.mc_freq_correct_max <= 0.1, "robustly wrong", "unresolved"),
)
agg.to_csv("analysis2/decision_robustness_summary.csv", index=False)
R3["decision_status_counts"] = {
    "|".join(k): v
    for k, v in agg.groupby(["menu", "criterion"])
    .status.value_counts()
    .unstack(fill_value=0)
    .to_dict("index")
    .items()
}

# (3) surrogate fidelity: original vs stage-restricted
fid = pd.read_csv(O + "fidelity_original_surrogates.csv")
st = pd.DataFrame([json.load(open(f)) for f in sorted(glob.glob(O + "surr_*.json"))])
R3["surr_stage"] = (
    st.groupby("variant")
    .agg(
        test_mae_min=("test_mae", "min"),
        test_mae_max=("test_mae", "max"),
        incl_dis_max=("test_incl_disagree_rate", "max"),
        ret_mae_max=("test_ret_mae", "max"),
        test_set=("test_set", "first"),
    )
    .reset_index()
    .to_dict("records")
)
R3["surr_orig"] = fid[
    ["surrogate", "target", "status", "mae", "incl_disagree_rate", "ret_pred_mean", "ret_obs_mean"]
].to_dict("records")
st.to_csv("analysis2/surrogate_stage_fidelity.csv", index=False)
ret = E[E.cell.isin(["E2:M1"]) & E.variant.isin(["orig", "full"])]
R3["M1_retention"] = dict(
    max_abs_retention=float(ret.retention.abs().max()),
    max_full_vs_orig=float(
        ret.pivot_table(index=["regime", "model"], columns="variant", values="surplus")
        .diff(axis=1)
        .iloc[:, -1]
        .abs()
        .max()
    ),
)
sv = E[E.cell.isin(list(MECH_CELLS)) & (E.decoder == "uniform")].pivot_table(
    index=["regime", "model", "cell"], columns="variant", values="surplus"
)
sv["stage_max_dev"] = sv[["stage0", "stage1", "stage2"]].sub(sv["orig"], axis=0).abs().max(1)
sv["stage_max_dev_pct"] = sv.stage_max_dev / sv.orig * 100
sv.reset_index().to_csv("analysis2/stage_pure_forecasts.csv", index=False)
R3["stage_dev"] = dict(
    median_pct=float(sv.stage_max_dev_pct.median()), max_pct=float(sv.stage_max_dev_pct.max())
)

# (4) decoder sensitivity
dc = (
    E[E.variant.isin(["orig", "exact"])]
    .pivot_table(index=["regime", "model", "cell"], columns="decoder", values="surplus")
    .dropna()
)
dc["pct"] = (dc.midpoint - dc.uniform) / dc.uniform * 100
R3["decoder"] = dict(
    n=int(len(dc)), median_pct=float(dc.pct.median()), max_abs_pct=float(dc.pct.abs().max())
)
dch = []
for mn, (reg, cells) in MENUS.items():
    for mod in SIMS:
        for cr in ["surplus", "sen"]:
            picks = []
            for dec in ["uniform", "midpoint"]:
                s = E[
                    (E.regime == reg)
                    & (E.model == mod)
                    & (E.decoder == dec)
                    & E.cell.isin(cells)
                    & E.variant.isin(["orig", "exact"])
                ]
                if len(s) != len(cells):
                    break
                v = s.surplus if cr == "surplus" else s.surplus * (1 - s.gini)
                picks.append(s.cell.values[int(np.argmax(v.values))])
            if len(picks) == 2:
                dch.append(
                    dict(
                        menu=mn,
                        crit=cr,
                        model=mod,
                        uniform=picks[0],
                        midpoint=picks[1],
                        same=picks[0] == picks[1],
                    )
                )
dch = pd.DataFrame(dch)
dch.to_csv("analysis2/decoder_decisions.csv", index=False)
R3["decoder"]["decisions_compared"] = int(len(dch))
R3["decoder"]["decisions_changed"] = int((~dch.same).sum())
R3["decoder"]["changed"] = dch[~dch.same].to_dict("records")

# (5) masked-input ablation
MK = pd.concat([pd.read_csv(O + f"masked_{r}.csv") for r in ["T1", "T2", "T3"]], ignore_index=True)
MKl = MK[MK.apply(lambda r: latest[r.cell] == r.regime, axis=1)].copy()


def tau_of(df, pred="pred_surplus", hum="hum_surplus"):
    return float(stats.kendalltau(df[pred], df[hum])[0])


MKl["bias"] = (MKl.pred_surplus - MKl.hum_surplus) / MKl.hum_surplus * 100
gr = FC[
    (FC.model == "GRU clone (val-NLL select)")
    & FC.apply(lambda r: r.cell in latest and latest[r.cell] == r.regime, axis=1)
]
gr = gr.set_index("cell").loc[MKl.cell]
first = MKl.cell.str.match(r"E[23]:|E4:.*:g1")
R3["masked"] = dict(
    tau_all=tau_of(MKl),
    tau_first=tau_of(MKl[first]),
    tau_E2E3=tau_of(MKl[MKl.cell.str.match("E[23]")]),
    mean_bias_E2E3=float(MKl[MKl.cell.str.match("E[23]")].bias.mean()),
    mabs_E2E3=float(MKl[MKl.cell.str.match("E[23]")].bias.abs().mean()),
    nll_weighted=float((MKl.nll * MKl.n_decisions).sum() / MKl.n_decisions.sum()),
    gru_tau_all=tau_of(gr.reset_index()),
)
mn_ok = []
for mn, (reg, cells) in MENUS.items():
    s = MK[(MK.regime == reg) & MK.cell.isin(cells)]
    for cr in ["surplus", "sen"]:
        v = s.pred_surplus if cr == "surplus" else s.pred_surplus * (1 - s.pred_gini)
        mn_ok.append(
            dict(menu=mn, crit=cr, pick=s.cell.values[int(np.argmax(v.values))], human=HB[(mn, cr)])
        )
R3["masked"]["decisions"] = mn_ok
MKl.to_csv("analysis2/masked_ablation.csv", index=False)
# within-menu correct pairs for masked
pairs = []
for mn, (reg, cells) in list(MENUS.items()) + [
    ("E4g2", ("T3", ["E4:Prop:g2", "E4:M2:g2"])),
    ("E4g3", ("T3", ["E4:Prop:g3", "E4:M2:g3"])),
]:
    s = MKl.set_index("cell")
    for i in range(len(cells)):
        for j in range(i + 1, len(cells)):
            a, b = cells[i], cells[j]
            pairs.append(
                np.sign(s.loc[a, "pred_surplus"] - s.loc[b, "pred_surplus"])
                == np.sign(s.loc[a, "hum_surplus"] - s.loc[b, "hum_surplus"])
            )
R3["masked"]["within_menu_pairs_correct"] = (
    f"{int(sum(pairs[:5]))}/5 first-game menus; {int(sum(pairs))}/{len(pairs)} all"
)

# (6) stratified conditional calibration (teacher forced, held-out)
cal = []
for r in ["T1", "T2"]:
    C = pd.read_csv(O + f"calib_{r}.csv.gz")
    C = C[C.e >= 1]
    C["offer_bin"] = pd.cut(
        C.e, [1, 10, 25, 50, 1e9], right=False, labels=["1-10", "10-25", "25-50", "50+"]
    )
    C["pool_bin"] = pd.cut(
        C.R, [0, 50, 100, 150, 1e9], right=False, labels=["<50", "50-100", "100-150", "150+"]
    )
    C["zero"] = (C.c < 0.5).astype(float)
    for strat in ["offer_bin", "pool_bin", "prev_excluded"]:
        g = (
            C.groupby(["model", "cell", strat], observed=True)
            .agg(
                n=("c", "size"),
                obs_c=("c", "mean"),
                pred_unif=("Ec_unif", "mean"),
                pred_mid=("Ec_mid", "mean"),
                obs_zero=("zero", "mean"),
                pred_zero=("p0", "mean"),
                infeasible=("infeasible_mass", "mean"),
            )
            .reset_index()
        )
        g = g.rename(columns={strat: "level"})
        g["stratum"] = strat
        g["regime"] = r
        cal.append(g)
    ov = C.groupby("model").apply(
        lambda g: pd.Series(
            dict(
                n=len(g),
                obs_c=g.c.mean(),
                pred_unif=g.Ec_unif.mean(),
                pred_mid=g.Ec_mid.mean(),
                obs_zero=g.zero.mean(),
                pred_zero=g.p0.mean(),
                infeasible=g.infeasible_mass.mean(),
            )
        ),
        include_groups=False,
    )
    R3[f"calib_overall_{r}"] = ov.round(4).reset_index().to_dict("records")
CAL = pd.concat(cal, ignore_index=True)
CAL["level"] = CAL.level.astype(str)
CAL["err_unif_pct"] = (CAL.pred_unif - CAL.obs_c) / CAL.obs_c * 100
CAL.to_csv("analysis2/calibration_stratified.csv", index=False)
big = CAL[CAL.n >= 200]
R3["calib_strata"] = dict(
    n_strata=int(len(big)),
    max_abs_err_pct=float(big.err_unif_pct.abs().max()),
    median_abs_err_pct=float(big.err_unif_pct.abs().median()),
    worst=big.reindex(big.err_unif_pct.abs().sort_values(ascending=False).index)
    .head(5)[
        ["regime", "model", "cell", "stratum", "level", "n", "obs_c", "pred_unif", "err_unif_pct"]
    ]
    .round(2)
    .to_dict("records"),
)
pz = CAL[(CAL.stratum == "prev_excluded")]
R3["calib_reentry"] = (
    pz.groupby(["regime", "model", "level"])[["obs_c", "pred_unif", "obs_zero", "pred_zero"]]
    .mean()
    .round(3)
    .reset_index()
    .to_dict("records")
)

# (7) design-exponent sweep with MC uncertainty
DSW = pd.read_csv(O + "design_sweep2.csv")
zd = np.load(O + "design_pergame.npz")
drows = []
for mod, g in DSW.groupby("model"):
    kbest = int(g.loc[g.surplus.idxmax(), "k"])
    for k in g.k:
        a = zd[f"{mod}|{int(k)}"]
        b = zd[f"{mod}|{kbest}"]
        diff = a[:, 0].mean() - b[:, 0].mean()
        se = np.sqrt(a[:, 0].var(ddof=1) / len(a) + b[:, 0].var(ddof=1) / len(b))
        drows.append(
            dict(
                model=mod,
                k=int(k),
                surplus=float(a[:, 0].mean()),
                diff_vs_best=float(diff),
                se_diff=float(se),
                within_2se=bool(abs(diff) <= 2 * se),
                gini=float(a[:, 1].mean()),
                sen_cell=float(a[:, 0].mean() * (1 - a[:, 1].mean())),
                w0_frac=float(g.set_index("k").loc[k, "w0_frac"]),
                k_best=kbest,
            )
        )
DD = pd.DataFrame(drows)
DD.to_csv("analysis2/design_sweep_uncertainty.csv", index=False)
R3["design"] = {
    mod: dict(
        k_best_surplus=int(g.k_best.iloc[0]),
        k_plateau=[int(x) for x in g[g.within_2se].k],
        k_best_sen=int(g.loc[g.sen_cell.idxmax(), "k"]),
        w0_at_22=float(g.set_index("k").loc[22, "w0_frac"]),
        range_pred_mean_k8_100=[float(g[g.k >= 8].surplus.min()), float(g[g.k >= 8].surplus.max())],
    )
    for mod, g in DD.groupby("model")
}

# (8) E2 trajectories (simulated vs human)
TR = pd.read_csv(O + "eval_T1_traj.csv")
TR[["regime", "model", "cell", "variant", "decoder"]] = TR.key.str.split("|", expand=True)
TR = TR[TR.decoder == "uniform"]
hrows = []
for c in ["E2:Prop", "E2:Interp", "E2:M1"]:
    idx = HUM.index[HUM.cell == c]
    for t in range(40):
        P = HP[idx, t]
        Oo = HO[idx, t]
        A = HA[idx, t]
        live = P >= 1
        fr = np.where(Oo >= 1, A / np.maximum(Oo, 1e-9), np.nan)
        hrows.append(
            dict(
                cell=c,
                t=t,
                pool=float(P.mean()),
                active=float((Oo >= 1).sum(1).mean()),
                retfrac_incl=float(np.nanmean(fr[live])) if live.any() else np.nan,
            )
        )
HT2 = pd.DataFrame(hrows)
HT2["model"] = "Human"
TRJ = pd.concat(
    [TR[["model", "cell", "t", "pool", "active", "retfrac_incl"]], HT2], ignore_index=True
)
TRJ.to_csv("analysis2/E2_trajectories.csv", index=False)
tm = TRJ.pivot_table(index=["cell", "t"], columns="model", values="pool")
R3["traj_pool_mae"] = {
    mod: float((tm[mod] - tm["Human"]).abs().mean()) for mod in tm.columns if mod != "Human"
}
ta = TRJ.pivot_table(index=["cell", "t"], columns="model", values="active")
R3["traj_active_mae"] = {
    mod: float((ta[mod] - ta["Human"]).abs().mean()) for mod in ta.columns if mod != "Human"
}

json.dump(R3, open("analysis2/rev_numbers_remote.json", "w"), indent=1, default=str)
print("ok")
