# -*- coding: utf-8 -*-
"""Estimate uncertainty, rank models and evaluate behavioural controls.

Read the baseline data with rev_load.py and write tables and summary statistics
to analysis2/."""

exec(open("rev_load.py", encoding="utf-8").read())
os.makedirs("analysis2", exist_ok=True)
rng = np.random.default_rng(20261024)
NB = 4000
R2 = {}
q = lambda x: (float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975)))

# (a) E4 repeated-session contrasts (cluster = group)
e4 = (
    H[H.exp == "E4"].pivot_table(index=["m", "lid"], columns="game", values="surplus").reset_index()
)
M2g = e4[e4.m == "M2"][[1, 2, 3]].values
Pg = e4[e4.m == "Prop"][[1, 2, 3]].values
pred = FC[(FC.regime == "T3") & FC.model.isin(ENS)]
pred_adv = float(
    pred[pred.cell == "E4:M2:g1"].pred_surplus.mean()
    - pred[pred.cell == "E4:Prop:g1"].pred_surplus.mean()
)
bs = []
for b in range(NB):
    a = M2g[rng.integers(0, len(M2g), len(M2g))]
    p = Pg[rng.integers(0, len(Pg), len(Pg))]
    bs.append(
        (
            (a[:, 2] - a[:, 0]).mean(),
            (p[:, 2] - p[:, 0]).mean(),
            (a[:, 2] - a[:, 0]).mean() - (p[:, 2] - p[:, 0]).mean(),
            a[:, 2].mean() - p[:, 2].mean(),
            a[:, 0].mean() - p[:, 0].mean(),
        )
    )
bs = np.array(bs)
dM = M2g[:, 2] - M2g[:, 0]
dP = Pg[:, 2] - Pg[:, 0]
adv3 = M2g[:, 2].mean() - Pg[:, 2].mean()
adv1 = M2g[:, 0].mean() - Pg[:, 0].mean()
R2["E4"] = dict(
    M2_change=float(dM.mean()),
    M2_change_ci=q(bs[:, 0]),
    Prop_change=float(dP.mean()),
    Prop_change_ci=q(bs[:, 1]),
    interaction=float(dM.mean() - dP.mean()),
    interaction_ci=q(bs[:, 2]),
    adv_g1=float(adv1),
    adv_g1_ci=q(bs[:, 4]),
    adv_g3=float(adv3),
    adv_g3_ci=q(bs[:, 3]),
    pred_adv=pred_adv,
    ratio_g3=float(adv3 / pred_adv),
    ratio_ci=q(bs[:, 3] / pred_adv),
    frac_groups_M2_up=float((dM > 0).mean()),
    frac_groups_P_down=float((dP < 0).mean()),
)
# behavioural components of the E4 trajectories (per game, first 25 rounds)
rows = []
for (lid, m, game), g in H[H.exp == "E4"].groupby(["lid", "m", "game"]):
    i = g.index[0]
    T = 25
    O, A, P = HO[i, :T], HA[i, :T], HP[i, :T]
    live = P >= 1
    fr = np.where(O >= 1, A / np.maximum(O, 1e-9), np.nan)
    rows.append(
        dict(
            lid=lid,
            m=m,
            game=game,
            surplus=float((O - A).sum()),
            offers=float(O.sum()),
            ret_frac_incl=float(np.nanmean(fr[live])),
            active=float((O >= 1).sum(1).mean()),
            depleted=float((P < 1).any()),
            mean_pool=float(P.mean()),
        )
    )
E4C = pd.DataFrame(rows)
E4C.to_csv("analysis2/E4_game_components.csv", index=False)
R2["E4_components"] = (
    E4C.groupby(["m", "game"])[
        ["surplus", "offers", "ret_frac_incl", "active", "depleted", "mean_pool"]
    ]
    .mean()
    .round(3)
    .reset_index()
    .to_dict("records")
)

# (b) human uncertainty in decisions and welfare aggregation
MENUS2 = [
    ("E2", ["E2:Prop", "E2:Interp", "E2:M1"]),
    ("E3", ["E3:Interp", "E3:M2"]),
    ("E4g1", ["E4:Prop:g1", "E4:M2:g1"]),
    ("E4g3", ["E4:Prop:g3", "E4:M2:g3"]),
]
hum = {c: H[H.cellid == c][["surplus", "gini"]].to_numpy(float) for _, cs in MENUS2 for c in cs}
BOOT = {}
for c, x in hum.items():
    xs = x[rng.integers(0, len(x), (NB, len(x)))]
    BOOT[c] = dict(
        S=xs[:, :, 0].mean(1), G=xs[:, :, 1].mean(1), Wg=(xs[:, :, 0] * (1 - xs[:, :, 1])).mean(1)
    )
pt = {
    c: dict(S=x[:, 0].mean(), G=x[:, 1].mean(), Wg=(x[:, 0] * (1 - x[:, 1])).mean())
    for c, x in hum.items()
}
obj = lambda d, o: (
    d["S"] if o == "surplus" else (d["S"] * (1 - d["G"]) if o == "sen_cell" else d["Wg"])
)
rows = []
for name, cs in MENUS2:
    for o in ["surplus", "sen_cell", "sen_group"]:
        V = np.stack([obj(BOOT[c], o) for c in cs], 1)
        best = V.max(1)
        vpt = np.array([obj(pt[c], o) for c in cs])
        jb = int(vpt.argmax())
        for j, c in enumerate(cs):
            rb = (best - V[:, j]) / best * 100
            r = dict(
                menu=name,
                objective=o,
                option=c.split(":")[1],
                point_value=vpt[j],
                point_regret=(vpt.max() - vpt[j]) / vpt.max() * 100,
                regret_ci_lo=np.quantile(rb, 0.025),
                regret_ci_hi=np.quantile(rb, 0.975),
                p_zero_regret=(rb <= 1e-9).mean(),
                sel_freq=(V.argmax(1) == j).mean(),
            )
            if j != jb:
                dl = V[:, jb] - V[:, j]
                r.update(
                    diff_vs_best=vpt[jb] - vpt[j],
                    diff_ci_lo=np.quantile(dl, 0.025),
                    diff_ci_hi=np.quantile(dl, 0.975),
                )
            rows.append(r)
RG = pd.DataFrame(rows)
RG.to_csv("analysis2/regret_uncertainty_human.csv", index=False)


# simulator recommendations and regret (with CI) for each menu/objective; published clones for E2/E3
def preds(cs, reg, pubreg):
    out = {}
    for m in SIMS:
        s = FC[(FC.regime == reg) & (FC.model == m) & FC.cell.isin(cs)].set_index("cell")
        out[m] = {c: (s.loc[c, "pred_surplus"], s.loc[c, "pred_gini"]) for c in cs}
    if pubreg:
        s = PBc[(PBc.regime == pubreg) & PBc.cell.isin(cs)].set_index("cell")
        out["Published clones"] = {c: (s.loc[c, "pred_surplus"], s.loc[c, "pred_gini"]) for c in cs}
    return out


PR = {
    "E2": preds(["E2:Prop", "E2:Interp", "E2:M1"], "T1", "T0"),
    "E3": preds(["E3:Interp", "E3:M2"], "T2", "T2pub"),
    "E4g1": preds(["E4:Prop:g1", "E4:M2:g1"], "T3", None),
}
PR["E4g3"] = {m: {c.replace("g1", "g3"): v for c, v in d.items()} for m, d in PR["E4g1"].items()}

# (c) welfare-weight and Gini-cap sweeps
lam_rows, cap_rows = [], []
for name, cs in [("E2", ["E2:Prop", "E2:Interp", "E2:M1"]), ("E3", ["E3:Interp", "E3:M2"])]:
    for lam in np.round(np.linspace(0, 1.5, 31), 2):
        V = np.stack([BOOT[c]["S"] * (1 - lam * BOOT[c]["G"]) for c in cs], 1)
        vpt = np.array([pt[c]["S"] * (1 - lam * pt[c]["G"]) for c in cs])
        row = dict(
            menu=name,
            lam=lam,
            human_best=cs[int(vpt.argmax())].split(":")[1],
            human_sel_freq=float((V.argmax(1) == int(vpt.argmax())).mean()),
        )
        for m, pp in PR[name].items():
            pick = max(cs, key=lambda c: pp[c][0] * (1 - lam * pp[c][1]))
            row[m] = pick.split(":")[1]
            row[m + "_regret"] = (vpt.max() - vpt[cs.index(pick)]) / vpt.max() * 100
        lam_rows.append(row)
    for cap in np.round(np.arange(0.15, 0.401, 0.01), 2):
        hf = [c for c in cs if pt[c]["G"] <= cap]
        hbest = max(hf, key=lambda c: pt[c]["S"]) if hf else min(cs, key=lambda c: pt[c]["G"])
        row = dict(
            menu=name,
            cap=cap,
            human_best=hbest.split(":")[1],
            **{f"P_feasible_{c.split(':')[1]}": float((BOOT[c]["G"] <= cap).mean()) for c in cs},
        )
        sel = []
        for b in range(NB):
            f = [c for c in cs if BOOT[c]["G"][b] <= cap]
            sel.append(
                max(f, key=lambda c: BOOT[c]["S"][b])
                if f
                else min(cs, key=lambda c: BOOT[c]["G"][b])
            )
        row["human_sel_freq"] = float(np.mean([s == hbest for s in sel]))
        for m, pp in PR[name].items():
            f = [c for c in cs if pp[c][1] <= cap]
            pick = max(f, key=lambda c: pp[c][0]) if f else min(cs, key=lambda c: pp[c][1])
            row[m] = pick.split(":")[1]
            row[m + "_regret"] = (pt[hbest]["S"] - pt[pick]["S"]) / pt[hbest]["S"] * 100
        cap_rows.append(row)
LAM = pd.DataFrame(lam_rows)
CAP = pd.DataFrame(cap_rows)
LAM.to_csv("analysis2/welfare_weight_sweep.csv", index=False)
CAP.to_csv("analysis2/gini_cap_sweep.csv", index=False)
for name, (a, b) in [("E2", ("E2:M1", "E2:Interp")), ("E3", ("E3:M2", "E3:Interp"))]:
    f = lambda Sa, Ga, Sb, Gb: (Sa - Sb) / (Sa * Ga - Sb * Gb)
    Sa, Ga, Sb, Gb = BOOT[a]["S"], BOOT[a]["G"], BOOT[b]["S"], BOOT[b]["G"]
    dom_b = (Sb >= Sa) & (Gb <= Ga)
    lam_b = f(Sa, Ga, Sb, Gb)[~dom_b]
    R2[f"lamstar_{name}"] = dict(
        human=float(f(pt[a]["S"], pt[a]["G"], pt[b]["S"], pt[b]["G"])),
        human_ci_excl_dominance=q(lam_b),
        frac_boot_alt_dominates=float(dom_b.mean()),
        sims={m: float(f(pp[a][0], pp[a][1], pp[b][0], pp[b][1])) for m, pp in PR[name].items()},
    )
    C = CAP[CAP.menu == name]
    R2[f"cap_agreement_{name}"] = {m: float((C[m] == C.human_best).mean()) for m in PR[name]}
    L = LAM[(LAM.menu == name) & (LAM.lam <= 1.0)]
    R2[f"lam_agreement_{name}"] = {m: float((L[m] == L.human_best).mean()) for m in PR[name]}

# (d) ranking and coverage variants
rk = []
for m in SIMS + ["Null (marginal)", "GRU clone (offer-shuffled control)"]:
    sub = pd.concat(
        [FC[(FC.model == m) & (FC.cell == c) & (FC.regime == latest[c])] for c in latest]
    ).set_index("cell")
    g1 = [c for c in sub.index if not (c.startswith("E4") and not c.endswith("g1"))]
    e23 = [c for c in sub.index if c[:2] in ("E2", "E3")]
    pairs = corr = 0
    for cs in [
        ["E2:Prop", "E2:Interp", "E2:M1"],
        ["E3:Interp", "E3:M2"],
        ["E4:Prop:g1", "E4:M2:g1"],
        ["E4:Prop:g2", "E4:M2:g2"],
        ["E4:Prop:g3", "E4:M2:g3"],
    ]:
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                pairs += 1
                corr += int(
                    np.sign(sub.loc[cs[i], "pred_surplus"] - sub.loc[cs[j], "pred_surplus"])
                    == np.sign(sub.loc[cs[i], "hum_surplus"] - sub.loc[cs[j], "hum_surplus"])
                )
    cov = sub.covered90
    rk.append(
        dict(
            model=m,
            tau_all11=stats.kendalltau(sub.pred_surplus, sub.hum_surplus).statistic,
            tau_first_games7=stats.kendalltau(
                sub.loc[g1].pred_surplus, sub.loc[g1].hum_surplus
            ).statistic,
            tau_E2E3_5=stats.kendalltau(
                sub.loc[e23].pred_surplus, sub.loc[e23].hum_surplus
            ).statistic,
            within_menu_pairs=f"{corr}/{pairs}",
            cover_all=f"{int(cov.sum())}/{len(cov)}",
            cover_E2E3=f"{int(cov.loc[e23].sum())}/5",
            cover_E4g1=f"{int(cov.loc[['E4:Prop:g1', 'E4:M2:g1']].sum())}/2",
            cover_E4g23=f"{int(cov.loc[['E4:Prop:g2', 'E4:M2:g2', 'E4:Prop:g3', 'E4:M2:g3']].sum())}/4",
            mean_abs_rel_err=float(
                ((sub.pred_surplus - sub.hum_surplus).abs() / sub.hum_surplus).mean()
            ),
            mean_abs_rel_err_E2E3=float(
                (
                    (sub.loc[e23].pred_surplus - sub.loc[e23].hum_surplus).abs()
                    / sub.loc[e23].hum_surplus
                ).mean()
            ),
            bias=float(((sub.pred_surplus - sub.hum_surplus) / sub.hum_surplus).mean()),
        )
    )
RK = pd.DataFrame(rk)
RK.to_csv("analysis2/ranking_coverage_variants.csv", index=False)

# (e) checkpoints: per seed, leave-one-seed-out, mixed vs homogeneous
ckr = []
for reg in ["T1", "T2"]:
    d = CKS[CKS.regime == reg]
    for s in sorted(d.seed.unique()):
        ds = d[d.seed == s].sort_values("epoch")
        late = ds[ds.epoch >= 40]
        v = ds.loc[ds.val_nll.idxmin()]
        ckr.append(
            dict(
                regime=reg,
                seed=str(s),
                rho_all_epochs=stats.spearmanr(ds.target_nll, ds.mae).statistic,
                rho_epoch_ge40=stats.spearmanr(late.target_nll, late.mae).statistic,
                n=len(late),
                val_selected_epoch=int(v.epoch),
                val_selected_mae_pct=v.mae / 10,
                val_selected_bias_pct=v.bias / 10,
                val_selected_wrong_choice=bool(v.regret_pct > 0),
                late_mae_min_pct=late.mae.min() / 10,
                late_mae_max_pct=late.mae.max() / 10,
            )
        )
    for s in sorted(d.seed.unique()):
        dd = d[(d.seed != s) & (d.target_nll < 2.6)]
        ckr.append(
            dict(
                regime=reg,
                seed=f"leave out {s}",
                rho_all_epochs=stats.spearmanr(dd.target_nll, dd.mae).statistic,
                n=len(dd),
            )
        )
    vs = [d[d.seed == s].sort_values("val_nll").iloc[0] for s in sorted(d.seed.unique())]
    ckc = CK[CK.regime == reg]
    hom = (
        pd.concat([ckc[(ckc.seed == v.seed) & (ckc.epoch == v.epoch)] for v in vs])
        .groupby("cell")
        .pred_surplus.mean()
    )
    mix = (
        FC[(FC.regime == reg) & (FC.model == "GRU clone (val-NLL select)")]
        .set_index("cell")
        .pred_surplus.reindex(hom.index)
    )
    hs_ = ckc.groupby("cell").hum_surplus.first().reindex(hom.index)
    R2[f"mixed_vs_homog_{reg}"] = dict(
        homog_mae_pct=float((hom - hs_).abs().mean() / 10),
        mixed_mae_pct=float((mix - hs_).abs().mean() / 10),
        mean_abs_diff=float((mix - hom).abs().mean()),
    )
CKR = pd.DataFrame(ckr)
CKR.to_csv("analysis2/checkpoint_seed_analysis.csv", index=False)

# (f) NLL weighting
nl = pd.concat([NLL[(NLL.cell == c) & (NLL.regime == latest[c])] for c in latest])
mods = [c for c in nl.columns if c not in ("regime", "cell", "n_decisions")]
CB = pd.DataFrame(
    {
        "decision_weighted": nl[mods].multiply(nl.n_decisions, axis=0).sum() / nl.n_decisions.sum(),
        "cell_balanced": nl[mods].mean(),
        "E2E3_cell_balanced": nl[nl.cell.str[:2].isin(["E2", "E3"])][mods].mean(),
    }
)
CB.to_csv("analysis2/nll_weighting.csv")

# (g) offer-shuffled control diagnostics (replicates bench.seq_dataset)
EXP = meta.exp.values


def to_class(c, e):
    cls = np.full(c.shape, -1, np.int64)
    ok = e >= 1
    f = np.where(ok, c / np.maximum(e, 1e-9), 0)
    k = np.ceil(f * 20 - 1e-9).astype(np.int64).clip(0, 20)
    k = np.where(c <= 0, 0, np.maximum(k, 1))
    cls[ok] = k[ok]
    return cls


sh_rows = []
for reg, exps in [("T1", ["E1"]), ("T2", ["E1", "E2"]), ("T3", ["E1", "E2", "E3"])]:
    tr = np.where(np.isin(EXP, exps))[0]
    r7 = np.random.default_rng(7)
    va = r7.choice(tr, max(8, len(tr) // 7), replace=False)
    trn = np.setdiff1d(tr, va)
    perm = np.random.default_rng(3).permutation(trn)
    yo, ys, clip, forced, n = [], [], 0, 0, 0
    pers_o = pers_s = 0
    pers_n_o = pers_n_s = 0
    for j, g in enumerate(trn):
        go = perm[j]
        T = HT[g]
        for i in range(4):
            c = HA[g, :T, i]
            e_own = HO[g, :T, i]
            e_sub = (
                HO[go, :T, i] if HT[go] >= T else np.r_[HO[go, : HT[go], i], np.zeros(T - HT[go])]
            )
            a = to_class(c, e_own)
            cs = np.minimum(c, np.floor(e_sub))
            b = to_class(cs, e_sub)
            clip += int(((c > np.floor(e_sub)) & (e_sub >= 1)).sum())
            forced += int(((e_sub < 1) & (e_own >= 1)).sum())
            n += int((e_own >= 1).sum())
            yo.append(a[a >= 0])
            ys.append(b[b >= 0])
            for arr, key in [(a, "o"), (b, "s")]:
                v = arr[arr >= 0]
                if len(v) > 1:
                    if key == "o":
                        pers_o += int((v[1:] == v[:-1]).sum())
                        pers_n_o += len(v) - 1
                    else:
                        pers_s += int((v[1:] == v[:-1]).sum())
                        pers_n_s += len(v) - 1
    yo = np.concatenate(yo)
    ys = np.concatenate(ys)
    po = np.bincount(yo, minlength=21) / len(yo)
    ps = np.bincount(ys, minlength=21) / len(ys)
    # pool-consistency: fraction of rounds where the substituted pool is inconsistent with the actual contributions
    sh_rows.append(
        dict(
            regime=reg,
            n_decisions_original=n,
            clip_rate=clip / n,
            forced_zero_rate=forced / n,
            n_targets_original=len(yo),
            n_targets_shuffled=len(ys),
            zero_class_original=po[0],
            zero_class_shuffled=ps[0],
            top_class_original=po[20],
            top_class_shuffled=ps[20],
            total_variation=0.5 * np.abs(po - ps).sum(),
            persistence_original=pers_o / pers_n_o,
            persistence_shuffled=pers_s / pers_n_s,
        )
    )
SH = pd.DataFrame(sh_rows)
SH.to_csv("analysis2/shuffled_control_diagnostics.csv", index=False)

# (h) descriptive behaviour in E2 (and comparison cells)
rows = []
for c in ["E1:Prop", "E1:M1", "E2:Prop", "E2:Interp", "E2:M1", "E3:Interp", "E3:M2"]:
    for i in np.where(H.cellid.values == c)[0]:
        T = HT[i]
        O, A, P = HO[i, :T], HA[i, :T], HP[i, :T]
        live = P >= 1
        fr = np.where(O >= 1, A / np.maximum(O, 1e-9), np.nan)
        excl = (O[1:] < 1) & (O[:-1] >= 1) & live[1:, None]
        reent = (O[1:] >= 1) & (O[:-1] < 1) & live[1:, None] & live[:-1, None]
        # return fraction in the round of re-entry
        rf_re = fr[1:][reent]
        rows.append(
            dict(
                cell=c,
                lid=H.lid.values[i],
                surplus=H.surplus.values[i],
                active=float((O >= 1).sum(1).mean()),
                mean_pool=float(P.mean()),
                rounds_live=float(live.sum()),
                ret_frac_incl=float(np.nanmean(fr[live])),
                excl_events=float(excl.sum()),
                reentry_events=float(reent.sum()),
                ret_frac_reentry=float(np.nanmean(rf_re)) if len(rf_re) else np.nan,
                zero_return_rate=float(np.nanmean((A[O >= 1] == 0))),
                w0_rounds=float(np.mean(np.round((P[1:][live[1:]] / 200) ** 22, 1) == 0))
                if c.endswith("Interp")
                else np.nan,
            )
        )
BEH = pd.DataFrame(rows)
BEH.to_csv("analysis2/behaviour_by_game.csv", index=False)
bsum = []
for c, g in BEH.groupby("cell"):
    r = dict(cell=c, n=len(g))
    for col in [
        "surplus",
        "active",
        "mean_pool",
        "ret_frac_incl",
        "excl_events",
        "reentry_events",
        "ret_frac_reentry",
        "zero_return_rate",
        "w0_rounds",
    ]:
        x = g[col].dropna().values
        if len(x) == 0:
            continue
        bm = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
        r[col] = x.mean()
        r[col + "_ci"] = q(bm)
    bsum.append(r)
BS = pd.DataFrame(bsum)
BS.to_csv("analysis2/behaviour_summary.csv", index=False)

# (i) carry-forward comparisons with uncertainty and comparability labels
COMP = {
    "E2:Prop": ("E1:Prop", 40, "changed: written explanation added in E2"),
    "E2:M1": ("E1:M1", 40, "changed: goal-only description added in E2"),
    "E3:Interp": ("E2:Interp", 40, "matched mechanism and explanation text; new cohort"),
    "E4:Prop:g1": (
        "E2:Prop",
        25,
        "changed: expanded sustainability instruction, announced random horizon, three-game session",
    ),
    "E4:M2:g1": ("E3:M2", 25, "changed: announced random horizon, three-game session"),
}
cf_rows = []
for tgt, (src, T, note) in COMP.items():
    si = np.where(H.cellid.values == src)[0]
    ti = np.where(H.cellid.values == tgt)[0]
    sv = np.array([(HO[i, :T] - HA[i, :T]).sum() for i in si])
    tv = H.surplus.values[ti]
    sims = FC[
        (FC.regime == latest[tgt]) & (FC.cell == tgt) & FC.model.isin(ENS)
    ].pred_surplus.values
    bcf, bsim = [], []
    for b in range(NB):
        s_ = sv[rng.integers(0, len(sv), len(sv))].mean()
        t_ = tv[rng.integers(0, len(tv), len(tv))].mean()
        bcf.append(abs(s_ - t_) / t_ * 100)
        bsim.append(np.mean(np.abs(sims - t_) / t_ * 100))
    bcf = np.array(bcf)
    bsim = np.array(bsim)
    cf_rows.append(
        dict(
            target=tgt,
            source=src,
            comparability=note,
            human=tv.mean(),
            carry_forward=sv.mean(),
            cf_abs_err_pct=abs(sv.mean() - tv.mean()) / tv.mean() * 100,
            cf_ci=q(bcf),
            sim_abs_err_pct=float(np.mean(np.abs(sims - tv.mean()) / tv.mean() * 100)),
            sim_ci=q(bsim),
            p_sim_better=float((bsim < bcf).mean()),
            ranksum_p=float(stats.mannwhitneyu(sv, tv).pvalue),
        )
    )
CF2 = pd.DataFrame(cf_rows)
CF2.to_csv("analysis2/carry_forward_comparability.csv", index=False)
json.dump(R2, open("analysis2/rev_numbers.json", "w"), indent=1, default=float)
print("ok")
