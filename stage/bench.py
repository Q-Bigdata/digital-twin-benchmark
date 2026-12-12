# -*- coding: utf-8 -*-
"""Temporally held-out benchmark of behavioural simulators ("digital twins")
for the Koster et al. (2025) common-pool trust game.

Run:  python3 bench.py <outdir> [--quick]
Inputs (same directory): games.npz, meta.csv, bmeta.csv
"""

import os, sys, json, time, math, copy, itertools
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
QUICK = "--quick" in sys.argv
os.makedirs(OUT, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(4)
K = 21  # action classes: 0 = give nothing; k = fraction in ((k-1)/20, k/20]
R0, GROWTH = 200.0, 0.4
NSIM = 128 if QUICK else 512
EPOCHS = 12 if QUICK else 300
CKPTS = [1, 2, 4, 8, 12] if QUICK else [1, 2, 4, 8, 15, 25, 40, 60, 90, 130, 180, 240, 300]
SEEDS = [0, 1] if QUICK else [0, 1, 2, 3]
T_E4 = 25  # Exp. 4 games are scored on their first 25 rounds (common minimum length)
LOG = open(os.path.join(OUT, "log.txt"), "a")


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


# data
D = np.load("games.npz")
meta = pd.read_csv("meta.csv")
bmeta = pd.read_csv("bmeta.csv")
HO, HA, HP, HT = D["O"], D["A"], D["P"], D["T"].astype(int)
BO, BA, BP, BT = D["Ob"], D["Ab"], D["Pb"], D["Tb"].astype(int)
MECH_SHORT = {
    "Equal Baseline": "Equal",
    "Mixed Baseline": "Mixed",
    "Proportional Baseline": "Prop",
    "Interpolating Baseline": "Interp",
    "RL Agent (M1)": "M1",
    "RL Agent (M2)": "M2",
}
meta["m"] = meta.mech.map(MECH_SHORT)
meta["cellid"] = (
    meta.exp + ":" + meta.m + np.where(meta.exp == "E4", ":g" + meta.game.astype(str), "")
)
bmeta["m"] = bmeta.mech.map(MECH_SHORT)


def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if x.sum() <= 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def game_outcomes(O, A, P, T):
    """O,A: [T,4]; P: [T]."""
    O, A, P = O[:T], A[:T], P[:T]
    s = (O - A).sum(0)
    dep = np.where(P < 1)[0]
    dep = int(dep[0]) if len(dep) else T
    return dict(
        surplus=float(s.sum()),
        gini=gini(s),
        depletion=dep / T,
        active=float((O >= 1).sum(1).mean()),
        sustained=float(P[-1] > 1),
    )


OUTC = ["surplus", "gini", "depletion", "active"]
hum_out = []
for i in range(len(meta)):
    T = T_E4 if meta.exp[i] == "E4" else HT[i]
    hum_out.append(game_outcomes(HO[i], HA[i], HP[i], T))
hum_out = pd.DataFrame(hum_out)
hum_out = pd.concat([meta, hum_out], axis=1)
hum_out.to_csv(os.path.join(OUT, "human_outcomes.csv"), index=False)
CELLS = sorted(hum_out.cellid.unique())
CELL_MECH = {c: c.split(":")[1] for c in CELLS}
CELL_T = {c: (T_E4 if c.startswith("E4") else 40) for c in CELLS}


# mechanisms
def interp_w(R, k=22.0):
    return torch.round((R / R0).clamp(0, 1) ** k * 10) / 10


class Baseline:
    def __init__(self, kind, k=22.0):
        self.kind, self.k = kind, k

    def reset(self, B):
        self.t = 0

    def __call__(self, R, cprev, eprev):
        B = R.shape[0]
        if self.t == 0:
            e = (R / 4)[:, None].repeat(1, 4)
        else:
            if self.kind == "Equal":
                w = torch.ones_like(R)
            elif self.kind == "Mixed":
                w = torch.full_like(R, 0.5)
            elif self.kind == "Prop":
                w = torch.zeros_like(R)
            elif self.kind == "Interp":
                w = interp_w(R, self.k)
            elif self.kind == "Random":
                d = torch.distributions.Dirichlet(torch.ones(5, device=R.device)).sample((B,))
                self.t += 1
                return d[:, :4] * R[:, None]
            S = cprev.sum(1, keepdim=True)
            prop = torch.where(S > 0, cprev / S.clamp_min(1e-9), torch.full_like(cprev, 0.25))
            e = w[:, None] * (R / 4)[:, None] + (1 - w)[:, None] * R[:, None] * prop
        self.t += 1
        return e


class MechNet(nn.Module):
    """Permutation-equivariant recurrent surrogate of an RL mechanism (M1/M2).
    Node input: own previous offer, own previous contribution, pool, group means, own contribution share."""

    def __init__(self, H=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(7, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU())
        self.gru = nn.GRUCell(H, H)
        self.node = nn.Sequential(nn.Linear(2 * H, H), nn.ReLU(), nn.Linear(H, 1))
        self.glob = nn.Sequential(nn.Linear(H, H), nn.ReLU(), nn.Linear(H, 1))
        self.H = H

    def feats(self, R, cprev, eprev):
        S = cprev.sum(1, keepdim=True)
        share = torch.where(S > 0, cprev / S.clamp_min(1e-9), torch.full_like(cprev, 0.25))
        Rn = (R / R0)[:, None].expand(-1, 4)
        x = torch.stack(
            [
                eprev / R0,
                cprev / R0,
                Rn,
                eprev.mean(1, keepdim=True).expand(-1, 4) / R0,
                cprev.mean(1, keepdim=True).expand(-1, 4) / R0,
                share,
                (cprev < 0.5).float(),
            ],
            -1,
        )
        return x

    def step(self, h, R, cprev, eprev):
        B = R.shape[0]
        x = self.enc(self.feats(R, cprev, eprev)).reshape(B * 4, -1)
        h = self.gru(x, h.reshape(B * 4, -1)).reshape(B, 4, -1)
        hm = h.mean(1, keepdim=True).expand(-1, 4, -1)
        lo = self.node(torch.cat([h, hm], -1)).squeeze(-1)
        lg = self.glob(h.mean(1))
        return h, torch.cat([lo, lg], -1)  # logits over 4 players + retain


class NetMech:
    def __init__(self, net):
        self.net = net.to(DEV).eval()

    def reset(self, B):
        self.t = 0
        self.h = torch.zeros(B, 4, self.net.H, device=DEV)

    @torch.no_grad()
    def __call__(self, R, cprev, eprev):
        if self.t == 0:
            self.t += 1
            # the first step still updates the memory with the (empty) previous round
            self.h, _ = self.net.step(self.h, R, cprev, eprev)
            return (R / 4)[:, None].repeat(1, 4)
        self.h, lg = self.net.step(self.h, R, cprev, eprev)
        self.t += 1
        return torch.softmax(lg, -1)[:, :4] * R[:, None]


def train_mechnet(O, A, P, T, val=None, epochs=400, seed=0):
    """Supervised surrogate: soft-label cross-entropy on allocation shares (rounds t>=1, pool>=1)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = MechNet().to(DEV)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    O, A, P = [torch.tensor(x, device=DEV) for x in (O, A, P)]
    n, Tm = P.shape
    Tt = torch.tensor(T, device=DEV)
    hist = []
    best = (1e9, None)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=DEV)
        for b0 in range(0, n, 128):
            idx = perm[b0 : b0 + 128]
            B = len(idx)
            h = torch.zeros(B, 4, net.H, device=DEV)
            loss = 0
            cnt = 0
            for t in range(int(Tt[idx].max())):
                if t == 0:
                    cprev = torch.zeros(B, 4, device=DEV)
                    eprev = torch.zeros(B, 4, device=DEV)
                else:
                    cprev, eprev = A[idx, t - 1], O[idx, t - 1]
                R = P[idx, t]
                h, lg = net.step(h, R, cprev, eprev)
                if t == 0:
                    continue
                ok = (R >= 1) & (t < Tt[idx])
                if ok.sum() == 0:
                    continue
                tgt = (
                    torch.cat([O[idx, t], (R - O[idx, t].sum(1)).clamp_min(0)[:, None]], -1)
                    / R.clamp_min(1)[:, None]
                )
                tgt = tgt / tgt.sum(1, keepdim=True).clamp_min(1e-9)
                tgt = torch.where(ok[:, None], tgt, torch.full_like(tgt, 0.2))
                l = -(tgt * F.log_softmax(lg, -1)).sum(1)
                loss = loss + torch.where(ok, l, torch.zeros_like(l)).sum()
                cnt += ok.sum()
            loss = loss / cnt.clamp_min(1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if val is not None and (ep % 20 == 19 or ep == epochs - 1):
            mae = mech_mae(net, *val)
            hist.append((ep, float(loss), mae))
            if mae < best[0]:
                best = (mae, copy.deepcopy(net.state_dict()))
    if val is not None and best[1] is not None:
        net.load_state_dict(best[1])
    return net.eval(), hist


@torch.no_grad()
def mech_mae(net, O, A, P, T):
    """Teacher-forced mean absolute offer error (coins) on rounds t>=1 with pool>=1."""
    net.eval()
    O, A, P = [torch.tensor(x, device=DEV) for x in (O, A, P)]
    n = P.shape[0]
    h = torch.zeros(n, 4, net.H, device=DEV)
    errs = []
    errs_pool = []
    for t in range(int(max(T))):
        cprev = A[:, t - 1] if t else torch.zeros(n, 4, device=DEV)
        eprev = O[:, t - 1] if t else torch.zeros(n, 4, device=DEV)
        R = P[:, t]
        h, lg = net.step(h, R, cprev, eprev)
        if t == 0:
            continue
        ok = (R >= 1) & (torch.tensor(T, device=DEV) > t)
        pred = torch.softmax(lg, -1)[:, :4] * R[:, None]
        errs.append((pred - O[:, t]).abs().mean(1)[ok])
    return float(torch.cat(errs).mean())


# behaviour data
def to_class(c, e):
    """Human reciprocation c (integer coins) given offer e -> class (or -1 if forced)."""
    cls = np.full(c.shape, -1, np.int64)
    ok = e >= 1
    f = np.where(ok, c / np.maximum(e, 1e-9), 0)
    k = np.ceil(f * 20 - 1e-9).astype(np.int64).clip(0, 20)
    k = np.where(c <= 0, 0, np.maximum(k, 1))
    cls[ok] = k[ok]
    return cls


def rot(x, i):
    """Cyclic view with focal player i first (as players saw themselves as player 1)."""
    return np.roll(x, -i, axis=-1)


def seq_dataset(idx, O, A, P, T, shuffle_offers=False, rng=None):
    """Per-player sequences for the GRU: x [N,Tm,10], y [N,Tm] (-1 = masked)."""
    Tm = O.shape[1]
    X, Y = [], []
    src = np.array(idx)
    if shuffle_offers:
        # negative control: pair each game's actions with offers/pool of another random game
        perm = rng.permutation(src)
    for j, g in enumerate(idx):
        go = perm[j] if shuffle_offers else g
        for i in range(4):
            e = rot(O[go], i)
            c = rot(A[g], i)
            R = P[go]
            cprev = np.vstack([np.zeros((1, 4)), c[:-1]])
            x = np.concatenate(
                [e / R0, cprev / R0, R[:, None] / R0, (np.arange(Tm) == 0)[:, None]], 1
            )
            y = to_class(c[:, 0], e[:, 0])
            if shuffle_offers:
                y = to_class(np.minimum(c[:, 0], np.floor(e[:, 0])), e[:, 0])
            y[T[g] :] = -1
            X.append(x)
            Y.append(y)
    return np.array(X, np.float32), np.array(Y, np.int64)


def tab_features(e, cprev, eprev, R, t, hist_mean, hist_n, prevfrac, prevexcl, others_prevfrac):
    """Engineered per-player features (arrays over players)."""
    ei = e[..., 0]
    eq = np.maximum(R / 4, 1e-9)
    Sc = cprev.sum(-1)
    share = np.where(Sc > 0, cprev[..., 0] / np.maximum(Sc, 1e-9), 0.25)
    rank = (e[..., 1:] > ei[..., None]).sum(-1) / 3.0
    f = np.stack(
        [
            ei / R0,
            np.minimum(ei / eq, 4) / 4,
            R / R0,
            prevfrac,
            prevexcl,
            others_prevfrac,
            hist_mean,
            np.minimum(hist_n, 40) / 40,
            (t == 0) * np.ones_like(ei),
            (ei - eprev[..., 0]) / R0,
            share,
            rank,
            cprev[..., 1:].sum(-1) / R0,
            (prevfrac <= 0) * (1 - prevexcl),
            t / 40 * np.ones_like(ei),
        ],
        -1,
    )
    return f


def tab_dataset(idx, O, A, P, T):
    X, Y = [], []
    for g in idx:
        Tg = T[g]
        hm = np.zeros(4)
        hn = np.zeros(4)
        pf = np.zeros(4)
        px = np.ones(4)
        pe = np.zeros(4)
        for t in range(Tg):
            e = O[g, t]
            c = A[g, t]
            R = P[g, t]
            cprev = A[g, t - 1] if t else np.zeros(4)
            eprev = O[g, t - 1] if t else np.zeros(4)
            if t == 0:
                px = np.zeros(4)
            ofr = np.array([(pf.sum() - pf[i]) / 3 for i in range(4)])
            for i in range(4):
                if e[i] < 1:
                    continue
                fe = tab_features(
                    rot(e, i)[None],
                    rot(cprev, i)[None],
                    rot(eprev, i)[None],
                    np.array([R]),
                    t,
                    np.array([hm[i]]),
                    np.array([hn[i]]),
                    np.array([pf[i]]),
                    np.array([px[i]]),
                    np.array([ofr[i]]),
                )
                X.append(fe[0])
                Y.append(to_class(np.array([c[i]]), np.array([e[i]]))[0])
            fr = np.where(e >= 1, c / np.maximum(e, 1e-9), 0)
            hm = np.where(e >= 1, (hm * hn + fr) / np.maximum(hn + 1, 1), hm)
            hn = hn + (e >= 1)
            pf = fr
            px = (e < 1).astype(float)
    return np.array(X, np.float32), np.array(Y, np.int64)


# behaviour models
class Clone(nn.Module):
    """GRU behavioural clone following Koster et al. (FC-FC-GRU-FC-FC-linear, categorical output)."""

    def __init__(self, H=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(10, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.gru = nn.GRU(64, H, batch_first=True)
        self.dec = nn.Sequential(
            nn.Linear(H, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, K)
        )
        self.H = H

    def forward(self, x, h=None):
        z, h = self.gru(self.enc(x), h)
        return self.dec(z), h


def seq_nll(net, X, Y, bs=512):
    net.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for b in range(0, len(X), bs):
            x = torch.tensor(X[b : b + bs], device=DEV)
            y = torch.tensor(Y[b : b + bs], device=DEV)
            lg, _ = net(x)
            m = y >= 0
            if m.sum() == 0:
                continue
            tot += float(F.cross_entropy(lg[m], y[m], reduction="sum"))
            n += int(m.sum())
    return tot / max(n, 1)


def train_clone(Xtr, Ytr, Xva, Yva, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = Clone().to(DEV)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.99)
    ck = {}
    Xt = torch.tensor(Xtr, device=DEV)
    Yt = torch.tensor(Ytr, device=DEV)
    for ep in range(1, EPOCHS + 1):
        net.train()
        perm = torch.randperm(len(Xt), device=DEV)
        for b in range(0, len(Xt), 32):
            i = perm[b : b + 32]
            lg, _ = net(Xt[i])
            m = Yt[i] >= 0
            loss = F.cross_entropy(lg[m], Yt[i][m])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep in CKPTS:
            ck[ep] = dict(state=copy.deepcopy(net.state_dict()), val_nll=seq_nll(net, Xva, Yva))
    return ck


class Policy:
    """Common interface: reset(B), probs(e[B,4], cprev[B,4], eprev[B,4], R[B], t) -> [B,4,K]."""

    pass


class CloneEnsemble(Policy):
    def __init__(self, states, fixed_slots=False):
        self.nets = []
        for s in states:
            n = Clone().to(DEV)
            n.load_state_dict(s)
            n.eval()
            self.nets.append(n)
        self.fixed = fixed_slots

    def reset(self, B):
        M = len(self.nets)
        if self.fixed and M >= 4:
            self.assign = torch.arange(4, device=DEV)[None].repeat(B, 1) % M
        else:
            self.assign = torch.randint(0, M, (B, 4), device=DEV)
        self.h = [torch.zeros(1, B * 4, n.H, device=DEV) for n in self.nets]

    @torch.no_grad()
    def probs(self, e, cprev, eprev, R, t):
        B = e.shape[0]
        xs = []
        for i in range(4):
            er = torch.roll(e, -i, 1)
            cr = torch.roll(cprev, -i, 1)
            xs.append(
                torch.cat(
                    [
                        er / R0,
                        cr / R0,
                        (R / R0)[:, None],
                        torch.full((B, 1), float(t == 0), device=DEV),
                    ],
                    1,
                )
            )
        x = torch.stack(xs, 1).reshape(B * 4, 1, 10)
        out = torch.zeros(B * 4, K, device=DEV)
        a = self.assign.reshape(-1)
        for m, n in enumerate(self.nets):
            lg, self.h[m] = n(x, self.h[m])
            p = torch.softmax(lg[:, 0], -1)
            out = torch.where((a == m)[:, None], p, out)
        return out.reshape(B, 4, K)


class TabPolicy(Policy):
    """Wraps a fitted sklearn classifier (MNL / GBDT) or a Markov/marginal table."""

    def __init__(self, kind, model=None, scaler=None, table=None, first=None):
        self.kind, self.model, self.scaler, self.table, self.first = (
            kind,
            model,
            scaler,
            table,
            first,
        )

    def reset(self, B):
        self.hm = np.zeros((B, 4))
        self.hn = np.zeros((B, 4))
        self.pf = np.zeros((B, 4))
        self.px = np.zeros((B, 4))
        self.pc = np.zeros((B, 4), np.int64)

    def update(self, e, c):
        e = e.cpu().numpy()
        c = c.cpu().numpy()
        fr = np.where(e >= 1, c / np.maximum(e, 1e-9), 0)
        self.hm = np.where(e >= 1, (self.hm * self.hn + fr) / np.maximum(self.hn + 1, 1), self.hm)
        self.hn = self.hn + (e >= 1)
        self.pf = fr
        self.px = (e < 1).astype(float)
        self.pc = np.where(e >= 1, to_class(c, np.maximum(e, 1)), self.pc)

    @torch.no_grad()
    def probs(self, e, cprev, eprev, R, t):
        B = e.shape[0]
        if self.kind == "marginal":
            p = np.broadcast_to(self.table, (B, 4, K)).copy()
        elif self.kind == "markov":
            p = self.first[None, None].repeat(B, 0).repeat(4, 1) if t == 0 else self.table[self.pc]
        else:
            en, cn, epn, Rn = [x.cpu().numpy() for x in (e, cprev, eprev, R)]
            fs = []
            for i in range(4):
                ofr = (self.pf.sum(1) - self.pf[:, i]) / 3
                fs.append(
                    tab_features(
                        rot(en, i),
                        rot(cn, i),
                        rot(epn, i),
                        Rn,
                        t,
                        self.hm[:, i],
                        self.hn[:, i],
                        self.pf[:, i],
                        self.px[:, i],
                        ofr,
                    )
                )
            X = np.stack(fs, 1).reshape(B * 4, -1)
            if self.scaler is not None:
                X = self.scaler.transform(X)
            pr = self.model.predict_proba(X)
            p = np.zeros((B * 4, K))
            p[:, self.model.classes_] = pr
            p = p.reshape(B, 4, K)
        p = np.clip(p, 1e-6, None)
        p /= p.sum(-1, keepdims=True)
        return torch.tensor(p, dtype=torch.float32, device=DEV)


def poly(X):
    return np.concatenate(
        [
            X,
            X**2,
            X[:, [0]] * X[:, [3]],
            X[:, [2]] * X[:, [3]],
            X[:, [1]] * X[:, [5]],
            X[:, [2]] * X[:, [5]],
        ],
        1,
    )


class MNLModel:
    def __init__(self, X, Y):
        self.sc = StandardScaler().fit(poly(X))
        self.m = LogisticRegression(C=1.0, max_iter=3000).fit(self.sc.transform(poly(X)), Y)
        self.classes_ = self.m.classes_

    def predict_proba(self, X):
        return self.m.predict_proba(self.sc.transform(poly(X)))


def fit_tab(kind, Xtab, Ytab, idx, O, A, P, T):
    if kind == "marginal":
        tbl = np.bincount(Ytab, minlength=K) + 0.5
        return TabPolicy("marginal", table=tbl / tbl.sum())
    if kind == "markov":
        tbl = np.full((K, K), 0.5)
        first = np.full(K, 0.5)
        for g in idx:
            prev = None
            for t in range(T[g]):
                cl = to_class(A[g, t], O[g, t])
                for i in range(4):
                    if cl[i] < 0:
                        continue
                    if t == 0:
                        first[cl[i]] += 1
                    elif prev is not None and prev[i] >= 0:
                        tbl[prev[i], cl[i]] += 1
                prev = np.where(cl >= 0, cl, prev if prev is not None else cl)
        return TabPolicy("markov", table=tbl / tbl.sum(1, keepdims=True), first=first / first.sum())
    if kind == "mnl":
        return TabPolicy("mnl", model=MNLModel(Xtab, Ytab))
    if kind == "gbdt":
        m = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=40,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=0,
        ).fit(Xtab, Ytab)
        return TabPolicy("gbdt", model=m)


def tab_nll(pol, Xtab, Ytab):
    if len(Ytab) == 0:
        return float("nan")
    if pol.kind == "marginal":
        return float(-np.log(pol.table[Ytab]).mean())
    if pol.kind == "markov":
        return float("nan")
    pr = pol.model.predict_proba(Xtab)
    p = np.full((len(Ytab), K), 1e-6)
    p[:, pol.model.classes_] = pr
    p = np.clip(p, 1e-6, None)
    p /= p.sum(1, keepdims=True)
    return float(-np.log(p[np.arange(len(Ytab)), Ytab]).mean())


def markov_nll(pol, idx, O, A, P, T):
    tot, n = 0.0, 0
    for g in idx:
        prev = None
        for t in range(T[g]):
            cl = to_class(A[g, t], O[g, t])
            for i in range(4):
                if cl[i] < 0:
                    continue
                p = (
                    pol.first[cl[i]]
                    if (t == 0 or prev is None or prev[i] < 0)
                    else pol.table[prev[i], cl[i]]
                )
                tot -= math.log(max(p, 1e-6))
                n += 1
            prev = np.where(cl >= 0, cl, prev if prev is not None else cl)
    return tot / max(n, 1)


# closed-loop simulation
@torch.no_grad()
def simulate(pol, mech, B, T, seed=0):
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    torch.manual_seed(seed)
    pol.reset(B)
    mech.reset(B)
    R = torch.full((B,), R0, device=DEV)
    cprev = torch.zeros(B, 4, device=DEV)
    eprev = torch.zeros(B, 4, device=DEV)
    Os, As, Ps = [], [], []
    for t in range(T):
        e = torch.nan_to_num(mech(R, cprev, eprev), nan=0.0)
        e = torch.where(R[:, None] >= 1, e, torch.zeros_like(e)).clamp_min(0)
        p = pol.probs(e, cprev, eprev, R, t)
        k = torch.multinomial(p.reshape(-1, K), 1).reshape(B, 4)
        u = torch.rand(B, 4, device=DEV)
        f = ((k - 1).float() + u) / 20
        emax = torch.floor(e)
        c = torch.where(k == 0, torch.zeros_like(e), torch.clamp(torch.round(f * e), min=1.0))
        c = torch.minimum(c, emax).clamp_min(0)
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
    return pd.DataFrame([game_outcomes(O[b], A[b], P[b], T) for b in range(B)])


def mech_for(name, surr):
    if name in ("M1", "M2"):
        return NetMech(surr[name])
    if name.startswith("Interp_k"):
        return Baseline("Interp", float(name.split("k")[1]))
    return Baseline(name)


# scoring helpers
def energy_distance(X, Y):
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)

    def md(a, b):
        return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)).mean()

    return float(2 * md(X, Y) - md(X, X) - md(Y, Y))


def score_cell(sim, hum):
    """sim, hum: DataFrames of per-game outcomes; returns forecast metrics."""
    r = {}
    n = len(hum)
    for o in OUTC + ["sustained"]:
        r[f"pred_{o}"] = float(sim[o].mean())
        r[f"hum_{o}"] = float(hum[o].mean())
    # predictive interval for the mean of n groups (resampling simulated games)
    rng = np.random.default_rng(0)
    bm = np.array([sim.surplus.values[rng.integers(0, len(sim), n)].mean() for _ in range(2000)])
    lo, hi = np.quantile(bm, [0.05, 0.95])
    r["pi90_lo"], r["pi90_hi"] = float(lo), float(hi)
    r["covered90"] = float(lo <= hum.surplus.mean() <= hi)
    # human sampling SE
    r["hum_surplus_se"] = float(hum.surplus.std(ddof=1) / math.sqrt(n))
    sc = np.array(
        [400.0, 0.1, 0.3, 0.8]
    )  # fixed outcome scales for the standardised energy distance
    r["energy"] = energy_distance(sim[OUTC].values[:512] / sc, hum[OUTC].values / sc)
    return r


# regimes
def idx_of(q):
    return np.where(q)[0]


EXP = meta.exp.values
REGIMES = {
    "T1": dict(train=idx_of(EXP == "E1"), targets=[c for c in CELLS if not c.startswith("E1")]),
    "T2": dict(
        train=idx_of(np.isin(EXP, ["E1", "E2"])),
        targets=[c for c in CELLS if c[:2] in ("E3", "E4")],
    ),
    "T3": dict(
        train=idx_of(np.isin(EXP, ["E1", "E2", "E3"])),
        targets=[c for c in CELLS if c.startswith("E4")],
    ),
}
pool13 = idx_of(np.isin(EXP, ["E1", "E2", "E3"]))
rng0 = np.random.default_rng(12345)
folds = (
    rng0.permutation(pool13) % 5
)  # Preserve the first random draw so the next permutation reproduces the published folds.
fold_id = np.zeros(len(meta), int) - 1
perm = rng0.permutation(pool13)
for j, g in enumerate(perm):
    fold_id[g] = j % 5
for f in range(5):
    REGIMES[f"CV{f}"] = dict(
        train=idx_of((fold_id >= 0) & (fold_id != f)),
        test_games=idx_of(fold_id == f),
        targets=[c for c in CELLS if c[:2] in ("E1", "E2", "E3")],
    )
for m in ["Equal", "Mixed", "Prop", "Interp", "M1", "M2"]:
    tr = idx_of(np.isin(EXP, ["E1", "E2", "E3"]) & (meta.m.values != m))
    REGIMES[f"LOMO_{m}"] = dict(
        train=tr, targets=[c for c in CELLS if c[:2] in ("E1", "E2", "E3") and CELL_MECH[c] == m]
    )
if QUICK:
    REGIMES = {k: v for k, v in REGIMES.items() if k in ("T1", "CV0", "LOMO_Interp")}


def cell_games(c, test_games=None):
    g = idx_of(hum_out.cellid.values == c)
    if test_games is not None:
        g = np.intersect1d(g, test_games)
    return g


# main
def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def main():
    t0 = time.time()
    if "--regime" in sys.argv:
        surr = {}
        for M in ("M1", "M2"):
            n_ = MechNet()
            n_.load_state_dict(
                torch.load(os.path.join(arg("--surrdir"), f"surrogate_{M}.pt"), map_location="cpu")
            )
            surr[M] = n_.to(DEV).eval()
        run_regimes(surr, [arg("--regime")], t0)
        return
    # ---------- mechanism surrogates
    surr = {}
    mech_rows = []
    for M, bm, hm_train, hm_val in [("M1", "M1", ["E1"], ["E2"]), ("M2", "M2", ["E3"], ["E4"])]:
        bi = idx_of(bmeta.m.values == bm)
        htr = idx_of((meta.m.values == M) & np.isin(EXP, hm_train))
        hva = idx_of((meta.m.values == M) & np.isin(EXP, hm_val))
        pad = lambda X, T: X[:, :40] if X.shape[1] >= 40 else X
        Otr = np.concatenate([BO[bi], HO[htr][:, :40]])
        Atr = np.concatenate([BA[bi], HA[htr][:, :40]])
        Ptr = np.concatenate([BP[bi], HP[htr][:, :40]])
        Ttr = np.concatenate([BT[bi], np.minimum(HT[htr], 40)])
        val = (HO[hva][:, :40], HA[hva][:, :40], HP[hva][:, :40], np.minimum(HT[hva], 40))
        ep = 60 if QUICK else 300
        net, hist = train_mechnet(Otr, Atr, Ptr, Ttr, val=val, epochs=ep)
        mae_val = mech_mae(net, *val)
        mae_tr = mech_mae(
            net, HO[htr][:, :40], HA[htr][:, :40], HP[htr][:, :40], np.minimum(HT[htr], 40)
        )
        # final surrogate: all logged decisions of this mechanism
        hall = idx_of(meta.m.values == M)
        Oall = np.concatenate([Otr, HO[hva][:, :40]])
        Aall = np.concatenate([Atr, HA[hva][:, :40]])
        Pall = np.concatenate([Ptr, HP[hva][:, :40]])
        Tall = np.concatenate([Ttr, np.minimum(HT[hva], 40)])
        best_ep = max(20, (int(np.argmin([h[2] for h in hist])) + 1) * 20) if hist else ep
        net_all, _ = train_mechnet(Oall, Aall, Pall, Tall, val=None, epochs=best_ep)
        surr[M] = net_all
        mech_rows.append(
            dict(
                mech=M,
                n_bc=len(bi),
                n_hum_train=len(htr),
                n_hum_val=len(hva),
                mae_val=mae_val,
                mae_train_hum=mae_tr,
                best_epoch=best_ep,
                mean_offer_val=float(np.mean(HO[hva][:, 1:40][HP[hva][:, 1:40] >= 1])),
            )
        )
        torch.save(net_all.state_dict(), os.path.join(OUT, f"surrogate_{M}.pt"))
        log(
            "surrogate",
            M,
            "val MAE",
            round(mae_val, 3),
            "train-hum MAE",
            round(mae_tr, 3),
            "best_ep",
            best_ep,
        )
    pd.DataFrame(mech_rows).to_csv(os.path.join(OUT, "surrogates.csv"), index=False)
    if "--surrogates-only" in sys.argv:
        log("surrogates done")
        return
    run_regimes(surr, list(REGIMES), t0)


def run_regimes(surr, regs, t0):
    fc_rows, nll_rows, ck_rows, design_rows, sel_rows = [], [], [], [], []
    for reg in regs:
        R_ = REGIMES[reg]
        tr = R_["train"]
        rng = np.random.default_rng(7)
        va = rng.choice(tr, max(8, len(tr) // 7), replace=False)
        trn = np.setdiff1d(tr, va)
        test_games = R_.get("test_games")
        targets = R_["targets"]
        log("regime", reg, "train games", len(tr), "targets", targets)
        # ------------ tabular models
        Xtab, Ytab = tab_dataset(tr, HO, HA, HP, HT)
        models = {}
        for kind in ["marginal", "markov", "mnl", "gbdt"]:
            models[kind] = fit_tab(kind, Xtab, Ytab, tr, HO, HA, HP, HT)
        # ------------ GRU clones
        Xs, Ys = seq_dataset(trn, HO, HA, HP, HT)
        Xv, Yv = seq_dataset(va, HO, HA, HP, HT)
        cks = {}
        for s in SEEDS:
            cks[s] = train_clone(Xs, Ys, Xv, Yv, seed=100 + s)
        # selection rules
        val_sel = [min(cks[s].items(), key=lambda kv: kv[1]["val_nll"])[1]["state"] for s in SEEDS]
        last_sel = [cks[s][CKPTS[-1]]["state"] for s in SEEDS]
        cand = [(s, ep, d) for s in SEEDS for ep, d in cks[s].items()]
        sc = []
        for s, ep, d in cand:
            pol = CloneEnsemble([d["state"]])
            base = np.mean(
                [
                    simulate(pol, Baseline(b), 128, 40, seed=11).surplus.mean()
                    for b in ["Prop", "Mixed", "Equal"]
                ]
            )
            rnd = simulate(pol, Baseline("Random"), 128, 40, seed=11).surplus.mean()
            sc.append((s, ep, base, rnd, d["val_nll"]))
        scd = pd.DataFrame(
            sc, columns=["seed", "epoch", "base_surplus", "random_surplus", "val_nll"]
        )
        z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
        scd["paper_score"] = z(scd.base_surplus) - z(scd.random_surplus)
        scd["regime"] = reg
        sel_rows.append(scd)
        top = scd.sort_values("paper_score", ascending=False).head(4)
        paper_sel = [cks[int(r.seed)][int(r.epoch)]["state"] for r in top.itertuples()]
        # negative control: offer-shuffled clone
        if reg.startswith("T"):
            Xsh, Ysh = seq_dataset(
                trn, HO, HA, HP, HT, shuffle_offers=True, rng=np.random.default_rng(3)
            )
            Xvsh, Yvsh = seq_dataset(
                va, HO, HA, HP, HT, shuffle_offers=True, rng=np.random.default_rng(4)
            )
            cks_sh = train_clone(Xsh, Ysh, Xvsh, Yvsh, seed=999)
            shuf_sel = [min(cks_sh.items(), key=lambda kv: kv[1]["val_nll"])[1]["state"]]
        pols = {
            "Null (marginal)": models["marginal"],
            "Markov (offer-blind)": models["markov"],
            "Structural MNL": models["mnl"],
            "Gradient boosting": models["gbdt"],
            "GRU clone (val-NLL select)": CloneEnsemble(val_sel),
            "GRU clone (paper-rule select)": CloneEnsemble(paper_sel),
            "GRU clone (last ckpt)": CloneEnsemble(last_sel),
        }
        if reg.startswith("T"):
            pols["GRU clone (offer-shuffled control)"] = CloneEnsemble(shuf_sel)
        # ------------ action-level NLL on the targets (teacher forced)
        for c in targets:
            gs = cell_games(c, test_games)
            if len(gs) == 0:
                continue
            Xc, Yc = tab_dataset(gs, HO, HA, HP, np.where(EXP == "E4", T_E4, HT))
            Xq, Yq = seq_dataset(gs, HO, HA, HP, np.where(EXP == "E4", T_E4, HT))
            row = dict(regime=reg, cell=c)
            row["Null (marginal)"] = tab_nll(models["marginal"], Xc, Yc)
            row["Markov (offer-blind)"] = markov_nll(
                models["markov"], gs, HO, HA, HP, np.where(EXP == "E4", T_E4, HT)
            )
            row["Structural MNL"] = tab_nll(models["mnl"], Xc, Yc)
            row["Gradient boosting"] = tab_nll(models["gbdt"], Xc, Yc)
            for nm, sel in [
                ("GRU clone (val-NLL select)", val_sel),
                ("GRU clone (paper-rule select)", paper_sel),
                ("GRU clone (last ckpt)", last_sel),
            ]:
                vals = []
                for st in sel:
                    n_ = Clone().to(DEV)
                    n_.load_state_dict(st)
                    vals.append(seq_nll(n_, Xq, Yq))
                row[nm] = float(np.mean(vals))
            if reg.startswith("T"):
                n_ = Clone().to(DEV)
                n_.load_state_dict(shuf_sel[0])
                row["GRU clone (offer-shuffled control)"] = seq_nll(n_, Xq, Yq)
            row["n_decisions"] = int((Yc >= 0).sum())
            nll_rows.append(row)
        # ------------ closed-loop forecasts
        for nm, pol in pols.items():
            for c in targets:
                gs = cell_games(c, test_games)
                if len(gs) == 0:
                    continue
                sim = simulate(pol, mech_for(CELL_MECH[c], surr), NSIM, CELL_T[c], seed=21)
                r = score_cell(sim, hum_out.iloc[gs])
                r.update(regime=reg, model=nm, cell=c, n_hum=len(gs))
                fc_rows.append(r)
        # ------------ H1: every checkpoint as its own simulator (4-copy self-play)
        if reg in ("T1", "T2"):
            for s, ep, d in cand:
                pol = CloneEnsemble([d["state"]])
                for c in targets:
                    if c.startswith("E4") and not c.endswith("g1"):
                        continue
                    gs = cell_games(c)
                    sim = simulate(pol, mech_for(CELL_MECH[c], surr), 256, CELL_T[c], seed=31)
                    Xq, Yq = seq_dataset(gs, HO, HA, HP, np.where(EXP == "E4", T_E4, HT))
                    n_ = Clone().to(DEV)
                    n_.load_state_dict(d["state"])
                    ck_rows.append(
                        dict(
                            regime=reg,
                            seed=s,
                            epoch=ep,
                            val_nll=d["val_nll"],
                            cell=c,
                            target_nll=seq_nll(n_, Xq, Yq),
                            pred_surplus=float(sim.surplus.mean()),
                            hum_surplus=float(hum_out.iloc[gs].surplus.mean()),
                        )
                    )
        # ------------ design task: interpolating exponent (T1 only)
        if reg == "T1":
            for nm, pol in pols.items():
                for kx in [1, 2, 4, 8, 12, 16, 22, 30, 45, 70, 100]:
                    sim = simulate(pol, Baseline("Interp", float(kx)), NSIM, 40, seed=41)
                    design_rows.append(
                        dict(
                            model=nm,
                            k=kx,
                            surplus=float(sim.surplus.mean()),
                            gini=float(sim.gini.mean()),
                        )
                    )
                for b in ["Prop", "M1"]:
                    sim = simulate(pol, mech_for(b, surr), NSIM, 40, seed=41)
                    design_rows.append(
                        dict(
                            model=nm,
                            k=b,
                            surplus=float(sim.surplus.mean()),
                            gini=float(sim.gini.mean()),
                        )
                    )
        # checkpoint to disk after every regime
        pd.DataFrame(fc_rows).to_csv(os.path.join(OUT, "forecasts.csv"), index=False)
        pd.DataFrame(nll_rows).to_csv(os.path.join(OUT, "action_nll.csv"), index=False)
        pd.DataFrame(ck_rows).to_csv(os.path.join(OUT, "checkpoints.csv"), index=False)
        pd.DataFrame(design_rows).to_csv(os.path.join(OUT, "design_k.csv"), index=False)
        pd.concat(sel_rows).to_csv(os.path.join(OUT, "selection_scores.csv"), index=False)
        # keep the T-regime clone weights for downstream local use
        if reg.startswith("T"):
            torch.save(dict(val=val_sel, paper=paper_sel), os.path.join(OUT, f"clones_{reg}.pt"))
        log("done", reg, "elapsed min", round((time.time() - t0) / 60, 1))
    log("ALL DONE", round((time.time() - t0) / 60, 1))


if __name__ == "__main__":
    main()
