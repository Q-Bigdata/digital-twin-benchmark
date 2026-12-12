# Load the game arrays from stage/ and the baseline tables from analysis/.
import os, json, math, glob
import numpy as np, pandas as pd
from scipy import stats

D = np.load("stage/games.npz")
HO, HA, HP, HT = D["O"], D["A"], D["P"], D["T"].astype(int)
meta = pd.read_csv("stage/meta.csv")
MS = {
    "Equal Baseline": "Equal",
    "Mixed Baseline": "Mixed",
    "Proportional Baseline": "Prop",
    "Interpolating Baseline": "Interp",
    "RL Agent (M1)": "M1",
    "RL Agent (M2)": "M2",
}
meta["m"] = meta.mech.map(MS)
H = pd.read_csv("analysis/human_game_outcomes.csv")
FC = pd.read_csv("analysis/forecasts_all_regimes.csv")
NLL = pd.read_csv("analysis/action_nll.csv")
CK = pd.read_csv("analysis/checkpoint_forecasts.csv")
CKS = pd.read_csv("analysis/checkpoint_summary.csv")
SEL = pd.read_csv("analysis/selection_scores.csv")
DK = pd.read_csv("analysis/design_exponent.csv")
DEC2 = pd.read_csv("analysis/decision_regret.csv")
VS = pd.read_csv("analysis/validation_scheme_comparison.csv")
PB = pd.read_csv("analysis/published_clone_forecasts.csv")
TAU = pd.read_csv("analysis/temporal_summary_by_model.csv")
CF = pd.read_csv("analysis/carry_forward_baseline.csv")
SUR = pd.read_csv("analysis/mechanism_surrogates.csv")
PBc = PB.copy()
PBc["regime"] = PBc.model.map({"Published clones (BC1)": "T0", "Published clones (BC2)": "T2pub"})
latest = {
    c: ("T1" if c.startswith("E2") else "T2" if c.startswith("E3") else "T3")
    for c in FC[FC.regime == "T1"].cell.unique()
}
SIMS = [
    "Structural MNL",
    "Gradient boosting",
    "GRU clone (val-NLL select)",
    "GRU clone (paper-rule select)",
    "Markov (offer-blind)",
]
ENS = SIMS[:4]
assert len(H) == 680 and HO.shape[0] == 680
