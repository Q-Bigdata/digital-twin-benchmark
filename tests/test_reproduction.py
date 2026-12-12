"""Check the outputs of python run_figures.py against the archived benchmark."""

from pathlib import Path
import unittest

import pandas as pd
from pandas.testing import assert_frame_equal

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "analysis2"
OUTPUT = ROOT / "output" / "reproduction"
TABLES = OUTPUT / "analysis2"
FIGURES = (
    "Fig1_design",
    "Fig2_forecasts",
    "Fig3_fit_vs_outcomes",
    "Fig4_decisions",
    "Fig5_shifts",
    "Fig6_design",
    "EDFig1_standardized_errors",
    "EDFig2_decision_robustness",
    "EDFig3_calibration",
    "EDFig4_E2_trajectories",
    "EDFig5_objective_sweeps",
)


class ReproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (OUTPUT / "run_timings.json").is_file():
            raise FileNotFoundError("Run python run_figures.py before checking the outputs.")

    def test_sample(self):
        games = pd.read_csv(ROOT / "stage" / "meta.csv")
        self.assertEqual(len(games), 680)
        self.assertEqual(games["lid"].nunique(), 520)
        self.assertEqual(4 * games["T"].sum(), 97688)

    def test_figures(self):
        for stem in FIGURES:
            for extension, header in (("pdf", b"%PDF-"), ("png", b"\x89PNG\r\n\x1a\n")):
                path = OUTPUT / "figs2" / f"{stem}.{extension}"
                with self.subTest(figure=path.name):
                    with path.open("rb") as stream:
                        self.assertEqual(stream.read(len(header)), header)
                    self.assertGreater(path.stat().st_size, 1024)

    def test_tables(self):
        # Figure 5 reads a prepared input. The summary has its own schema check below.
        excluded = {"carry_forward_signed.csv", "decision_robustness_summary.csv"}
        tables = [p for p in REFERENCE.glob("*.csv") if p.name not in excluded]
        self.assertEqual(len(tables), 20)
        for reference in sorted(tables):
            with self.subTest(table=reference.name):
                assert_frame_equal(
                    pd.read_csv(TABLES / reference.name),
                    pd.read_csv(reference),
                    check_exact=False,
                    rtol=1e-7,
                    atol=1e-9,
                )

    def test_decision_summary(self):
        # The archive uses shorter mechanism names and more detailed status categories.
        filename = "decision_robustness_summary.csv"
        keys = ["menu", "criterion", "model"]
        reference = pd.read_csv(REFERENCE / filename).set_index(keys).sort_index()
        result = pd.read_csv(TABLES / filename).set_index(keys).sort_index()
        self.assertEqual(len(result), 30)
        self.assertTrue(result.index.is_unique)
        result = result.rename(
            columns={
                "orig_pick": "pick_orig",
                "variants_correct": "n_variants_correct",
                "mc_freq_correct_orig": "p_correct_orig",
                "mc_freq_correct_min": "p_correct_min",
                "mc_freq_correct_max": "p_correct_max",
            }
        )
        for column in ("pick_orig", "human_best"):
            result[column] = result[column].str.split(":").str[1]
        result["stable"] = result["status"].eq("robustly correct")
        reference["stable"] = reference["status"].eq("correct, stable")
        assert_frame_equal(
            result.drop(columns="status").sort_index(axis=1),
            reference.drop(columns=["status", "margin_orig"]).sort_index(axis=1),
            check_exact=False,
            rtol=1e-7,
            atol=1e-9,
        )


if __name__ == "__main__":
    unittest.main()
