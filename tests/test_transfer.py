"""Synthetic checks for downstream target withholding and anchor summaries."""

import unittest

import numpy as np
import pandas as pd

from transfer import evaluate_downstream as evaluation


def example(surface="PE"):
    fold = dict(surface=surface, queries=300, raw_rmse=5.0, raw_r2=0.0, oracle_offset_rmse=4.0)
    common = dict(surface=surface, base_pred_col="predicted_score")
    rows = [dict(common, K=0, method="zero_shot", RMSE=5.0, N_query=300, R2=0.0)]
    for k in evaluation.BUDGETS:
        for repeat in evaluation.REPEATS:
            for method in evaluation.METHODS:
                chosen = "anchor_bias" if method == "anchor_bias" or repeat else "bias_tail"
                rows.append(dict(
                    common, K=k, strategy="prediction_quantile", repeat=repeat,
                    method=method, chosen_candidate=chosen, N_query=300-k,
                    N_anchor_seq=k, N_excluded_seq=k, hamming_exclude=0,
                    anchor_bias_value=-2.0, anchor_score_mean=0.0, anchor_score_std=1.0,
                    RMSE=np.sqrt(17), Mean_Residual=1.0, R2=0.32,
                ))
    return fold, pd.DataFrame(rows)


class TransferTests(unittest.TestCase):
    def test_full_fold_diagnostics(self):
        data = pd.DataFrame(dict(surface="PE", Sequence=list("XYZ"), Score=[0, 1, 2],
                                 predicted_score=[1, 2, 3]))
        result = evaluation.evaluate_fold(data, "PE")
        self.assertAlmostEqual(result["raw_r2"], -0.5)
        self.assertAlmostEqual(result["raw_rmse"], 1.0)
        self.assertAlmostEqual(result["oracle_offset_rmse"], 0.0)
        self.assertAlmostEqual(result["scaled_r2"], 1.0)
        with self.assertRaises(ValueError):
            evaluation.evaluate_fold(pd.concat([data, data]), "PE")

    def test_reconstruct_unadjusted_and_oracle(self):
        fold, records = example()
        extra = records.iloc[[1]].assign(strategy="random", RMSE=100)
        shuffled = pd.concat([records, extra]).sample(frac=1, random_state=42)
        result = evaluation.evaluate_draws(shuffled, fold)
        self.assertEqual(len(result), 50)
        # The uncorrected mean residual is 1 - (-2) = 3, and the SD is 4.
        np.testing.assert_allclose(result.raw_rmse, 5.0)
        np.testing.assert_allclose(result.oracle_offset_rmse, 4.0)
        self.assertEqual(result.beyond_offset.sum(), 5)

    def test_reject_incomplete_or_inconsistent_draws(self):
        fold, records = example()
        for bad in [records.iloc[:-1], pd.concat([records, records.iloc[[1]]]),
                    records.assign(hamming_exclude=1), records.assign(Mean_Residual=20)]:
            with self.assertRaises(ValueError):
                evaluation.evaluate_draws(bad, fold)

    def test_primary_omits_pmma_only_from_summary(self):
        folds, draws = [], []
        for target in evaluation.SURFACES:
            fold, log = example(target)
            draws.append(evaluation.evaluate_draws(log, fold))
            folds.append(fold)
        draws[-1]["selected_rmse"] = 100.0
        tables = evaluation.summaries(pd.DataFrame(folds), pd.concat(draws))
        primary = tables["S50_primary"].set_index("K")
        self.assertEqual(primary.loc[8, "queries"], (300-8) * 5)
        self.assertAlmostEqual(primary.loc[8, "selected_rmse"], np.sqrt(17))
        self.assertEqual(primary.loc[8, "beyond_offset"], 5)
        self.assertEqual(primary.loc[8, "draws"], 50)
        self.assertGreater(tables["S50_all"].selected_rmse.iloc[1], 10.0)


if __name__ == "__main__":
    unittest.main()
