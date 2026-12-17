"""Synthetic fixtures for the variable-length score and search audit."""
from pathlib import Path
from tempfile import TemporaryDirectory
import importlib.util
import json
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "generation" / "cargo_flow" / "scripts"))
import audit_search as audit
from score_contract import SURFACES, wide_scores

SEQS = ["ADEFGHIKLMNQ", "DEFGHIKLMNQA", "EFGHIKLMNQAD"]


def fixture_data():
    return pd.DataFrame([
        dict(Sequence=seq, surface=s, Score=i * 2 - 1, predicted_score=i * 2 - 1,
             predicted_score_norm=i) for i, seq in enumerate(SEQS) for s in SURFACES
    ])


def profiles(seqs):
    return pd.DataFrame([
        dict(Sequence=seq, surface=s, predicted_score=-2. if s == "PET" else 0.,
             z_pred=-2. if s == "PET" else 0.) for seq in seqs for s in SURFACES
    ])


class GenerationAudit(unittest.TestCase):
    def test_complete_unshifted_scores(self):
        valid = profiles(SEQS)
        self.assertEqual(wide_scores(valid, SURFACES).shape, (3, 6))
        for bad in (valid.iloc[1:], pd.concat([valid, valid]),
                    valid.assign(predicted_score=valid.z_pred + 1),
                    valid.assign(z_pred=np.inf), valid.drop(columns="z_pred")):
            with self.assertRaises(ValueError):
                wide_scores(bad, SURFACES)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional for log audits")
    def test_generator_rejects_source_offsets(self):
        import train42_cargo_flow_generator as train
        self.assertNotIn(audit.HISTORICAL, train.METHOD_CONFIGS)
        with self.assertRaises(ValueError):
            train.score_matrix(profiles(SEQS), SURFACES, {"PET": 1})
        scored = train.score_matrix(profiles(SEQS), SURFACES, {})
        self.assertTrue(scored.PET_cal.eq(scored.PET).all())

    def test_blind_selection_and_conversion(self):
        test = fixture_data()
        sample = audit.select_holdout(test, 2)
        pd.testing.assert_frame_equal(sample, audit.select_holdout(test.iloc[::-1], 2))
        self.assertEqual(len(sample), 12)
        stats = {s: dict(mean=-1, std=2) for s in SURFACES}
        scores = sample[audit.KEYS].assign(generation_z=sample.predicted_score_norm)
        result = audit.heldout_metrics(sample, scores.iloc[::-1], stats)
        np.testing.assert_allclose(result.R2, 1)
        np.testing.assert_allclose(result.rho, 1)
        with self.assertRaises(ValueError):
            audit.heldout_metrics(sample, scores.iloc[:-1], stats)

    def test_budget_and_reporting(self):
        p = wide_scores(profiles(SEQS + ["ACDEFGHIKLMN"]), SURFACES)
        p["PMMA"] = -2.
        p = audit.classify(p.assign(penalty=0), audit.reporting_scales(fixture_data()))
        self.assertTrue(p.hit4.all())
        self.assertFalse(p.hit5.any())
        self.assertEqual(p.in_domain.sum(), 3)
        log = pd.concat([p.assign(round=0), p.assign(round=1)])
        counts, ordered = audit.matched_prefix(log, 6)
        self.assertEqual(counts["unique"], 4)
        self.assertEqual(counts["n_in_last_round"], 2)
        self.assertEqual(counts["domain_hits4"], 3)
        pd.testing.assert_frame_equal(ordered, audit.matched_prefix(log.iloc[::-1], 6)[1])

    def test_shift_and_clipping_bounds(self):
        p = wide_scores(profiles(SEQS), SURFACES).assign(penalty=0)
        b = pd.Series(0., index=SURFACES)
        b.PET = -1.
        audit_row = audit.clipping(p, b, True, True)
        self.assertAlmostEqual(audit_row["unclipped_shift"], .24)
        self.assertEqual(audit_row["exponent_clip_possible"], 0)
        b.PET = -100.
        extreme = audit.clipping(p, b, True, False)
        self.assertEqual(extreme["target_at_clip"], 3)
        self.assertEqual(extreme["profile_at_clip"], 3)
        self.assertEqual(extreme["exponent_clip_possible"], 3)

    def test_end_to_end_archive(self):
        with TemporaryDirectory() as tmp:
            runs = Path(tmp)
            for method in audit.METHODS:
                root = runs / method
                logs = root / "_scoring_tmp"
                logs.mkdir(parents=True)
                profile = method != "train32_target_only"
                edits = method == "cargo_flow"
                shifted = method in (audit.HISTORICAL, "cargo_flow")
                active = dict(use_selectivity=profile, use_novelty=edits,
                              use_diversity=edits, use_calibration=shifted)
                cfg = dict(audit.REWARD_SETTINGS, method=method, method_config=active,
                           rounds=1, surfaces=",".join(SURFACES),
                           calibration_biases={s: -1. for s in SURFACES} if shifted else {})
                (root / "train42_config.json").write_text(json.dumps(cfg))
                seqs = SEQS if edits else SEQS[:2]
                hist = pd.DataFrame({"round": [0], "n_candidates_scored": [len(seqs)]})
                hist.to_csv(root / "train42_training_history.csv", index=False)
                for stage in ("round000", "final"):
                    profiles(seqs).to_csv(logs / f"{stage}_{method}_scored.csv", index=False)
                u = .2 + .28 * profile + .1 * shifted + .6 * edits
                final = pd.DataFrame(dict(Sequence=seqs, physchem_penalty=0.,
                                          novelty_to_reference=.5, diversity_to_archive=.5,
                                          reward_logit=u, reward=np.exp(u) + 1e-8))
                final.to_csv(root / "train42_final_samples.csv", index=False)
            tables = audit.audit_runs(runs, fixture_data(), fixture_data())
            self.assertTrue(tables["effort"].budget.eq(2).all())
            self.assertEqual(tables["effort"].total.sum(), 9)
            self.assertEqual(len(tables["clipping"]), 8)
            self.assertLess(tables["final_replay"].max_U_error.max(), 1e-12)


if __name__ == "__main__":
    unittest.main()
