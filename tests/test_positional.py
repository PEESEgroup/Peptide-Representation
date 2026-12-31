"""Small deterministic scans to exercise the Figure 4 analysis without model files."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from interpretation import positional as pos


def make_scan():
    # Synthetic parent IDs and arbitrary additive scores, distinct from study data.
    records = []
    for index, letter in enumerate("DFLWY"):
        parent = "AAA" + letter + "N" + "A" * 7
        for surface, rate in zip(pos.SURFACES, (1, 0.5, -2)):
            for position, source in enumerate(parent, start=1):
                for target in pos.AMINO_ACIDS + "CP":
                    if source == target:
                        continue
                    delta = rate * position * (100 if target in "CP" else 1)
                    records.append((str(index), parent, surface, position, source, target,
                                    index, index + delta, delta))
    return pd.DataFrame(records, columns=[
        "sequence_id", "sequence", "surface", "position", "from_aa", "to_aa",
        "wildtype_score", "mutant_score", "delta_score",
    ])


class PositionalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = make_scan()
        cls.edits = pos.classify(pos.validate_panel(cls.raw))

    def test_full_scan_and_primary_filter(self):
        self.assertEqual(len(self.edits), 5 * 3 * 12 * 17)
        self.assertFalse(self.edits.to_aa.isin(["C", "P"]).any())
        primary = self.raw.loc[~self.raw.to_aa.isin(["C", "P"])]
        self.assertEqual(len(pos.validate_panel(primary)), len(self.edits))
        bad_inputs = [
            self.raw.iloc[1:], pd.concat([self.raw, self.raw.iloc[:1]]),
            self.raw.assign(position=0), self.raw.assign(mutant_score=np.inf),
            self.raw.assign(delta_score=0), self.raw.assign(from_aa="X"),
        ]
        for frame in bad_inputs:
            with self.assertRaises(ValueError):
                pos.validate_panel(frame)

    def test_matching_and_joint_family(self):
        ids = sorted(self.edits.sequence_id.unique())
        results = pos.terminal_effects(self.edits, ids)
        self.assertEqual(results.shape, (5, 72))
        interior = np.mean([2, 3, 6, 7, 8, 9, 10, 11])
        np.testing.assert_allclose(results["PE", "Polar", "C"], 12 - interior)
        np.testing.assert_allclose(results["PE−PET", "Gly", "N"], 3 * (1 - interior))
        original = pos.terminal_effects(pos.classify(self.raw, legacy=True), ids)
        self.assertTrue((original["PE", "Gly/Pro", "C"] > results["PE", "Gly", "C"]).all())
        q = pos.adjust_bh(pd.Series([0.05, 0.01, 0.04, 0.01]))
        np.testing.assert_allclose(q, [0.05, 0.02, 0.05, 0.02])

    def test_site_adjustment(self):
        frame = self.edits.copy()
        # A known linear aromatic term plus a side-chain size term at each site.
        counts = dict(zip("FWYAVILM", [7, 10, 8, 1, 3, 4, 4, 4]))
        frame["delta_score"] = (frame.position + frame.to_aa.map(counts)
                                - 3 * frame.to_aa.isin(list("FWY")))
        matched = pos.polar_sites(frame)
        self.assertEqual(len(matched), 5 * 3)
        np.testing.assert_allclose(matched.adjusted, -3)
        self.assertTrue((matched.gap > 0).all())

    def test_equivalent_sites_and_clusters(self):
        sites, parents = pos.isomer_pairs(self.edits)
        self.assertEqual(len(sites), 5 * 8 * 2 * 2)
        np.testing.assert_allclose(parents.E_D, 3 * (12 - sites.position.mean()))
        self.assertTrue(parents.agree.all())
        self.assertTrue(parents.opposite.all())
        self.assertTrue(parents.breakpoint.isna().all())
        # Transitive links within the first three parents, plus one singleton.
        ids = pd.Index(["AAAA", "AAAD", "AADD", "FFFF"])
        np.testing.assert_array_equal(pos.hamming_clusters(ids, 1), [0, 0, 0, 1])
        values = pd.DataFrame({"score": [0.0, 1.0, 2.0, 5.0]})
        weights = np.array([[2, 0], [0, 2]])[:, pos.hamming_clusters(ids, 1)]
        # Cluster 0 has three members with mean 1, cluster 1 has one with mean 5.
        result = pos.summarise(values, weights)
        np.testing.assert_allclose(result.loc[0, ["mean", "low", "high"]].astype(float),
                                   [2, 1.1, 4.9])

    def test_s56_sampling_units(self):
        # The first two parents differ at two sites. The third is a singleton.
        frame = pd.DataFrame({"E_D": [1.0, 3.0, -1.0], "Q_D": [1.0, -1.0, -2.0]},
                             index=["AAAA", "AADD", "FFFF"])
        result = pos.s56_intervals(frame.iloc[::-1]).set_index(["resampling_unit", "statistic"])
        self.assertEqual(len(result), 8)
        self.assertTrue((result.seed == 42).all())
        self.assertTrue((result.draws == 20_000).all())
        self.assertTrue((result.lower_rank == 501).all())
        self.assertTrue((result.upper_rank == 19501).all())
        self.assertEqual(result.loc[("cluster", "agree"), "n_units"], 2)
        self.assertEqual(result.loc[("parent", "agree"), "n_units"], 3)
        self.assertAlmostEqual(result.loc[("cluster", "agree"), "estimate"], 2 / 3)
        self.assertAlmostEqual(result.loc[("cluster", "difference"), "estimate"], 5 / 3)
        for unit, expected in (("cluster", (-1, 2)), ("parent", (-1, 3))):
            record = result.loc[(unit, "E_D")]
            self.assertEqual((record.lower_95, record.upper_95), expected)
        with self.assertRaises(ValueError):
            pos.s56_intervals(frame.assign(Q_D=0))

    def test_weighting_distinguishes_sites_and_parents(self):
        sites = pd.DataFrame({
            "sequence_id": ["a", "a", "b"], "surface": ["PE"] * 3,
            "position": [2, 5, 7], "from_aa": ["N", "Q", "S"],
            "FWY": [1., 1., 4.], "gap": [2., 2., -1.], "adjusted": [0., 0., 3.],
        }).set_index(["sequence_id", "surface", "position", "from_aa"])
        a, b = pos.site_contrasts(sites)
        self.assertEqual(a.set_index("polymer").at["PE", "unadjusted"], 1.)
        self.assertEqual(a.set_index("polymer").at["PE", "adjusted"], 1.)
        self.assertEqual(b.set_index("polymer").at["PE", "mean"], 2.5)
        self.assertEqual(b.set_index("polymer").at["PE", "per_edit_mean"], 2.)
        self.assertEqual(b.set_index("polymer").at["PE", "substitutions"], 9)

    def test_s56_reproducible_endpoints(self):
        # One pair differing at a single site plus 14 isolated parents.
        from itertools import product
        seq = ["".join(aa * 3 for aa in s) for s in product("AD", repeat=4)]
        seq[0] = seq[1][:-1] + "W"
        frame = pd.DataFrame({"E_D": [i*i + 1 for i in range(16)],
                              "Q_D": [1 - 2*i for i in range(16)]}, index=seq)
        result = pos.s56_intervals(frame).set_index(["resampling_unit", "statistic"])
        self.assertEqual(result.at[("cluster", "E_D"), "n_units"], 15)
        self.assertAlmostEqual(result.at[("cluster", "E_D"), "lower_95"], 745 / 17)
        self.assertAlmostEqual(result.at[("cluster", "E_D"), "upper_95"], 1778 / 15)
        self.assertEqual(result.at[("parent", "E_D"), "lower_95"], 44.8125)
        self.assertEqual(result.at[("parent", "E_D"), "upper_95"], 115.125)

    def test_data2_conversion(self):
        from interpretation.verify_fig4 import scan_frame

        table = {(r.sequence, r.position, r.to_aa, r.surface):
                 (r.wildtype_score, r.mutant_score, r.delta_score)
                 for r in self.raw.itertuples()}
        ids = {r.sequence: "matched_" + r.sequence_id.zfill(3)
               for r in self.raw.itertuples()}
        converted = scan_frame(table, ids)
        self.assertSetEqual(set(converted.sequence_id), {f"matched_{i}" for i in range(5)})
        self.assertEqual(len(converted), len(self.raw))

    def test_scale_and_threshold(self):
        parents = pd.DataFrame({"E_dPE": [2, 1, -1], "E_dPET": [-1, 0.75, -2],
                                "E_D": [3, 0.25, 1], "Q_D": [2, -0.5, 0.5],
                                "opposite": [True, False, False], "agree": [True, False, True]})
        scales = pos.scale_counts(parents, [0.25, 1, 2])
        self.assertEqual(scales.retained_opposed.tolist(), [1, 1, 1])
        self.assertEqual(scales.retained_parallel.tolist(), [1, 2, 1])
        self.assertEqual(pos.threshold_counts(parents).set_index("threshold").at[0.5, "eligible"], 1)
        with self.assertRaises(ValueError):
            pos.scale_counts(parents, [0])


if __name__ == "__main__":
    unittest.main()
