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
