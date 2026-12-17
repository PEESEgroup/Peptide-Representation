"""Small, offline tests for the two inference paths. No research artifacts needed."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from models import score_frozen as primary, infer_scmtp_candidates as search
    from models import scmtp_features as features


@unittest.skipIf(torch is None, "PyTorch is required for predictor contract tests")
class ScorerTests(unittest.TestCase):
    def test_primary_domain_and_pair_order(self):
        frame = pd.DataFrame({"Sequence": [" adeFGHIKLMNQ ", "Y" * 12], "surface": ["pet", "PE"]})
        checked = primary.validate_pairs(frame)
        self.assertEqual(checked.Sequence.tolist(), ["ADEFGHIKLMNQ", "Y" * 12])
        self.assertEqual(checked.surface.tolist(), ["PET", "PE"])
        for seq in ("", "A" * 13, "C" * 12, "P" * 12, "X" * 12, None):
            with self.assertRaises(ValueError):
                primary.validate_pairs(frame.assign(Sequence=seq))
        with self.assertRaises(ValueError):
            primary.validate_pairs(frame.assign(surface="PS"))

    def test_separate_feature_encodings(self):
        t19, t32 = search.get_module_objects(Path("."))
        seq = "AADFQWRTKYVI"
        f = features.compute_extended_sequence_features(seq)
        self.assertEqual(f.shape, (27,))
        np.testing.assert_allclose(f[:7], [7/12, 3/12, 2/12, 1/12, 3/12, 1/12, 12/50])
        self.assertAlmostEqual(float(f[7:].sum()), 1.0, places=6)
        self.assertEqual(features.base.TOK2IDX["A"], 0)
        self.assertEqual(features.base.TOK2IDX["Y"], 19)
        self.assertEqual(t32.PAD_IDX, 20)
        self.assertEqual(search.get_aa2idx(t19, t32)["A"], 1)
        self.assertEqual(search.get_aa2idx(t19, t32)["Y"], 20)
        _, columns = search.get_feature_columns(t19, t32)
        legacy = search.build_seq_feature_matrix([seq], search.adapt_seq_feature_columns(columns, 27))[0]
        np.testing.assert_allclose(legacy[:7], [0, 0, 0, 0, 0, 0, 12/64])
        np.testing.assert_allclose(legacy[7:], f[7:])
        surfaces, _, to_family = search.get_surface_maps(t19, t32)
        self.assertEqual([to_family(name) for name in surfaces], [0] * 6)
        base = features.base
        self.assertEqual([base.SURFACE_FAMILY2IDX[base.SURFACE_TO_FAMILY[s]] for s in surfaces],
                         [0, 0, 1, 2, 3, 1])

    def test_calibrate_before_denormalising(self):
        z = np.array([1., -1.], dtype=np.float32)
        idx = np.array([0, 2])
        params = {0: {"scale": 2., "bias": 3.}, 2: {"scale": 0.5, "bias": -1.}}
        stats = {s: {"mean": 7., "std": 3.} for s in features.base.SURFACE2IDX}
        adjusted = primary.head.apply_calibration(z, idx, params)
        np.testing.assert_allclose(primary.head.denorm_predictions(adjusted, idx, stats), [22., 2.5])
        np.testing.assert_array_equal(z, [1., -1.])

    def test_reject_incomplete_or_wrong_weights(self):
        model = torch.nn.Linear(2, 3)
        with TemporaryDirectory() as d:
            path = Path(d) / "weights.pt"
            torch.save({"model": {"weight": model.weight.detach()}}, path)
            with self.assertRaises(RuntimeError):
                search.load_checkpoint_into_model(model, path, torch.device("cpu"))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                primary.checked_load(path, primary.HEAD_SHA256)

    def test_both_heads_expose_the_same_parameter_shapes(self):
        _, t32 = search.get_module_objects(Path("."))
        model, _ = search.build_train32_model(t32, torch.device("cpu"))
        baseline = primary.head.Train32SCMTPModel(primary.head.VARIANTS["k1_default"])
        baseline.load_state_dict(model.state_dict(), strict=True)
        self.assertEqual(search.infer_expected_seq_feature_dim(model), 27)


if __name__ == "__main__":
    unittest.main()
