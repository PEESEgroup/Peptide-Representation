"""Synthetic regression checks. No archived peptides, weights or MD files required."""
import numpy as np
import pandas as pd
import pytest

from md_analysis.common_window import contacts
from validation.evidence import direction_stats, directions, exact_rank, historical
from validation.position_baseline import align_test, encode, fit, partition
from validation.verify_atlas import annotate
from data_processing.build_six_surface_atlas import standardize_surface_df


def test_atlas_domain_and_overlap():
    inputs = pd.DataFrame({"Sequence": [None, "a"*12, "d"*12], "Score": [0, -1, -2]})
    atlas = standardize_surface_df(inputs, "PE")
    assert atlas.Sequence.tolist() == ["A"*12, "D"*12]
    ref = pd.DataFrame({"Sequence": ["A"*12, "K"*12, "P"*12, "A"*10],
                        "published_name": list("abcd")})
    annotations = annotate(ref, atlas, partition(atlas.Sequence))
    assert annotations.eligible.tolist() == [False, True, False, False]
    assert annotations.atlas_polymer.tolist() == ["PE", "absent", "absent", "absent"]


def test_contacts_distinguish_frames_and_atoms():
    d = np.ones((2, 201))
    d[0] = .60
    d[1, -1] = .45
    low, mid, upper = contacts(d)
    assert low["atom_contact_fraction"] == pytest.approx(1 / 402)
    assert mid["frame_contact_fraction"] == 1
    assert mid["atom_contact_fraction"] == pytest.approx(202 / 402)
    assert upper["final_distance_nm"] == .45
    with pytest.raises(ValueError):
        contacts(d[:, :-1])


def test_direction_ties_and_exposure():
    block = pd.DataFrame({"model": [0., 2., -2.], "source": [2., 0., -2.],
                          "partition": ["both_test", "includes_train", "both_test"]})
    result = direction_stats(block)
    assert (result["correct"], result["n_direction"], result["majority_n"]) == (1, 2, 1)
    assert result["MAE_ratio"] == pytest.approx(1)
    rows = block.assign(panel="S47", p1=["test", "train", "test"], p2="test",
                        family="single", surface="PE", aa1="A"*12, aa2="D"+"A"*11)
    table = directions(rows).query("surface == 'all'").set_index("subset")
    assert table.at["both_test", "total"] == 2
    assert table.at["includes_train", "n_direction"] == 0
    with pytest.raises(ValueError):
        directions(rows.assign(panel="S51"))


def test_rank_permutations_and_ties():
    v = pd.Series([1, 2, 3, 4])
    assert exact_rank(v, -v)["exact_two_sided_p"] == pytest.approx(2/24)
    tied = pd.Series([1, 1, 2, 2])
    assert exact_rank(tied, tied)["exact_two_sided_p"] == pytest.approx(8/24)


def test_historical_rejects_ambiguous_winner():
    rows = pd.DataFrame([dict(sequence=str(i), surface=s, observed_local_score=z,
                              predicted_atlas_score=-z, numeric_rows=51,
                              primary_sequence_partition="test")
                         for i in range(64) for s, z in zip(("PE", "PET", "PP"), (1, 0, 2))])
    out = historical(rows).set_index("subset")
    assert out.at["all_51", "always_PET_matches"] == 64
    assert out.at["all", "model_matches"] == 0
    with pytest.raises(ValueError):
        historical(rows.assign(predicted_atlas_score=0))
    with pytest.raises(ValueError):
        historical(rows.iloc[:-1])


def test_position_recovery_and_exact_split():
    rows = pd.DataFrame({"Sequence": [a + "A"*11 for a in "ADEFGHIKLMNQRSTVWY"],
                         "surface": "PE", "Score": np.arange(18.)})
    intercept, coeff = fit(rows)
    y = intercept + coeff[np.arange(12)[:, None], encode(rows.Sequence)].sum(axis=0)
    np.testing.assert_allclose(y, rows.Score, atol=1e-9)
    atlas = pd.concat([rows, rows.assign(surface="PET")], ignore_index=True)
    split = atlas.Sequence.map(partition(atlas.Sequence))
    pred = atlas[split == "test"].assign(predicted_score=1.)
    assert len(align_test(atlas, pred)) == 2 * int(.7 * len(rows))
    with pytest.raises(ValueError):
        align_test(atlas, pred.iloc[:-1])
    with pytest.raises(ValueError):
        encode(pd.Series(["P" * 12]))
