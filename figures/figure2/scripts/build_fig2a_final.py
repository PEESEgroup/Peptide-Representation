from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_fig2a import DATA, AA, LocalInferenceConfig, LocalSCMTPScorer, stratified_sample
from postprocess_fig2a import main as postprocess


def main() -> None:
    source = (
        ROOT
        / "seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp"
        / "k1_default"
        / "predicted_scores_train32_k1_default.csv"
    )
    sample = stratified_sample(pd.read_csv(source))
    scorer = LocalSCMTPScorer(LocalInferenceConfig(device="cuda"))
    mutant_rows = []
    mutants = []
    for row in sample.itertuples():
        for position, original in enumerate(row.Sequence, start=1):
            for alternative in AA:
                if alternative == original:
                    continue
                mutant = row.Sequence[: position - 1] + alternative + row.Sequence[position:]
                mutants.append(mutant)
                mutant_rows.append(
                    {
                        "sequence_id": row.sequence_id,
                        "Sequence": row.Sequence,
                        "surface": row.surface,
                        "position": position,
                        "original_residue": original,
                        "alternative_residue": alternative,
                        "mutant_sequence": mutant,
                    }
                )
    embeddings = scorer.encode(list(sample["Sequence"]) + mutants)
    wt_frame = scorer.make_frame(sample["Sequence"], sample["surface"])
    wt_scores, evidence = scorer.score(wt_frame, embeddings, return_evidence=True)
    sample["wildtype_prediction"] = wt_scores["predicted_score_local"].to_numpy()

    effects = pd.DataFrame(mutant_rows)
    mutant_frame = scorer.make_frame(effects["mutant_sequence"], effects["surface"])
    mutant_scores, _ = scorer.score(mutant_frame, embeddings, return_evidence=False)
    effects["mutant_prediction"] = mutant_scores["predicted_score_local"].to_numpy()
    effects["wildtype_prediction"] = effects["sequence_id"].map(
        sample.set_index("sequence_id")["wildtype_prediction"]
    )
    effects["signed_delta"] = effects["mutant_prediction"] - effects["wildtype_prediction"]
    effects["absolute_delta"] = effects["signed_delta"].abs()
    effects["split"] = "held-out sequence-disjoint test"
    effects.to_parquet(DATA / "fig2a_counterfactual_effects.parquet", index=False)

    sensitivity = (
        effects.groupby(
            ["sequence_id", "Sequence", "surface", "position", "original_residue"],
            as_index=False,
        )
        .agg(sensitivity=("absolute_delta", "median"))
    )
    evidence = evidence.rename(columns={"pooling_evidence": "evidence"}).merge(
        sample.reset_index(names="row_id")[["row_id", "sequence_id", "split"]],
        on="row_id",
        validate="many_to_one",
    )
    residue = evidence.merge(
        sensitivity,
        left_on=["sequence_id", "Sequence", "surface", "position", "residue"],
        right_on=["sequence_id", "Sequence", "surface", "position", "original_residue"],
        validate="one_to_one",
    ).drop(columns=["original_residue"])
    residue["selected_flag"] = False
    residue["evidence_percentile"] = residue.groupby("sequence_id")["evidence"].rank(
        method="first", pct=True
    )
    residue["evidence_decile"] = np.ceil(residue["evidence_percentile"] * 10).clip(1, 10).astype(int)
    rng = np.random.default_rng(20260726)
    residue["permuted_evidence"] = residue.groupby("sequence_id")["evidence"].transform(
        lambda x: rng.permutation(x.to_numpy())
    )
    residue["permuted_percentile"] = residue.groupby("sequence_id")[
        "permuted_evidence"
    ].rank(method="first", pct=True)
    residue["permuted_decile"] = (
        np.ceil(residue["permuted_percentile"] * 10).clip(1, 10).astype(int)
    )
    residue.to_csv(DATA / "fig2a_residue_evidence.csv", index=False)
    postprocess()


if __name__ == "__main__":
    main()
