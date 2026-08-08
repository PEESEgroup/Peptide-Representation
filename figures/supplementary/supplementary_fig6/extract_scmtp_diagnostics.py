from __future__ import annotations

import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "figure2_revision" / "scripts"))

import train_sequence_surface_baseline19_cached_ablation as t19
import train_sequence_surface_baseline30_sc_motif_tail_pooling as t30
import train_sequence_surface_baseline32_descriptor_aware_scmtp as t32
from local_scmtp_inference import LocalInferenceConfig, LocalSCMTPScorer

SURFACES = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]
DISPLAY = {"NYLON": "nylon"}
SEED = 42


def display_surface(s: str) -> str:
    return DISPLAY.get(s, s)


def assemble_batch(scorer: LocalSCMTPScorer, frame: pd.DataFrame, embeddings: dict[str, np.ndarray]):
    seqs = frame["Sequence"].tolist()
    h_seq = torch.from_numpy(np.stack([embeddings[s] for s in seqs])).to(scorer.device)
    token_data = [t30.tokenize_sequence(s, max_len=t32.MAX_SEQ_LEN) for s in seqs]
    token_ids = torch.from_numpy(np.stack([x[0] for x in token_data])).long().to(scorer.device)
    token_mask = torch.from_numpy(np.stack([x[1] for x in token_data])).float().to(scorer.device)
    seq_feats = torch.from_numpy(
        np.stack([t19.compute_extended_sequence_features(s) for s in seqs])
    ).float().to(scorer.device)
    names = frame["surface"].str.upper().tolist()
    surface_idx = torch.tensor(
        [t19.base.SURFACE2IDX[s] for s in names], dtype=torch.long, device=scorer.device
    )
    family_idx = torch.tensor(
        [t19.base.SURFACE_FAMILY2IDX[t19.base.SURFACE_TO_FAMILY[s]] for s in names],
        dtype=torch.long, device=scorer.device,
    )
    surface_feats = torch.from_numpy(
        frame[scorer.descriptor_cols].to_numpy(np.float32)
    ).to(scorer.device)
    chem_feats = torch.from_numpy(
        np.stack([np.asarray(t19.base.SURFACE_CHEMISTRY_FEATURES[s], np.float32) for s in names])
    ).to(scorer.device)
    return seqs, names, h_seq, token_ids, token_mask, seq_feats, surface_idx, family_idx, surface_feats, chem_feats


@torch.inference_mode()
def diagnose(scorer: LocalSCMTPScorer, frame: pd.DataFrame, embeddings: dict[str, np.ndarray]):
    b = assemble_batch(scorer, frame, embeddings)
    seqs, names, h_seq, token_ids, token_mask, seq_feats, surface_idx, family_idx, surface_feats, chem_feats = b
    pred_norm, aux = scorer.model(
        h_seq, token_ids, token_mask, seq_feats, surface_idx, family_idx,
        surface_feats, chem_feats, disable_surface_id=False, return_aux=True,
    )
    idx = surface_idx.detach().cpu().numpy()
    pred_norm_np = pred_norm.detach().cpu().numpy()
    pred_cal_norm = t32.apply_calibration(pred_norm_np, idx, scorer.calibration)
    pred_raw = t32.denorm_predictions(pred_cal_norm, idx, scorer.surface_stats)
    base_norm = (aux["global_pred"] + t32.SURFACE_RESIDUAL_WEIGHT * aux["surface_residual"]).detach().cpu().numpy()

    rows, attn_rows = [], []
    base_attn = aux["base_attn"].detach().cpu().numpy()
    global_gate = aux["global_gate"].detach().cpu().numpy()
    low_gate = aux["low_gate"].detach().cpu().numpy()
    high_gate = aux["high_gate"].detach().cpu().numpy()
    low_res = aux["low_residual"].detach().cpu().numpy()
    high_res = aux["high_residual"].detach().cpu().numpy()
    for i, (seq, surface) in enumerate(zip(seqs, names)):
        stats = scorer.surface_stats[surface]
        cal = scorer.calibration[int(idx[i])]
        scale_to_raw = float(cal["scale"]) * float(stats["std"])
        low_contrib = scale_to_raw * t32.TAIL_RESIDUAL_WEIGHT * float(low_gate[i] * low_res[i])
        high_contrib = scale_to_raw * t32.TAIL_RESIDUAL_WEIGHT * float(high_gate[i] * high_res[i])
        base_raw = (float(cal["scale"]) * float(base_norm[i]) + float(cal["bias"])) * float(stats["std"]) + float(stats["mean"])
        rows.append({
            "Sequence": seq, "surface": display_surface(surface),
            "predicted_score": float(pred_raw[i]), "base_prediction": base_raw,
            "low_score_tail_gate": float(low_gate[i]),
            "high_score_tail_gate": float(high_gate[i]),
            "low_score_tail_residual_norm": float(low_res[i]),
            "high_score_tail_residual_norm": float(high_res[i]),
            "low_score_tail_contribution": low_contrib,
            "high_score_tail_contribution": high_contrib,
            "global_residual_gate_mean": float(global_gate[i].mean()),
            "global_residual_gate_l2": float(np.linalg.norm(global_gate[i])),
            "n_terminal_gate": np.nan, "c_terminal_gate": np.nan,
            "terminal_gate_implemented": False,
        })
        for q in range(base_attn.shape[1]):
            for pos, aa in enumerate(seq, start=1):
                attn_rows.append({
                    "Sequence": seq, "surface": display_surface(surface), "query": q + 1,
                    "position": pos, "residue": aa, "attention_weight": float(base_attn[i, q, pos - 1]),
                    "valid_position": True,
                })
    return pd.DataFrame(rows), pd.DataFrame(attn_rows)


def select_representative(sample: pd.DataFrame, all_diag: pd.DataFrame, all_attn: pd.DataFrame,
                          residue: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    med_top = float(residue.loc[residue["evidence_decile"] == 10, "sensitivity"].median())
    recs = []
    for seq in sample["Sequence"].unique():
        a = all_attn[all_attn["Sequence"] == seq]
        vectors = []
        for surface in [display_surface(x) for x in SURFACES]:
            vectors.append(a[a["surface"] == surface].sort_values(["query", "position"])["attention_weight"].to_numpy())
        divergence = float(np.mean([np.abs(vectors[i] - vectors[j]).mean() for i, j in combinations(range(6), 2)]))
        r = residue[residue["Sequence"] == seq]
        top_sens = float(r.loc[r["evidence_decile"] == 10, "sensitivity"].median())
        coverage = int(sample[sample["Sequence"] == seq]["surface"].nunique())
        recs.append({"Sequence": seq, "surface_divergence": divergence, "top_evidence_sensitivity": top_sens,
                     "distance_from_top_decile_median": abs(top_sens - med_top),
                     "observed_surface_count": coverage})
    audit = pd.DataFrame(recs)
    audit["divergence_rank"] = audit["surface_divergence"].rank(pct=True)
    audit["median_proximity_rank"] = (-audit["distance_from_top_decile_median"]).rank(pct=True)
    audit["coverage_rank"] = audit["observed_surface_count"].rank(pct=True)
    audit["selection_score"] = audit["divergence_rank"] + audit["median_proximity_rank"] + 0.25 * audit["coverage_rank"]
    audit = audit.sort_values(["selection_score", "Sequence"], ascending=[False, True]).reset_index(drop=True)
    audit["selected"] = False
    audit.loc[0, "selected"] = True
    audit["selection_rank"] = np.arange(1, len(audit) + 1)
    return audit, str(audit.loc[0, "Sequence"])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    residue = pd.read_csv(ROOT / "figure2_revision" / "data" / "fig2a_residue_evidence.csv")
    pred = pd.read_csv(
        ROOT / "seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp"
        / "k1_default" / "predicted_scores_train32_k1_default.csv"
    )
    sample_keys = residue[["Sequence", "surface", "sequence_id"]].drop_duplicates()
    sample_keys["surface"] = sample_keys["surface"].str.upper()
    sample = sample_keys.merge(
        pred[["Sequence", "surface", "Score", "predicted_score"]], on=["Sequence", "surface"], how="left", validate="one_to_one"
    )
    pred["observed_score_decile"] = pred.groupby("surface", observed=True)["Score"].transform(
        lambda x: pd.qcut(x.rank(method="first"), 10, labels=False) + 1
    )
    sample = sample.drop(columns=["Score", "predicted_score"]).merge(
        pred[["Sequence", "surface", "Score", "predicted_score", "observed_score_decile"]],
        on=["Sequence", "surface"], how="left", validate="one_to_one",
    )
    sample["sequence_cluster_id"] = sample["Sequence"]
    sample["split"] = "held-out sequence-disjoint test"

    scorer = LocalSCMTPScorer(LocalInferenceConfig(device="cuda", seed=20260723))
    embeddings = scorer.encode(sample["Sequence"].unique())
    frames = []
    for seq in sample["Sequence"].unique():
        frames.append(scorer.make_frame([seq] * len(SURFACES), SURFACES))
    cross = pd.concat(frames, ignore_index=True)
    diag, attn = diagnose(scorer, cross, embeddings)
    audit, selected = select_representative(sample, diag, attn, residue)
    selected_attn = attn[attn["Sequence"] == selected].copy()
    observed = set(map(tuple, sample[["Sequence", "surface"]].assign(surface=lambda x: x["surface"].map(display_surface)).to_numpy()))
    selected_attn["observation_status"] = [
        "observed held-out pair" if (r.Sequence, r.surface) in observed else "model-evaluated surface condition"
        for r in selected_attn.itertuples()
    ]
    selected_diag = diag[diag["Sequence"] == selected].copy()
    obs_map = sample.set_index(["Sequence", "surface"])["Score"].to_dict()
    selected_diag["observed_score"] = [
        obs_map.get((r.Sequence, str(r.surface).upper()), np.nan) for r in selected_diag.itertuples()
    ]
    selected_diag["observation_status"] = np.where(selected_diag["observed_score"].notna(), "observed held-out pair", "model-evaluated surface condition")

    sample.to_csv(OUT / "scmtp_representative_examples.csv", index=False)
    audit.to_csv(OUT / "scmtp_sample_selection_audit.csv", index=False)
    selected_attn.to_csv(OUT / "scmtp_attention_weights_long.csv", index=False)

    sample_for_merge = sample[["Sequence", "surface", "Score", "observed_score_decile", "sequence_cluster_id"]].copy()
    sample_for_merge["surface"] = sample_for_merge["surface"].map(display_surface)
    gates = diag.merge(sample_for_merge, on=["Sequence", "surface"], how="inner")
    gates.to_csv(OUT / "scmtp_gate_values.csv", index=False)
    gates.to_csv(OUT / "scmtp_branch_contributions.csv", index=False)
    metadata = {
        "selected_sequence": selected,
        "selection_rule": "maximum preregistered rank score: surface divergence + proximity to top-evidence median + 0.25 matched-observation coverage",
        "n_sample_observations": int(len(sample)),
        "n_unique_sequences": int(sample.Sequence.nunique()),
        "inference_environment": scorer.environment_record(),
        "attention_check_max_abs_sum_error": float(
            selected_attn.groupby(["surface", "query"])["attention_weight"].sum().sub(1).abs().max()
        ),
    }
    (OUT / "scmtp_extraction_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()



