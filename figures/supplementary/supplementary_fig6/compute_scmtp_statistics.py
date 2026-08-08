from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
N_BOOT, SEED = 500, 42
SURFACES = ["PE", "PP", "PET", "PVC", "nylon", "PMMA"]


def groups(frame):
    return [g.index.to_numpy() for _, g in frame.groupby("Sequence", sort=True)]


def main():
    src = ROOT / "figure2_revision" / "data" / "fig2a_residue_evidence.csv"
    residue = pd.read_csv(src)
    residue["surface"] = residue["surface"].replace({"NYLON": "nylon"})
    residue.to_csv(OUT / "scmtp_counterfactual_sensitivity.csv", index=False)
    g = groups(residue)
    sens = residue.sensitivity.to_numpy(float)
    rng = np.random.default_rng(SEED)
    out = []
    for control, col in [("SC-MTP evidence", "evidence_decile"),
                         ("Within-sequence permutation", "permuted_decile")]:
        dec = residue[col].to_numpy(int)
        for d in range(1, 11):
            vals = []
            for _ in range(N_BOOT):
                idx = np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))])
                vals.append(np.median(sens[idx][dec[idx] == d]))
            sub = residue[residue[col] == d]
            out.append(dict(analysis="evidence_decile", control=control, evidence_decile=d,
                            estimate=float(np.median(sub.sensitivity)),
                            ci_low=float(np.percentile(vals, 2.5)),
                            ci_high=float(np.percentile(vals, 97.5)),
                            n_positions=len(sub), n_sequences=sub.Sequence.nunique(),
                            bootstrap_unit="sequence cluster (exact sequence)",
                            bootstrap_replicates=N_BOOT))
    for surface in SURFACES:
        sub = residue[residue.surface == surface].reset_index(drop=True)
        sg, ss = groups(sub), sub.sensitivity.to_numpy(float)
        top = sub.evidence_decile.to_numpy(int) == 10
        def stat(idx): return np.median(ss[idx][top[idx]]) / np.median(ss[idx])
        vals = []
        for _ in range(N_BOOT):
            idx = np.concatenate([sg[i] for i in rng.integers(0, len(sg), len(sg))])
            vals.append(stat(idx))
        out.append(dict(analysis="surface_enrichment", surface=surface,
                        estimate=float(stat(np.arange(len(sub)))),
                        ci_low=float(np.percentile(vals, 2.5)),
                        ci_high=float(np.percentile(vals, 97.5)),
                        n_observations=sub.sequence_id.nunique(), n_sequences=sub.Sequence.nunique(),
                        bootstrap_unit="sequence cluster (exact sequence)",
                        bootstrap_replicates=N_BOOT))

    branch = pd.read_csv(OUT / "scmtp_branch_contributions.csv").reset_index(drop=True)
    bg, bdec = groups(branch), branch.observed_score_decile.to_numpy(int)
    for metric in ["low_score_tail_contribution", "high_score_tail_contribution"]:
        v = branch[metric].to_numpy(float)
        for d in range(1, 11):
            vals = []
            for _ in range(N_BOOT):
                idx = np.concatenate([bg[i] for i in rng.integers(0, len(bg), len(bg))])
                vals.append(np.median(v[idx][bdec[idx] == d]))
            sub = branch[branch.observed_score_decile == d]
            out.append(dict(analysis="score_tail_branch", branch=metric,
                            observed_score_decile=d, estimate=float(np.median(sub[metric])),
                            ci_low=float(np.percentile(vals, 2.5)),
                            ci_high=float(np.percentile(vals, 97.5)),
                            n_observations=len(sub), n_sequences=sub.Sequence.nunique(),
                            bootstrap_unit="sequence cluster (exact sequence)",
                            bootstrap_replicates=N_BOOT))
    boot = pd.DataFrame(out)
    boot.to_csv(OUT / "scmtp_bootstrap_intervals.csv", index=False)

    gate_summary = []
    for surface, sub in branch.groupby("surface", observed=True):
        for metric in ["global_residual_gate_mean", "global_residual_gate_l2"]:
            gate_summary.append(dict(surface=surface, metric=metric, estimate=float(sub[metric].median()),
                                     n_observations=len(sub), n_sequences=sub.Sequence.nunique()))
    pd.DataFrame(gate_summary).to_csv(OUT / "scmtp_gate_summary.csv", index=False)

    run = ROOT / "seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp"
    hp = []
    for variant, label, span in [("k1_default", "Single-residue motif", "1"),
                                 ("multik_gated", "Surface-gated multi-span motif", "1,2,3,4")]:
        p = run / variant / "best_train32_model_calibrated.pt"
        x = torch.load(p, map_location="cpu", weights_only=False)
        vm = x["val_metrics"]
        hp.append(dict(hyperparameter="motif span configuration", value=label,
                       motif_kernels=span, validation_RMSE=vm["RMSE"], validation_R2=vm["R2"],
                       validation_N=vm["N"], default_configuration=variant == "k1_default",
                       same_split=True, same_training_budget=True,
                       confidence_interval="not available; one seed and no retained validation predictions",
                       source_checkpoint=str(p.resolve())))
    hp = pd.DataFrame(hp)
    hp["validation_RMSE_change_vs_default"] = hp.validation_RMSE - hp.loc[hp.default_configuration, "validation_RMSE"].iloc[0]
    hp.to_csv(OUT / "scmtp_hyperparameter_sensitivity.csv", index=False)
    missing = pd.DataFrame([
        ("Number of queries", "1, 2, 4, 8", "Only Q=4 exists in the audited final-model lineage."),
        ("Query/motif dimension", "48, 96, 128", "Only 96-dimensional queries exist."),
        ("Terminal width", "1, 2, 3", "Not applicable: no N/C-terminal gate is implemented."),
        ("Gate form", "none, scalar, vector", "No protocol-matched terminal-gate sweep exists."),
        ("Score-tail threshold", "5%, 10%, 20%", "No protocol-matched threshold sweep exists."),
    ], columns=["hyperparameter", "requested_values", "missing_reason"])
    missing.to_csv(OUT / "scmtp_missing_experiments.csv", index=False)
    report = dict(n_observations=residue.sequence_id.nunique(), n_positions=len(residue),
                  n_mutant_predictions=27360, bootstrap_replicates=N_BOOT,
                  bootstrap_unit="sequence cluster (exact sequence)",
                  available_hyperparameter_configurations=len(hp),
                  missing_hyperparameter_axes=len(missing))
    (OUT / "counterfactual_and_statistics_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
