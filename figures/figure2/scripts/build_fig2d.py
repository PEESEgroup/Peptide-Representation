from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure2_revision.scripts.local_scmtp_inference import (
    AA,
    LocalSCMTPScorer,
    write_environment_record,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figure2_revision"
DATA = OUT / "data"
PLOTS = OUT / "plots"
LOGS = OUT / "logs"
SURFACES = ["PE", "PP", "PET"]
SURFACE_COLORS = {"PE": "#4C78A8", "PP": "#72A0C1", "PET": "#D97757"}
RNG_SEED = 20260723
N_BOOT = 2000


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def make_mutants(sequences: list[str]) -> pd.DataFrame:
    rows = []
    for sequence_id, seq in enumerate(sequences, start=1):
        for position, original in enumerate(seq, start=1):
            for alternative in AA:
                if alternative == original:
                    continue
                mutant = seq[:position - 1] + alternative + seq[position:]
                region = (
                    "N-terminal residue" if position == 1
                    else "C-terminal residue" if position == len(seq)
                    else "interior"
                )
                rows.append({
                    "sequence_id": sequence_id,
                    "sequence": seq,
                    "mutant_sequence": mutant,
                    "position": position,
                    "normalized_position": (position - 1) / max(len(seq) - 1, 1),
                    "original_residue": original,
                    "alternative_residue": alternative,
                    "position_region": region,
                })
    return pd.DataFrame(rows)


def bootstrap_group_ci(per_sequence: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    group_cols = ["position_region", "original_residue"]
    for keys, group in per_sequence.groupby(group_cols, sort=False):
        pivot = group.pivot(index="sequence_id", columns="surface", values="sequence_median_delta")
        pivot = pivot.dropna(subset=SURFACES)
        if len(pivot) < 5:
            continue
        values = pivot[SURFACES].to_numpy(np.float64)
        point = np.median(values, axis=0)
        boot = np.empty((N_BOOT, len(SURFACES)), np.float64)
        for b in range(N_BOOT):
            idx = rng.integers(0, len(values), len(values))
            boot[b] = np.median(values[idx], axis=0)
        row = {
            "position_region": keys[0],
            "original_residue": keys[1],
            "n_sequences": len(values),
            "surface_range": float(point.max() - point.min()),
        }
        for j, surface in enumerate(SURFACES):
            row[f"{surface}_median"] = float(point[j])
            row[f"{surface}_ci_low"] = float(np.quantile(boot[:, j], 0.025))
            row[f"{surface}_ci_high"] = float(np.quantile(boot[:, j], 0.975))
        rows.append(row)
    result = pd.DataFrame(rows).sort_values(
        ["surface_range", "n_sequences"], ascending=[False, False]
    )
    result["rank"] = np.arange(1, len(result) + 1)
    result["selection_rule"] = (
        "descending max-minus-min of paired surface medians; require >=5 complete sequences"
    )
    return result


def plot_panel(position_summary: pd.DataFrame, ranked: pd.DataFrame) -> None:
    configure_style()
    rows = ["PE", "PP", "PET", "PE − PP", "PE − PET", "PP − PET"]
    position_order = sorted(position_summary["position"].unique())
    matrix = (
        position_summary.pivot(index="row", columns="position", values="median_signed_delta")
        .reindex(index=rows, columns=position_order)
        .to_numpy()
    )
    vmax = float(np.nanquantile(np.abs(matrix), 0.98))
    vmax = max(vmax, 1e-6)
    fig = plt.figure(figsize=(7.35, 3.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.17, 1.0], wspace=0.42)
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(position_order)), position_order)
    ax.set_yticks(np.arange(len(rows)), rows)
    ax.set_xlabel("Sequence position")
    ax.set_ylabel("")
    ax.tick_params(length=2.5, width=0.6)
    for x in np.arange(0.5, len(position_order), 1):
        ax.axvline(x, color="white", lw=0.35, alpha=0.8)
    for y in [2.5]:
        ax.axhline(y, color="#333333", lw=0.7)
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("Median model-predicted\nsubstitution effect", fontsize=6.5)
    cbar.ax.tick_params(labelsize=6, length=2)
    # Exact termini are definitions, not model tail branches.
    ax.annotate("N terminus", xy=(0, -0.18), xycoords=("data", "axes fraction"),
                ha="center", va="top", fontsize=6)
    ax.annotate("interior", xy=((len(position_order) - 1) / 2, -0.18),
                xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=6)
    ax.annotate("C terminus", xy=(len(position_order) - 1, -0.18),
                xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=6)

    ax2 = fig.add_subplot(gs[0, 1])
    top = ranked.head(10).copy().iloc[::-1].reset_index(drop=True)
    labels = [
        f"{r.original_residue} · {r.position_region.replace(' residue', '')}"
        for r in top.itertuples()
    ]
    y = np.arange(len(top))
    offsets = {"PE": -0.20, "PP": 0.0, "PET": 0.20}
    for surface in SURFACES:
        med = top[f"{surface}_median"].to_numpy(float)
        lo = top[f"{surface}_ci_low"].to_numpy(float)
        hi = top[f"{surface}_ci_high"].to_numpy(float)
        ax2.errorbar(
            med, y + offsets[surface], xerr=np.vstack([med - lo, hi - med]),
            fmt="o", ms=3.0, lw=0.7, capsize=1.4,
            color=SURFACE_COLORS[surface], label=surface,
        )
    ax2.axvline(0, color="#9A9A9A", lw=0.7, ls="--")
    ax2.set_yticks(y, labels)
    ax2.set_xlabel("Paired median substitution effect")
    ax2.legend(loc="lower right", ncol=3, columnspacing=0.8, handletextpad=0.3)
    ax2.tick_params(length=2.5, width=0.6)

    fig.text(0.005, 0.995, "d", ha="left", va="top", fontsize=10, fontweight="bold")
    fig.savefig(PLOTS / "fig2d_regional_effects.svg", bbox_inches="tight")
    fig.savefig(PLOTS / "fig2d_regional_effects.pdf", bbox_inches="tight")
    fig.savefig(PLOTS / "fig2d_regional_effects.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    anchor_path = (
        ROOT / "train35C64_PE_PP_PET_export_20260623_1121" / "tables"
        / "train35C64_PE_PP_PET_scores_raw_and_calibrated.csv"
    )
    anchor = pd.read_csv(anchor_path)
    sequences = anchor["Sequence"].drop_duplicates().astype(str).tolist()
    if len(sequences) != 64:
        raise RuntimeError(f"Expected 64 matched sequences, found {len(sequences)}")
    if not (anchor.groupby(["Sequence", "target_surface"]).size() == 1).all():
        raise RuntimeError("The 64 × 3 matched panel is incomplete.")

    mutant_index = make_mutants(sequences)
    scorer = LocalSCMTPScorer()
    write_environment_record(scorer)
    all_sequences = list(dict.fromkeys(sequences + mutant_index["mutant_sequence"].tolist()))
    embeddings = scorer.encode(all_sequences)

    wt_rows = [
        {"sequence_id": i + 1, "sequence": seq, "surface": surface}
        for i, seq in enumerate(sequences) for surface in SURFACES
    ]
    wt_meta = pd.DataFrame(wt_rows)
    wt_frame = scorer.make_frame(wt_meta["sequence"], wt_meta["surface"])
    wt_scores, _ = scorer.score(wt_frame, embeddings, return_evidence=False)
    wt_meta["wildtype_prediction"] = wt_scores["predicted_score_local"]

    expanded = mutant_index.merge(
        pd.DataFrame({"surface": SURFACES}), how="cross"
    )
    mut_frame = scorer.make_frame(expanded["mutant_sequence"], expanded["surface"])
    mut_scores, _ = scorer.score(mut_frame, embeddings, return_evidence=False)
    expanded["mutant_prediction"] = mut_scores["predicted_score_local"]
    effects = expanded.merge(
        wt_meta[["sequence_id", "surface", "wildtype_prediction"]],
        on=["sequence_id", "surface"], how="left", validate="many_to_one",
    )
    effects["signed_delta"] = effects["mutant_prediction"] - effects["wildtype_prediction"]
    effects["absolute_delta"] = effects["signed_delta"].abs()
    effects["effect_type"] = "model-predicted substitution effect"
    effects.to_parquet(DATA / "fig2d_counterfactual_effects.parquet", index=False)

    surf_pos = effects.groupby(["surface", "position"], as_index=False).agg(
        median_signed_delta=("signed_delta", "median"),
        median_absolute_delta=("absolute_delta", "median"),
        n_sequences=("sequence_id", "nunique"),
        n_substitutions=("signed_delta", "size"),
    )
    surf_pos["row"] = surf_pos["surface"]
    contrast_rows = []
    paired = effects.pivot(
        index=["sequence_id", "position", "original_residue", "alternative_residue"],
        columns="surface", values="signed_delta",
    ).dropna(subset=SURFACES)
    for left, right in [("PE", "PP"), ("PE", "PET"), ("PP", "PET")]:
        delta = paired[left] - paired[right]
        tmp = delta.rename("contrast").reset_index()
        summary = tmp.groupby("position", as_index=False).agg(
            median_signed_delta=("contrast", "median"),
            n_sequences=("sequence_id", "nunique"),
            n_substitutions=("contrast", "size"),
        )
        summary["median_absolute_delta"] = np.nan
        summary["row"] = f"{left} − {right}"
        summary["surface"] = summary["row"]
        contrast_rows.append(summary)
    contrasts = pd.concat(contrast_rows, ignore_index=True)
    position_summary = pd.concat([surf_pos, contrasts], ignore_index=True, sort=False)
    position_summary.to_csv(DATA / "fig2d_position_summary.csv", index=False)
    contrasts.to_csv(DATA / "fig2d_surface_contrasts.csv", index=False)

    per_sequence = effects.groupby(
        ["sequence_id", "position_region", "original_residue", "surface"],
        as_index=False,
    ).agg(sequence_median_delta=("signed_delta", "median"))
    ranked = bootstrap_group_ci(per_sequence)
    ranked.to_csv(DATA / "fig2d_ranked_region_residues.csv", index=False)
    plot_panel(position_summary, ranked)
    report = {
        "matched_sequences": len(sequences),
        "surfaces": SURFACES,
        "mutants_per_sequence": int(len(mutant_index) / len(sequences)),
        "effect_rows": len(effects),
        "bootstrap_replicates": N_BOOT,
        "bootstrap_unit": "sequence",
        "region_definition": {
            "N-terminal residue": "position 1",
            "interior": "positions 2 through L-1",
            "C-terminal residue": "position L",
        },
        "model_has_positional_tail_width": False,
        "natural_one-mutant_pairs_used_for_primary_analysis": False,
        "local_inference": scorer.environment_record(),
    }
    (LOGS / "fig2d_build_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
