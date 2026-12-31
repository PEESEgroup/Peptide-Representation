"""Evaluate frozen downstream withholding folds for Tables S17a–c and S50.

The encoder saw every polymer. The target was withheld from downstream fitting.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SURFACES = ("PE", "PP", "PET", "PVC", "NYLON", "PMMA")
BUDGETS = (8, 16, 32, 64, 128)
REPEATS = tuple(range(10))
METHODS = ("anchor_bias", "hybrid_cv")


def evaluate_fold(frame: pd.DataFrame, surface: str) -> dict:
    """Table S17a. Query-mean and offset-oracle references consume all query labels."""
    if (set(frame.surface) != {surface} or frame.Sequence.isna().any()
            or frame.Sequence.duplicated().any()):
        raise ValueError(f"{surface}: expected one target row per sequence")
    measured = frame.Score.to_numpy(dtype=float)
    predicted = frame.predicted_score.to_numpy(dtype=float)
    if not (np.isfinite(measured).all() and np.isfinite(predicted).all()):
        raise ValueError(f"{surface}: non-finite scores")
    if min(measured.std(), predicted.std()) == 0:
        raise ValueError(f"{surface}: cannot standardise a constant vector")
    residual = predicted - measured
    observed_z = (measured - measured.mean()) / measured.std()
    predicted_z = (predicted - predicted.mean()) / predicted.std()
    return {
        "surface": surface,
        "queries": len(frame),
        "spearman": frame.Score.rank().corr(frame.predicted_score.rank()),
        "scaled_r2": 1 - np.mean((predicted_z - observed_z) ** 2),
        "raw_r2": 1 - np.mean(residual**2) / measured.var(),
        "raw_rmse": np.sqrt(np.mean(residual**2)),
        "query_mean_rmse": measured.std(),
        "oracle_offset_rmse": residual.std(),
    }


def evaluate_draws(records: pd.DataFrame, fold: dict) -> pd.DataFrame:
    """Pair archived Train35A summaries and reconstruct matched query diagnostics."""
    surface = fold["surface"]
    base = records[
        (records.surface == surface) & (records.base_pred_col == "predicted_score")
    ]
    zero = base[(base.K == 0) & (base.method == "zero_shot")]
    if len(zero) != 1 or not np.allclose(
        zero[["N_query", "RMSE", "R2"]].iloc[0],
        [fold["queries"], fold["raw_rmse"], fold["raw_r2"]],
        rtol=1e-6, atol=1e-7,
    ):
        raise ValueError(f"{surface}: zero-anchor row disagrees with the supplied fold")
    selected = base[
        (base.strategy == "prediction_quantile")
        & base.K.isin(BUDGETS)
        & base.method.isin(METHODS)
    ].set_index(["K", "repeat", "method"]).sort_index()
    expected = pd.MultiIndex.from_product([BUDGETS, REPEATS, METHODS])
    if not selected.index.equals(expected):
        raise ValueError(f"{surface}: expected one offset and one CV row per K and repeat")
    if not np.isfinite(selected[["RMSE", "Mean_Residual", "R2", "anchor_bias_value"]]).all().all():
        raise ValueError(f"{surface}: non-finite draw statistics")
    k = selected.index.get_level_values("K")
    if not ((selected.N_query == fold["queries"] - k) & (selected.N_anchor_seq == k)
            & (selected.N_excluded_seq == k) & (selected.hamming_exclude == 0)).all():
        raise ValueError(f"{surface}: unexpected anchor or query counts")
    offset = selected.xs("anchor_bias", level="method")
    cv = selected.xs("hybrid_cv", level="method")
    if cv.chosen_candidate.isna().any() or not np.allclose(
        offset[["anchor_bias_value", "anchor_score_mean", "anchor_score_std"]],
        cv[["anchor_bias_value", "anchor_score_mean", "anchor_score_std"]],
    ):
        raise ValueError(f"{surface}: inconsistent anchor summaries")

    # m = mean((pred + bias) - y). Subtract the bias to recover the
    # uncorrected residual mean. All constant shifts preserve its variance.
    m = offset.Mean_Residual
    variance = offset.RMSE**2 - m**2
    if (variance < -1e-8).any() or (selected.RMSE < 0).any():
        raise ValueError(f"{surface}: invalid RMSE or residual variance")
    oracle = np.sqrt(variance.clip(lower=0))
    return pd.DataFrame({
        "surface": surface,
        "queries": offset.N_query,
        "raw_rmse": np.hypot(oracle, m - offset.anchor_bias_value),
        "oracle_offset_rmse": oracle,
        "offset_rmse": offset.RMSE,
        "offset_r2": offset.R2,
        "selected_r2": cv.R2,
        "selected_rmse": cv.RMSE,
        "chosen_candidate": cv.chosen_candidate,
        "beyond_offset": cv.chosen_candidate != "anchor_bias",
    }).reset_index()


def summaries(folds: pd.DataFrame, draws: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Average unrounded errors across draws first, then weight each target equally."""
    metrics = ["raw_rmse", "oracle_offset_rmse", "offset_rmse", "offset_r2",
               "selected_r2", "selected_rmse"]
    grouped = draws.groupby(["surface", "K"])
    per_target = grouped[metrics].mean()
    per_target["queries"] = grouped.queries.first()
    per_target["beyond_offset"] = grouped.beyond_offset.sum()
    per_target["draws"] = grouped.size()
    per_target["offset_min"] = grouped.offset_rmse.min()
    per_target["offset_max"] = grouped.offset_rmse.max()
    per_target = per_target.reset_index()
    tables = {"S17a": folds, "anchor_draws": draws, "anchor_by_target": per_target}
    macro = []
    for scope, targets in [("primary", SURFACES[:-1]), ("all", SURFACES)]:
        baseline = folds[folds.surface.isin(targets)]
        means = baseline.drop(columns=["surface", "queries"]).mean().to_dict()
        queries = baseline.queries.sum()
        macro.append({"scope": scope, "queries": queries, **means})
        rows = [{"K": 0, "queries": queries, "raw_rmse": means["raw_rmse"],
                 "oracle_offset_rmse": means["oracle_offset_rmse"],
                 "selected_r2": means["raw_r2"], "selected_rmse": means["raw_rmse"]}]
        for k, group in per_target[per_target.surface.isin(targets)].groupby("K"):
            rows.append({
                "K": k, "queries": group.queries.sum(), **group[metrics].mean().to_dict(),
                "beyond_offset": group.beyond_offset.sum(), "draws": group.draws.sum(),
            })
        tables[f"S50_{scope}"] = pd.DataFrame(rows)
    tables["S17c"] = pd.DataFrame(macro)
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--folds", type=Path, help="Train34B result root")
    inputs.add_argument("--tables", type=Path, help="Supporting/Prediction_Calibration directory")
    parser.add_argument("--anchors", type=Path, help="Train35A result root")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a new or empty output directory")
    if bool(args.folds) != bool(args.anchors):
        parser.error("Use --folds and --anchors together, or --tables alone")
    if args.tables:
        diagnostics = pd.read_csv(args.tables / "S17a.csv").set_index("surface")
        if not diagnostics.index.is_unique or set(diagnostics.index) != set(SURFACES):
            parser.error("Expected six distinct S17a targets")
        records = pd.read_csv(args.tables / "Train35A_draw_logs.csv")
    folds, draws = [], []
    for surface in SURFACES:
        if args.tables:
            fold = {"surface": surface, **diagnostics.loc[surface].to_dict()}
            fold["queries"] = int(fold["queries"])
            log = records
        else:
            folder = f"LOSO_{surface}"
            predictions = args.folds / folder / f"predicted_scores_{folder}.csv"
            scores = pd.read_csv(predictions, usecols=["Sequence", "surface", "Score", "predicted_score"])
            fold = evaluate_fold(scores, surface)
            log = pd.read_csv(args.anchors / folder / "predicted_score" / "train35A_results.csv")
        folds.append(fold)
        draws.append(evaluate_draws(log, fold))
    tables = summaries(pd.DataFrame(folds), pd.concat(draws, ignore_index=True))
    args.output.mkdir(exist_ok=True, parents=True)
    for name, table in tables.items():
        table.to_csv(args.output / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
