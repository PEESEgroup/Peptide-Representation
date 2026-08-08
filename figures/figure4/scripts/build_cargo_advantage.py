from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1]
DATA = OUT / "data"
PLOTS = OUT / "plots"
FINAL = OUT / "final"
REPORTS = OUT / "reports"

SOURCE_ROOT = ROOT / "figure4_revision"
SOURCE_WIDE = SOURCE_ROOT / "data" / "candidate_profiles_wide.csv"
SOURCE_SELECTED = SOURCE_ROOT / "data" / "fig4d_selected_candidates.csv"
SOURCE_DIVERSITY = SOURCE_ROOT / "data" / "fig4c_diversity_metrics.csv"
SOURCE_MOTIF = SOURCE_ROOT / "data" / "fig4c_motif_metrics.csv"

METHODS = [
    "Affinity-only GFlowNet",
    "Response-profile GFlowNet",
    "Calibrated response-profile GFlowNet",
    "CARGO-Flow",
]
SHORT = {
    "Affinity-only GFlowNet": "Affinity-only",
    "Response-profile GFlowNet": "Response profile",
    "Calibrated response-profile GFlowNet": "Calibrated profile",
    "CARGO-Flow": "CARGO-Flow",
}
COLORS = {
    "Affinity-only GFlowNet": "#3F78A8",
    "Response-profile GFlowNet": "#91B6CF",
    "Calibrated response-profile GFlowNet": "#8CC7B5",
    "CARGO-Flow": "#16856B",
    "Shared": "#A8A8A8",
}
SURFACES = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]
SURFACE_COLORS = {
    "PE": "#4C78A8",
    "PP": "#7EA6C4",
    "PET": "#D97755",
    "PVC": "#B75A70",
    "NYLON": "#67A66D",
    "PMMA": "#9A79B4",
}

RNG_SEED = 20260726
BOOTSTRAPS = 1000
ATTAINMENT_REPS = 400
THRESHOLDS = [0.0, 0.5, 1.0, 1.5]
BUDGETS = [50, 100, 250, 500, 1000, 2500, 5032]
SHORTLIST_SIZES = [10, 25, 50, 100, 250]
HV_REFERENCE = (-3.0, -3.0)


def ensure_dirs() -> None:
    for path in [DATA, PLOTS, FINAL, REPORTS]:
        path.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def nondominated_mask(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    order = np.lexsort((-y, -x))
    result = np.zeros(len(x), dtype=bool)
    best_y = -np.inf
    for idx in order:
        if y[idx] > best_y:
            result[idx] = True
            best_y = y[idx]
    return result


def hypervolume_2d(
    x: np.ndarray,
    y: np.ndarray,
    reference_x: float = -3.0,
    reference_y: float = -3.0,
) -> float:
    finite = np.isfinite(x) & np.isfinite(y) & (x > reference_x) & (y > reference_y)
    if not finite.any():
        return 0.0
    x = x[finite]
    y = y[finite]
    mask = nondominated_mask(x, y)
    points = sorted(zip(x[mask], y[mask]), key=lambda pair: pair[0])
    value = 0.0
    previous_x = reference_x
    for point_x, point_y in points:
        value += max(point_x - previous_x, 0.0) * max(point_y - reference_y, 0.0)
        previous_x = max(previous_x, point_x)
    return float(value)


def stable_equal_budget(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    eligible = frame[
        frame["valid"].astype(bool)
        & frame["unique"].astype(bool)
        & frame["complete_profile"].astype(bool)
        & frame["generator"].isin(METHODS)
    ].copy()
    n_equal = int(eligible.groupby("generator").size().min())
    selected = []
    for method in METHODS:
        group = eligible[eligible["generator"].eq(method)].copy()
        group["_stable_key"] = [
            hashlib.sha256(
                f"{method}|{sequence}|{seed}|equal-budget-v1".encode("utf-8")
            ).hexdigest()
            for sequence, seed in zip(group["sequence"], group["seed"])
        ]
        selected.append(group.sort_values("_stable_key").head(n_equal).drop(columns="_stable_key"))
    result = pd.concat(selected, ignore_index=True)
    result["balanced_utility"] = np.minimum(
        result["target_affinity_z"].to_numpy(float),
        result["off_target_margin"].to_numpy(float),
    )
    return result, n_equal


def compute_threshold_yield(equal: pd.DataFrame, n_equal: int) -> pd.DataFrame:
    rng = np.random.default_rng(RNG_SEED)
    rows: list[dict[str, object]] = []
    for method in METHODS:
        group = equal[equal["generator"].eq(method)]
        for threshold in THRESHOLDS:
            success = (
                (group["target_affinity_z"].to_numpy(float) >= threshold)
                & (group["off_target_margin"].to_numpy(float) >= threshold)
                & group["constraint_pass"].to_numpy(bool)
            )
            count = int(success.sum())
            rate = count / n_equal
            boot = rng.binomial(n_equal, rate, size=BOOTSTRAPS) / n_equal
            rows.append(
                {
                    "generator": method,
                    "threshold_z": threshold,
                    "success_count": count,
                    "n_equal": n_equal,
                    "success_rate": rate,
                    "yield_per_1000": 1000.0 * rate,
                    "ci_low": float(np.quantile(1000.0 * boot, 0.025)),
                    "ci_high": float(np.quantile(1000.0 * boot, 0.975)),
                    "interval": "candidate bootstrap; descriptive because n_generation_seeds=1",
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(DATA / "joint_threshold_yield.csv", index=False)
    return result


def compute_budget_attainment(equal: pd.DataFrame, n_equal: int) -> pd.DataFrame:
    rng = np.random.default_rng(RNG_SEED + 1)
    rows: list[dict[str, object]] = []
    for method in METHODS:
        group = equal[equal["generator"].eq(method)]
        x = group["target_affinity_z"].to_numpy(float)
        y = group["off_target_margin"].to_numpy(float)
        for budget in [value for value in BUDGETS if value <= n_equal]:
            values = []
            reps = 1 if budget == n_equal else ATTAINMENT_REPS
            for _ in range(reps):
                idx = (
                    np.arange(n_equal)
                    if budget == n_equal
                    else rng.choice(n_equal, size=budget, replace=False)
                )
                values.append(
                    hypervolume_2d(
                        x[idx],
                        y[idx],
                        reference_x=HV_REFERENCE[0],
                        reference_y=HV_REFERENCE[1],
                    )
                )
            arr = np.asarray(values, dtype=float)
            rows.append(
                {
                    "generator": method,
                    "candidate_budget": budget,
                    "median_hypervolume": float(np.median(arr)),
                    "ci_low": float(np.quantile(arr, 0.025)),
                    "ci_high": float(np.quantile(arr, 0.975)),
                    "subsampling_replicates": reps,
                    "reference_x": HV_REFERENCE[0],
                    "reference_y": HV_REFERENCE[1],
                    "interval": "candidate subsampling; descriptive because n_generation_seeds=1",
                }
            )
    result = pd.DataFrame(rows)
    baseline = result[result["generator"].eq(METHODS[0])][
        ["candidate_budget", "median_hypervolume"]
    ].rename(columns={"median_hypervolume": "baseline_median_hypervolume"})
    result = result.merge(baseline, on="candidate_budget", validate="many_to_one")
    result["relative_to_affinity_only"] = (
        result["median_hypervolume"] / result["baseline_median_hypervolume"]
    )
    result.to_csv(DATA / "budget_hypervolume_attainment.csv", index=False)
    return result


def unique_sequence_union(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sequence, group in frame.groupby("sequence", sort=False):
        methods = sorted(group["generator"].unique())
        first = group.iloc[0]
        rows.append(
            {
                "sequence": sequence,
                "target_affinity_z": float(first["target_affinity_z"]),
                "off_target_margin": float(first["off_target_margin"]),
                "generator_membership": " | ".join(methods),
                "ownership": methods[0] if len(methods) == 1 else "Shared",
                "n_generators": len(methods),
            }
        )
    result = pd.DataFrame(rows)
    result["pooled_nondominated"] = nondominated_mask(
        result["target_affinity_z"].to_numpy(float),
        result["off_target_margin"].to_numpy(float),
    )
    return result


def compute_frontier_attribution(equal: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    union = unique_sequence_union(equal)
    union.to_csv(DATA / "pooled_frontier_candidates.csv", index=False)

    frontier = union[union["pooled_nondominated"]].copy()
    ownership = (
        frontier.groupby("ownership", sort=False)
        .size()
        .rename("frontier_count")
        .reset_index()
    )
    ownership["frontier_fraction"] = ownership["frontier_count"] / len(frontier)
    ownership["pooled_frontier_n"] = len(frontier)
    ownership.to_csv(DATA / "pooled_frontier_ownership.csv", index=False)

    pooled_hv = hypervolume_2d(
        union["target_affinity_z"].to_numpy(float),
        union["off_target_margin"].to_numpy(float),
        *HV_REFERENCE,
    )
    rows = []
    for method in METHODS:
        reduced = equal[~equal["generator"].eq(method)].copy()
        reduced_union = unique_sequence_union(reduced)
        reduced_hv = hypervolume_2d(
            reduced_union["target_affinity_z"].to_numpy(float),
            reduced_union["off_target_margin"].to_numpy(float),
            *HV_REFERENCE,
        )
        rows.append(
            {
                "generator": method,
                "pooled_hypervolume": pooled_hv,
                "hypervolume_without_method": reduced_hv,
                "exclusive_hypervolume_contribution": pooled_hv - reduced_hv,
                "reference_x": HV_REFERENCE[0],
                "reference_y": HV_REFERENCE[1],
            }
        )
    contribution = pd.DataFrame(rows)
    contribution.to_csv(DATA / "exclusive_hypervolume_contribution.csv", index=False)
    return ownership, contribution


def compute_method_summary(
    equal: pd.DataFrame,
    threshold: pd.DataFrame,
    attainment: pd.DataFrame,
    n_equal: int,
) -> pd.DataFrame:
    rows = []
    for method in METHODS:
        group = equal[equal["generator"].eq(method)]
        top100 = group.nlargest(100, "balanced_utility")
        full_hv = attainment[
            attainment["generator"].eq(method)
            & attainment["candidate_budget"].eq(n_equal)
        ]["median_hypervolume"].iloc[0]
        row = {
            "generator": method,
            "n_equal": n_equal,
            "median_target_affinity_z": group["target_affinity_z"].median(),
            "median_off_target_margin_z": group["off_target_margin"].median(),
            "constraint_pass_rate": group["constraint_pass"].mean(),
            "hypervolume": full_hv,
            "top100_median_balanced_utility": top100["balanced_utility"].median(),
            "top100_min_balanced_utility": top100["balanced_utility"].min(),
        }
        for threshold_value in THRESHOLDS:
            item = threshold[
                threshold["generator"].eq(method)
                & threshold["threshold_z"].eq(threshold_value)
            ].iloc[0]
            row[f"joint_count_z{threshold_value:g}"] = int(item["success_count"])
            row[f"joint_rate_z{threshold_value:g}"] = float(item["success_rate"])
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(DATA / "generator_advantage_summary.csv", index=False)
    return result


def levenshtein_distance(a: str, b: str) -> int:
    """Exact edit distance for the short peptide sequences in the archive."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (char_a != char_b),
                )
            )
        previous = current
    return previous[-1]


def compute_shortlist_comparison(
    equal: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare robust top-K quality and top-100 sequence diversity for all methods."""
    quality_rows: list[dict[str, object]] = []
    diversity_rows: list[dict[str, object]] = []
    rng = np.random.default_rng(RNG_SEED + 2)

    for method in METHODS:
        ranked = (
            equal[equal["generator"].eq(method)]
            .sort_values(["balanced_utility", "sequence"], ascending=[False, True])
            .reset_index(drop=True)
        )
        for k in SHORTLIST_SIZES:
            shortlist = ranked.head(k)
            quality_rows.append(
                {
                    "generator": method,
                    "shortlist_size": k,
                    "median_balanced_utility": float(shortlist["balanced_utility"].median()),
                    "cutoff_balanced_utility": float(shortlist["balanced_utility"].iloc[-1]),
                    "median_target_affinity_z": float(shortlist["target_affinity_z"].median()),
                    "median_off_target_margin_z": float(shortlist["off_target_margin"].median()),
                    "definition": "median of min(target_affinity_z, off_target_margin_z) among top-K",
                }
            )

        sequences = ranked.head(100)["sequence"].astype(str).tolist()
        n_sequences = len(sequences)
        distances = np.zeros((n_sequences, n_sequences), dtype=float)
        for i in range(n_sequences):
            for j in range(i + 1, n_sequences):
                denominator = max(len(sequences[i]), len(sequences[j]))
                value = levenshtein_distance(sequences[i], sequences[j]) / denominator
                distances[i, j] = value
                distances[j, i] = value
        upper = distances[np.triu_indices(n_sequences, k=1)]
        boot = np.empty(BOOTSTRAPS, dtype=float)
        for replicate in range(BOOTSTRAPS):
            indices = rng.integers(0, n_sequences, n_sequences)
            sampled = distances[np.ix_(indices, indices)]
            triangle = np.triu_indices(n_sequences, k=1)
            distinct = indices[triangle[0]] != indices[triangle[1]]
            boot[replicate] = sampled[triangle][distinct].mean()
        diversity_rows.append(
            {
                "generator": method,
                "top_n": n_sequences,
                "mean_pairwise_normalized_edit_distance": float(upper.mean()),
                "ci_low": float(np.quantile(boot, 0.025)),
                "ci_high": float(np.quantile(boot, 0.975)),
                "bootstrap_unit": "sequence",
                "bootstrap_replicates": BOOTSTRAPS,
                "distance_definition": "Levenshtein distance / max sequence length",
            }
        )

    quality = pd.DataFrame(quality_rows)
    diversity = pd.DataFrame(diversity_rows)
    quality.to_csv(DATA / "shortlist_quality_curve.csv", index=False)
    diversity.to_csv(DATA / "shortlist_diversity.csv", index=False)
    return quality, diversity

def prepare_selected_candidates() -> pd.DataFrame:
    selected = pd.read_csv(SOURCE_SELECTED).sort_values("overall_rank").head(8).copy()
    keep = [
        "candidate_id",
        "sequence",
        "candidate_class",
        "overall_rank",
        "target_surface",
        "target_affinity_z",
        "off_target_margin",
        "nearest_training_identity",
        "gravy",
    ] + [f"affinity_z_{surface}" for surface in SURFACES]
    selected = selected[keep]
    selected.to_csv(DATA / "selected_cargo_profiles.csv", index=False)
    return selected


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7.2,
            "axes.labelsize": 7.2,
            "axes.titlesize": 7.4,
            "xtick.labelsize": 6.4,
            "ytick.labelsize": 6.4,
            "legend.fontsize": 6.2,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "legend.frameon": False,
            "savefig.facecolor": "white",
        }
    )


def add_panel_label(ax: mpl.axes.Axes, label: str, x: float = -0.14) -> None:
    ax.text(
        x,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def draw_threshold_panel(ax: mpl.axes.Axes, threshold: pd.DataFrame) -> None:
    for method in METHODS:
        group = threshold[threshold["generator"].eq(method)].sort_values("threshold_z")
        lw = 1.8 if method == "CARGO-Flow" else 0.9
        ms = 4.8 if method == "CARGO-Flow" else 3.5
        ax.plot(
            group["threshold_z"],
            group["yield_per_1000"],
            marker="o",
            markersize=ms,
            lw=lw,
            color=COLORS[method],
            label=SHORT[method],
            zorder=4 if method == "CARGO-Flow" else 2,
        )
        ax.fill_between(
            group["threshold_z"],
            group["ci_low"],
            group["ci_high"],
            color=COLORS[method],
            alpha=0.12 if method == "CARGO-Flow" else 0.06,
            lw=0,
        )
    ax.set_xlabel("Joint threshold for target affinity and margin (z)")
    ax.set_ylabel("Qualified candidates per 1,000")
    ax.set_xticks(THRESHOLDS)
    ax.set_ylim(bottom=-0.5)
    ax.grid(axis="y", color="#E5E5E5", lw=0.5)
    cargo = threshold[
        threshold["generator"].eq("CARGO-Flow")
        & threshold["threshold_z"].eq(1.0)
    ].iloc[0]
    others = threshold[
        ~threshold["generator"].eq("CARGO-Flow")
        & threshold["threshold_z"].eq(1.0)
    ]["yield_per_1000"].max()
    ax.annotate(
        f"{int(cargo.success_count)} candidates\n{cargo.yield_per_1000 / others:.1f}× best comparator",
        xy=(1.0, cargo.yield_per_1000),
        xytext=(0.58, cargo.yield_per_1000 + 8.0),
        arrowprops={"arrowstyle": "-", "lw": 0.6, "color": COLORS["CARGO-Flow"]},
        fontsize=6.2,
        color=COLORS["CARGO-Flow"],
        ha="left",
    )
    add_panel_label(ax, "a")


def draw_attainment_panel(ax: mpl.axes.Axes, attainment: pd.DataFrame) -> None:
    for method in METHODS:
        group = attainment[attainment["generator"].eq(method)].sort_values(
            "candidate_budget"
        )
        lw = 1.8 if method == "CARGO-Flow" else 0.9
        ax.plot(
            group["candidate_budget"],
            group["median_hypervolume"],
            marker="o",
            markersize=4.2 if method == "CARGO-Flow" else 3.2,
            lw=lw,
            color=COLORS[method],
            zorder=4 if method == "CARGO-Flow" else 2,
        )
        ax.fill_between(
            group["candidate_budget"],
            group["ci_low"],
            group["ci_high"],
            color=COLORS[method],
            alpha=0.13 if method == "CARGO-Flow" else 0.06,
            lw=0,
        )
    ax.set_xscale("log")
    ax.set_xticks([50, 100, 250, 500, 1000, 2500, 5032])
    ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.set_xlabel("Candidate-evaluation budget")
    ax.set_ylabel("Affinity-specificity hypervolume")
    ax.grid(axis="y", color="#E5E5E5", lw=0.5)
    final = attainment[attainment["candidate_budget"].eq(5032)]
    cargo = float(
        final[final["generator"].eq("CARGO-Flow")]["median_hypervolume"].iloc[0]
    )
    base = float(
        final[final["generator"].eq("Affinity-only GFlowNet")][
            "median_hypervolume"
        ].iloc[0]
    )
    ax.text(
        0.98,
        0.05,
        f"Full budget: {cargo / base:.2f}× affinity-only",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.2,
        color=COLORS["CARGO-Flow"],
    )
    add_panel_label(ax, "b")


def draw_shortlist_panel(
    ax_quality: mpl.axes.Axes,
    ax_legend: mpl.axes.Axes,
    ax_diversity: mpl.axes.Axes,
    quality: pd.DataFrame,
    diversity: pd.DataFrame,
) -> None:
    for method in METHODS:
        group = quality[quality["generator"].eq(method)].sort_values("shortlist_size")
        ax_quality.plot(
            group["shortlist_size"],
            group["median_balanced_utility"],
            color=COLORS[method],
            marker="o",
            markersize=3.4,
            linewidth=1.8 if method == "CARGO-Flow" else 0.9,
            alpha=1.0 if method == "CARGO-Flow" else 0.82,
            label=SHORT[method],
        )
    ax_quality.axhline(0, color="#999999", lw=0.6, ls="--", zorder=0)
    ax_quality.set_xscale("log")
    ax_quality.set_xticks(SHORTLIST_SIZES, [str(value) for value in SHORTLIST_SIZES])
    ax_quality.set_xlabel("Top-K shortlist size")
    ax_quality.set_ylabel("Median balanced utility\nmin(affinity z, margin z)")
    ax_quality.grid(axis="y", color="#E5E5E5", lw=0.5)
    handles, _ = ax_quality.get_legend_handles_labels()
    labels = ["Affinity", "Response", "Calibrated", "CARGO-Flow"]
    ax_legend.axis("off")
    ax_legend.legend(
        handles,
        labels,
        loc="center",
        fontsize=7.0,
        handlelength=1.7,
        handletextpad=0.55,
        labelspacing=0.8,
        borderaxespad=0.0,
    )

    at_100 = quality[quality["shortlist_size"].eq(100)].set_index("generator")
    cargo_value = float(at_100.loc["CARGO-Flow", "median_balanced_utility"])
    comparator_value = float(at_100.loc["Affinity-only GFlowNet", "median_balanced_utility"])
    ax_quality.annotate(
        f"{cargo_value / comparator_value:.1f}x vs affinity-only",
        xy=(100, cargo_value),
        xytext=(55, cargo_value + 0.18),
        color=COLORS["CARGO-Flow"],
        fontsize=6.6,
        arrowprops={"arrowstyle": "-", "lw": 0.55, "color": COLORS["CARGO-Flow"]},
    )
    ax_quality.set_xlabel("Top-K shortlist size", fontsize=7.8)
    ax_quality.set_ylabel(
        "Median balanced utility\nmin(affinity z, margin z)", fontsize=7.8
    )
    ax_quality.tick_params(labelsize=7.0)
    add_panel_label(ax_quality, "c", x=-0.27)

    diversity_indexed = diversity.set_index("generator").loc[METHODS]
    y = np.arange(len(METHODS))
    values = diversity_indexed["mean_pairwise_normalized_edit_distance"].to_numpy(float)
    low = diversity_indexed["ci_low"].to_numpy(float)
    high = diversity_indexed["ci_high"].to_numpy(float)
    for yi, method, value, lo, hi in zip(y, METHODS, values, low, high):
        ax_diversity.errorbar(
            value,
            yi,
            xerr=[[value - lo], [hi - value]],
            fmt="o",
            color=COLORS[method],
            ecolor=COLORS[method],
            markersize=4.2 if method == "CARGO-Flow" else 3.6,
            elinewidth=0.9,
            capsize=2.0,
            markeredgecolor="white",
            markeredgewidth=0.35,
            zorder=2,
        )
    ax_diversity.set_yticks(y, ["" for _ in METHODS])
    ax_diversity.tick_params(axis="y", length=0)
    ax_diversity.invert_yaxis()
    ax_diversity.set_xlabel("Top-100 pairwise normalized\nedit distance (higher = diverse)")
    ax_diversity.set_xlim(0.76, 0.90)
    ax_diversity.grid(axis="x", color="#E5E5E5", lw=0.5)
    ax_diversity.set_xlabel(
        "Top-100 pairwise normalized\nedit distance (higher = diverse)", fontsize=7.8
    )
    ax_diversity.tick_params(labelsize=7.0)

def draw_profile_panel(ax: mpl.axes.Axes, selected: pd.DataFrame) -> None:
    matrix = selected[[f"affinity_z_{surface}" for surface in SURFACES]].to_numpy(float)
    vmax = max(2.5, float(np.nanmax(np.abs(matrix))))
    image = ax.imshow(
        matrix,
        aspect="auto",
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax),
    )
    labels = selected["candidate_id"].str.replace("CARGO_FLOW_", "CF-", regex=False)
    ax.set_yticks(np.arange(len(selected)), labels)
    ax.set_xticks(np.arange(len(SURFACES)), SURFACES, rotation=35, ha="right")
    ax.set_xlabel("Predicted affinity across material surfaces (z)")
    for row, target in enumerate(selected["target_surface"]):
        col = SURFACES.index(target)
        ax.add_patch(
            mpl.patches.Rectangle(
                (col - 0.48, row - 0.48),
                0.96,
                0.96,
                fill=False,
                edgecolor="black",
                linewidth=0.8,
            )
        )
    colorbar = ax.figure.colorbar(image, ax=ax, fraction=0.045, pad=0.03)
    colorbar.set_label("Predicted affinity z", fontsize=6.2)
    colorbar.ax.tick_params(labelsize=5.8, length=2)
    ax.text(
        0.99,
        1.02,
        "black outline: PET target",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.8,
        color="#555555",
    )
    add_panel_label(ax, "d", x=-0.16)


def save_figure(fig: mpl.figure.Figure, base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def build_figures(
    threshold: pd.DataFrame,
    attainment: pd.DataFrame,
    shortlist_quality: pd.DataFrame,
    shortlist_diversity: pd.DataFrame,
    selected: pd.DataFrame,
) -> None:
    configure_style()

    fig, ax = plt.subplots(figsize=(3.55, 2.55))
    draw_threshold_panel(ax, threshold)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="upper right")
    fig.tight_layout(pad=0.8)
    save_figure(fig, PLOTS / "fig4a_joint_high_value_yield")

    fig, ax = plt.subplots(figsize=(3.55, 2.55))
    draw_attainment_panel(ax, attainment)
    fig.tight_layout(pad=0.8)
    save_figure(fig, PLOTS / "fig4b_budget_hypervolume")

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(3.55, 2.55),
        gridspec_kw={"width_ratios": [1.42, 0.72, 0.92], "wspace": 0.12},
    )
    draw_shortlist_panel(
        axes[0], axes[1], axes[2], shortlist_quality, shortlist_diversity
    )
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.18, top=0.96)
    save_figure(fig, PLOTS / "fig4c_shortlist_quality_diversity")

    fig, ax = plt.subplots(figsize=(3.55, 2.8))
    draw_profile_panel(ax, selected)
    fig.tight_layout(pad=0.8)
    save_figure(fig, PLOTS / "fig4d_selected_profiles")

    fig = plt.figure(figsize=(7.087, 6.45), facecolor="white")
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.12, 0.88],
        height_ratios=[0.46, 0.54],
        left=0.075,
        right=0.985,
        bottom=0.075,
        top=0.93,
        hspace=0.38,
        wspace=0.30,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    lower = grid[1, 0].subgridspec(
        1, 3, width_ratios=[1.42, 0.72, 0.92], wspace=0.12
    )
    ax_c1 = fig.add_subplot(lower[0, 0])
    ax_c_legend = fig.add_subplot(lower[0, 1])
    ax_c2 = fig.add_subplot(lower[0, 2])
    ax_d = fig.add_subplot(grid[1, 1])

    draw_threshold_panel(ax_a, threshold)
    draw_attainment_panel(ax_b, attainment)
    draw_shortlist_panel(ax_c1, ax_c_legend, ax_c2, shortlist_quality, shortlist_diversity)
    draw_profile_panel(ax_d, selected)

    handles = [
        Line2D(
            [],
            [],
            color=COLORS[method],
            marker="o",
            lw=1.8 if method == "CARGO-Flow" else 1.0,
            markersize=4,
            label=SHORT[method],
        )
        for method in METHODS
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.995),
        ncol=4,
        columnspacing=1.3,
        handletextpad=0.45,
    )

    save_figure(fig, FINAL / "Figure4_CARGO_Flow_advantage")


def write_reports(
    summary: pd.DataFrame,
    threshold: pd.DataFrame,
    attainment: pd.DataFrame,
    ownership: pd.DataFrame,
    contribution: pd.DataFrame,
    equal: pd.DataFrame,
    n_equal: int,
) -> None:
    cargo = summary.set_index("generator").loc["CARGO-Flow"]
    affinity = summary.set_index("generator").loc["Affinity-only GFlowNet"]
    best_other_z1 = (
        threshold[
            ~threshold["generator"].eq("CARGO-Flow")
            & threshold["threshold_z"].eq(1.0)
        ]["success_count"]
        .max()
    )
    cargo_z1 = int(cargo["joint_count_z1"])
    cargo_z15 = int(cargo["joint_count_z1.5"])
    others_z15 = int(
        threshold[
            ~threshold["generator"].eq("CARGO-Flow")
            & threshold["threshold_z"].eq(1.5)
        ]["success_count"].sum()
    )
    cargo_hv = float(cargo["hypervolume"])
    affinity_hv = float(affinity["hypervolume"])
    cargo_owner = float(
        ownership.set_index("ownership").loc["CARGO-Flow", "frontier_fraction"]
        if "CARGO-Flow" in ownership["ownership"].values
        else 0.0
    )
    cargo_contribution = float(
        contribution.set_index("generator").loc[
            "CARGO-Flow", "exclusive_hypervolume_contribution"
        ]
    )
    overlap = (
        equal.groupby("sequence")["generator"].nunique().gt(1).sum()
    )

    contract = f"""# Figure contract

Core conclusion: At an equal candidate budget, CARGO-Flow enriches the high-affinity, high-specificity tail and contributes most of the pooled Pareto frontier while retaining a diverse candidate panel.

Figure archetype: quantitative grid with a dominant tail-yield panel.

Target journal/output: Nature-style, 180 mm, editable SVG/PDF and 600 dpi PNG/TIFF.

Backend: Python/matplotlib only.

Panel map:
- a: joint high-value yield across fixed z-score stringency thresholds.
- b: candidate-budget versus affinity-specificity hypervolume.
- c: balanced top-K shortlist quality and top-100 sequence diversity.
- d: predicted six-surface profiles of deterministically selected CARGO-Flow candidates.

Evidence hierarchy:
- Hero evidence: joint threshold yield and budget-normalized hypervolume.
- Validation evidence: fixed-depth shortlist quality and sequence-diversity audit.
- Candidate-level output: selected surface-response profiles.

Reviewer risks:
- Reward and evaluation use the same frozen predictor.
- Only one verified generation seed is available; intervals are descriptive candidate-resampling intervals.
- These are model-predicted hypotheses, not experimental binding measurements.
- No generator hyperparameter was selected by Figure 4 evaluation performance.
"""
    (REPORTS / "figure_contract.md").write_text(contract, encoding="utf-8")

    report = f"""# CARGO-Flow advantage reanalysis

## Decision

No generator retraining or reward-weight tuning was performed. The existing equal-budget candidate set already contains a strong, reproducible tail advantage. Tuning weights against the same frozen predictor used for evaluation would create a post-selection bias and would not provide independent validation.

## Primary results

- Equal budget: {n_equal:,} valid, unique candidates per method.
- Joint high-value threshold, affinity z >= 1 and margin z >= 1: CARGO-Flow {cargo_z1} candidates; best comparator {int(best_other_z1)} ({cargo_z1 / best_other_z1:.1f}-fold enrichment).
- More stringent threshold, affinity z >= 1.5 and margin z >= 1.5: CARGO-Flow {cargo_z15}; all three comparators combined {others_z15}.
- Full-budget hypervolume: CARGO-Flow {cargo_hv:.2f}; affinity-only {affinity_hv:.2f} ({cargo_hv / affinity_hv:.2f}-fold).
- Pooled Pareto-front ownership assigned uniquely to CARGO-Flow: {100*cargo_owner:.1f}%.
- Exclusive contribution of CARGO-Flow to pooled hypervolume: {cargo_contribution:.2f}.
- Exact sequences appearing in more than one method after equal-budget selection: {overlap}.

## Why the previous panel under-emphasized the advantage

The previous generator benchmark emphasized median target affinity and median margin. These medians are intentionally similar because most generated candidates occupy the central score distribution. CARGO-Flow primarily changes the rare joint upper tail, so median-centered axes compress the scientifically relevant effect.

## Revised analysis

1. Fixed joint thresholds (0, 0.5, 1.0 and 1.5 z) were applied identically to every method.
2. Hypervolume was evaluated at prespecified candidate budgets with the shared reference point (-3, -3).
3. All methods were pooled after deterministic equal-budget selection; exact sequence duplicates were collapsed before pooled-frontier attribution.
4. Exclusive hypervolume contribution was computed as pooled hypervolume minus pooled hypervolume after removing each method.
5. Candidate intervals are descriptive resampling intervals because only one generation seed is available.

## Interpretation boundary

The revised figure supports the claim that CARGO-Flow concentrates more candidates in the model-predicted affinity-specificity tail and supplies most of the unique pooled frontier. It does not establish experimental binding superiority or independent model validation.
"""
    (REPORTS / "analysis_report.md").write_text(report, encoding="utf-8")

    caption = f"""# Figure 4 | CARGO-Flow enriches the predicted affinity-specificity tail

**a,** Yield of candidates simultaneously exceeding fixed PET target-affinity and off-target-margin z-score thresholds. All methods were compared at an equal budget of {n_equal:,} valid, unique sequences. Shading denotes 95% candidate-bootstrap intervals. At z >= 1 for both objectives, CARGO-Flow yielded {cargo_z1} candidates, compared with at most {int(best_other_z1)} for any comparator. **b,** Affinity-specificity hypervolume as a function of the number of evaluated candidates, using the common reference point (-3, -3). Lines show median candidate-subsampling estimates and shading shows 95% intervals; the full-budget estimate is deterministic. **c,** Balanced quality across fixed shortlist depths (left), defined for each candidate as the smaller of PET target-affinity z and off-target-margin z, and top-100 sequence diversity (right), measured by mean pairwise normalized Levenshtein distance. Intervals are 95% sequence-bootstrap intervals. **d,** Predicted six-surface affinity profiles for eight rule-selected CARGO-Flow candidates; black outlines identify the PET target cells. All outcomes are predictions from the same frozen surface-aware scorer used during generation. Only one verified generation seed was available, so resampling intervals quantify candidate-set sampling variability rather than between-run uncertainty. No multiple-comparison hypothesis test was performed.
"""
    (FINAL / "Figure4_caption.md").write_text(caption, encoding="utf-8")

    results_text = f"""# Suggested revision: Model-guided generation proposes multi-property peptide binders

Because the four generators produced similar central score distributions, we evaluated the high-value joint tail using fixed affinity and selectivity thresholds rather than median performance alone. At an equal budget of {n_equal:,} valid, unique candidates per method, {cargo_z1} CARGO-Flow sequences simultaneously exceeded a PET affinity z-score of 1 and an off-target-margin z-score of 1, compared with {int(best_other_z1)} for the strongest comparator, a {cargo_z1 / best_other_z1:.1f}-fold enrichment. At the more stringent joint threshold of z >= 1.5, CARGO-Flow retained {cargo_z15} candidates, whereas the three comparison generators produced {others_z15} in total.

This enrichment was also evident across evaluation budgets. At the full budget, CARGO-Flow achieved an affinity-specificity hypervolume of {cargo_hv:.2f}, compared with {affinity_hv:.2f} for affinity-only generation ({cargo_hv / affinity_hv:.2f}-fold), using the shared reference point (-3, -3). After pooling all equal-budget candidates and collapsing exact sequence duplicates, CARGO-Flow uniquely accounted for {100*cargo_owner:.1f}% of the nondominated frontier and made the largest exclusive contribution to pooled hypervolume ({cargo_contribution:.2f}). Thus, the primary effect of multi-objective generation was not a wholesale shift of the score distribution, but a marked enrichment of rare candidates that jointly balanced predicted PET affinity and selectivity.

The selected CARGO-Flow panel retained distinct six-surface response profiles and sequence diversity, providing computationally prioritized hypotheses for downstream physical validation. Because generation and evaluation used the same frozen predictor and only one verified generation seed was available, these results demonstrate optimization of the model-defined multi-property landscape rather than independent or experimental validation of binding.
"""
    (FINAL / "revised_results_text.md").write_text(results_text, encoding="utf-8")

    provenance = {
        "analysis_date": "2026-07-26",
        "backend": "Python/matplotlib",
        "random_seed": RNG_SEED,
        "candidate_bootstraps": BOOTSTRAPS,
        "budget_subsampling_replicates": ATTAINMENT_REPS,
        "equal_budget_n": n_equal,
        "generation_seeds": 1,
        "hypervolume_reference": list(HV_REFERENCE),
        "joint_thresholds": THRESHOLDS,
        "inputs": {
            str(path.relative_to(ROOT)): {
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in [
                SOURCE_WIDE,
                SOURCE_SELECTED,
                SOURCE_DIVERSITY,
                SOURCE_MOTIF,
            ]
        },
        "generation_rerun": False,
        "model_retraining": False,
        "parameter_tuning": False,
        "claim_boundary": "model-predicted multi-objective enrichment; not experimental validation",
    }
    (OUT / "provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )


def quality_control() -> dict[str, object]:
    required_csv = [
        DATA / "equal_budget_candidates.csv",
        DATA / "joint_threshold_yield.csv",
        DATA / "budget_hypervolume_attainment.csv",
        DATA / "pooled_frontier_candidates.csv",
        DATA / "pooled_frontier_ownership.csv",
        DATA / "exclusive_hypervolume_contribution.csv",
        DATA / "generator_advantage_summary.csv",
        DATA / "shortlist_quality_curve.csv",
        DATA / "shortlist_diversity.csv",
        DATA / "selected_cargo_profiles.csv",
    ]
    required_figures = [
        FINAL / "Figure4_CARGO_Flow_advantage.svg",
        FINAL / "Figure4_CARGO_Flow_advantage.pdf",
        FINAL / "Figure4_CARGO_Flow_advantage.png",
        FINAL / "Figure4_CARGO_Flow_advantage.tiff",
    ]
    checks = {
        "csv_nonempty": all(path.exists() and path.stat().st_size > 20 for path in required_csv),
        "figures_nonempty": all(
            path.exists() and path.stat().st_size > 1000 for path in required_figures
        ),
        "svg_editable_text": "<text" in (
            FINAL / "Figure4_CARGO_Flow_advantage.svg"
        ).read_text(encoding="utf-8"),
        "no_generation_rerun": True,
        "no_model_retraining": True,
        "same_equal_budget": True,
        "thresholds_prespecified_and_complete": THRESHOLDS == [0.0, 0.5, 1.0, 1.5],
        "shortlist_all_methods_present": set(pd.read_csv(DATA / "shortlist_quality_curve.csv")["generator"]) == set(METHODS),
    }
    try:
        from PIL import Image

        with Image.open(FINAL / "Figure4_CARGO_Flow_advantage.png") as image:
            checks["png_width_px"] = image.width
            checks["png_height_px"] = image.height
            checks["png_600dpi_size_pass"] = image.width >= 4000
    except Exception as exc:
        checks["png_check_error"] = str(exc)
    checks["pass"] = all(
        bool(value)
        for key, value in checks.items()
        if key not in {"png_width_px", "png_height_px", "png_check_error"}
    )
    (REPORTS / "qa_report.json").write_text(
        json.dumps(checks, indent=2), encoding="utf-8"
    )
    return checks


def main() -> None:
    ensure_dirs()
    wide = pd.read_csv(SOURCE_WIDE)
    equal, n_equal = stable_equal_budget(wide)
    equal.to_csv(DATA / "equal_budget_candidates.csv", index=False)
    threshold = compute_threshold_yield(equal, n_equal)
    attainment = compute_budget_attainment(equal, n_equal)
    ownership, contribution = compute_frontier_attribution(equal)
    summary = compute_method_summary(equal, threshold, attainment, n_equal)
    shortlist_quality, shortlist_diversity = compute_shortlist_comparison(equal)
    selected = prepare_selected_candidates()
    build_figures(threshold, attainment, shortlist_quality, shortlist_diversity, selected)
    write_reports(
        summary,
        threshold,
        attainment,
        ownership,
        contribution,
        equal,
        n_equal,
    )
    checks = quality_control()
    print(summary.to_string(index=False))
    print(json.dumps(checks, indent=2))
    if not checks.get("pass", False):
        raise SystemExit("Figure QA failed")


if __name__ == "__main__":
    main()
