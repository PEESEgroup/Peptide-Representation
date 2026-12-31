"""Matched substitutions and isomers for Tables S33, S55–S58, S63 and S63a."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

PANEL = "matched_64_PE_PP_PET_counterfactual"
SURFACES = ("PE", "PP", "PET")
PAIRS = (("PE", "PP"), ("PE", "PET"), ("PP", "PET"))
CLASSES = {
    "Aromatic": "FWY", "Aliphatic": "AVILM", "Basic": "KRH",
    "Acidic": "DE", "Polar": "NQST", "Gly": "G",
}
AMINO_ACIDS = "".join(CLASSES.values())
SCALE_RANGE = (0.90 / 1.10, 1.10 / 0.90)
RATIOS = (0.5, SCALE_RANGE[0], 1.0, SCALE_RANGE[1], 2.0)
THRESHOLDS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)
PARENT_SEED = 42
CLUSTER_SEED = 42
S56_DRAWS = 20_000
S56_RANKS = (501, 19_501)  # Ordered values, counting from one.
S56_METRICS = ("agree", "E_positive", "E_D", "difference")


def read_panel(path: Path, panel: str = PANEL) -> pd.DataFrame:
    """Accept the combined prediction archive or a matched-only table."""
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        frame = pd.DataFrame(pq.read_table(path).to_pydict())
    else:
        frame = pd.read_csv(path, dtype={"sequence_id": str}, keep_default_na=False,
                            low_memory=False, float_precision="round_trip")
    if "source_dataset" in frame:
        frame = frame.loc[frame["source_dataset"] == panel].copy()
    elif panel != PANEL:
        raise ValueError("--panel requires a source_dataset column")
    return validate_panel(frame)


def validate_panel(frame: pd.DataFrame) -> pd.DataFrame:
    """Reject duplicate, partial or incorrectly paired mutation scans."""
    columns = {"sequence_id", "sequence", "surface", "position", "from_aa", "to_aa",
               "mutant_score", "delta_score"}
    missing = columns.difference(frame)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if frame.empty or frame[list(columns)].isna().any().any():
        raise ValueError("Empty panel or missing required values")
    df = frame.copy()
    df["sequence_id"] = df.sequence_id.astype(str)
    ids = df[["sequence_id", "sequence"]].drop_duplicates()
    if ids.sequence_id.duplicated().any() or ids.sequence.duplicated().any():
        raise ValueError("Each parent sequence must have one unique sequence_id")
    if not ids.sequence.str.fullmatch(f"[{AMINO_ACIDS}]{{12}}").all():
        raise ValueError("Parents must be 12-mers in the training alphabet")
    if set(df.surface) != set(SURFACES) or not df.position.isin(range(1, 13)).all():
        raise ValueError("Expected PE, PP and PET with positions 1–12")
    df["position"] = df.position.astype(int)
    if not df.to_aa.isin(list(AMINO_ACIDS + "CP")).all() or df.to_aa.eq(df.from_aa).any():
        raise ValueError("Expected canonical non-identity replacements")
    key = ["sequence_id", "surface", "position", "to_aa"]
    if df.duplicated(key).any():
        raise ValueError("Duplicate parent, polymer, position and replacement")
    for col in ("mutant_score", "delta_score", "wildtype_score"):
        if col in df:
            df[col] = df[col].astype(float)
            if not np.isfinite(df[col]).all():
                raise ValueError(f"Non-finite {col}")
    if "wildtype_score" in df:
        if df.groupby(["sequence_id", "surface"]).wildtype_score.nunique().max() > 1:
            raise ValueError("Inconsistent wild-type scores for a parent and polymer")
        if not np.allclose(df.mutant_score - df.wildtype_score, df.delta_score,
                           rtol=0, atol=1e-5):
            raise ValueError("Expected delta_score = mutant_score − wildtype_score")
    for row in df.itertuples(index=False):
        i = row.position - 1
        if row.sequence[i] != row.from_aa:
            raise ValueError("Starting residue disagrees with the parent sequence")
        if "mutant_sequence" in df and row.mutant_sequence != (
            row.sequence[:i] + row.to_aa + row.sequence[i + 1:]
        ):
            raise ValueError("Mutant sequence disagrees with the specified substitution")

    # The range, residue and uniqueness checks make the maximum row count exact.
    n_sites = len(ids) * len(SURFACES) * 12
    extra = df.to_aa.isin(["C", "P"]).sum()
    if len(df) - extra != 17 * n_sites or extra not in (0, 2 * n_sites):
        raise ValueError("Incomplete scan: supply all 17 or all 19 replacements at every site")
    return df


def classify(df: pd.DataFrame, legacy: bool = False) -> pd.DataFrame:
    classes = CLASSES.copy()
    if legacy:
        del classes["Gly"]
        classes.update({"Polar": "NQSTC", "Gly/Pro": "GP"})
    mapping = {aa: name for name, residues in classes.items() for aa in residues}
    edits = df.loc[df.from_aa.isin(mapping) & df.to_aa.isin(mapping)].copy()
    edits["source"] = edits.from_aa.map(mapping)
    edits["cls"] = edits.to_aa.map(mapping)
    edits["edit"] = edits.from_aa + ">" + edits.to_aa
    edits["region"] = edits.position.map({1: "N", 12: "C"}).fillna("internal")
    return edits


def draw_counts(n: int, draws: int, seed: int) -> np.ndarray:
    """Resample n units n times with replacement on every draw."""
    samples = np.random.default_rng(seed).integers(n, size=(draws, n))
    return np.array([np.bincount(row, minlength=n) for row in samples])


def summarise(values: pd.DataFrame, weights: np.ndarray, *, test: bool = False) -> pd.DataFrame:
    """One row per parent. Recompute the number contributing to each draw."""
    a = values.to_numpy(dtype=float)
    valid = np.isfinite(a)
    count = valid.sum(axis=0)
    if (count == 0).any():
        raise ValueError("At least one effect has no contributing parents")
    point = np.nanmean(a, axis=0)
    denominator = weights @ valid.astype(float)
    with np.errstate(invalid="ignore"):
        resampled = (weights @ np.nan_to_num(a)) / denominator
    out = values.columns.to_frame(index=False)
    out["n"] = count
    out["mean"] = point
    out["low"], out["high"] = np.nanquantile(resampled, [0.025, 0.975], axis=0)
    if test:
        exceedances = (abs(resampled - point) >= abs(point)).sum(axis=0)
        out["p"] = (1 + exceedances) / (1 + np.isfinite(resampled).sum(axis=0))
    return out


def adjust_bh(p_values: pd.Series) -> pd.Series:
    ordered = p_values.sort_values(kind="stable")
    scaled = ordered * len(ordered) / np.arange(1, len(ordered) + 1)
    return scaled.iloc[::-1].cummin().iloc[::-1].clip(upper=1).reindex(p_values.index)


def terminal_effects(edits: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    """Pair each exact directed edit at a terminus with its internal mean."""
    index = ["sequence_id", "surface", "cls"]
    raw = edits.groupby(index + ["edit", "region"]).delta_score.mean().unstack("region")
    ends = {}
    for end in ("N", "C"):
        contrast = raw[end] - raw.internal
        ends[end] = contrast.dropna().groupby(level=index).mean()
    within = pd.concat(ends, names=["terminal"]).unstack("surface")
    for left, right in PAIRS:
        within[left + "−" + right] = within[left] - within[right]
    values = within.unstack(["cls", "terminal"]).reindex(ids)
    if values.shape[1] != 72 or (values.count() < 5).any():
        raise ValueError("The full 72-test family requires at least five parents per contrast")
    return values


def joint_tests(values: pd.DataFrame, weights: np.ndarray) -> pd.DataFrame:
    results = summarise(values, weights, test=True)
    results["q"] = adjust_bh(results.p)
    return results.sort_values(["p", "surface", "cls", "terminal"])


def polar_sites(edits: pd.DataFrame) -> pd.DataFrame:
    """Compare replacements at the same N/Q/S/T site within each parent."""
    keep = (edits.source == "Polar") & edits.cls.isin(["Aromatic", "Aliphatic"])
    sites = edits[keep].pivot(
        index=["sequence_id", "surface", "position", "from_aa"],
        columns="to_aa", values="delta_score",
    )
    # Matching residue order for both property vectors is FWYAVILM.
    hydropathy = [2.8, -0.9, -1.3, 1.8, 4.2, 4.5, 3.8, 1.9]  # Kyte–Doolittle
    heavy_atoms = [7, 10, 8, 1, 3, 4, 4, 4]
    design = np.column_stack([np.ones(8), [1] * 3 + [0] * 5, hydropathy, heavy_atoms])
    scores = sites[list("FWYAVILM")].to_numpy()
    result = pd.DataFrame(index=sites.index)
    result["FWY"] = scores[:, :3].mean(axis=1)
    result["AVILM"] = scores[:, 3:].mean(axis=1)
    result["gap"] = result.FWY - result.AVILM
    result["adjusted"] = scores @ np.linalg.pinv(design)[1]
    result["F_minus_L"] = sites.F - sites.L
    result.columns.name = "contrast"
    return result


def isomer_pairs(edits: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replace identical starting residues at C and j, then average eligible j."""
    use = edits[
        edits.surface.isin(["PE", "PET"]) & edits.to_aa.isin(["E", "Q"])
        & ~edits.sequence.str[-1].isin(["E", "Q"]) & (edits.position > 1)
    ]
    keys = ["sequence", "surface", "from_aa", "to_aa"]
    cols = keys + ["position", "mutant_score"]
    sites = use.loc[use.position < 12, cols].merge(
        use.loc[use.position == 12, keys + ["mutant_score"]],
        on=keys, suffixes=("_internal", "_terminal"), validate="many_to_one",
    )
    if sites.empty:
        raise ValueError("No common internal and terminal sites for both Glu and Gln")
    sites["delta"] = sites.mutant_score_terminal - sites.mutant_score_internal
    wide = sites.groupby(["sequence", "to_aa", "surface"]).delta.mean().unstack(
        ["to_aa", "surface"]
    )
    parents = pd.DataFrame(index=wide.index)
    for residue in ("E", "Q"):
        for surface in ("PE", "PET"):
            parents[f"{residue}_d{surface}"] = wide[residue, surface]
        parents[f"{residue}_D"] = wide[residue, "PE"] - wide[residue, "PET"]
    parents["difference"] = parents.E_D - parents.Q_D
    parents["agree"] = (np.sign(parents.E_D) == np.sign(parents.Q_D)).where(
        (parents.E_D != 0) & (parents.Q_D != 0)
    )
    parents["opposite"] = parents.E_dPE * parents.E_dPET < 0
    parents["breakpoint"] = (parents.E_dPE / parents.E_dPET.where(parents.E_dPET != 0)).where(
        parents.E_dPE * parents.E_dPET > 0
    )
    return sites, parents


def hamming_clusters(sequences: pd.Index, distance: int) -> np.ndarray:
    """Single-linkage components in first-parent order, including singletons."""
    residues = np.array([list(seq) for seq in sequences])
    adjacency = (residues[:, None] != residues[None, :]).sum(axis=2) <= distance
    for i in range(len(sequences)):
        adjacency |= adjacency[:, [i]] & adjacency[[i], :]
    return np.unique(adjacency.argmax(axis=1), return_inverse=True)[1].ravel()


def _intervals(parents: pd.DataFrame, groups: np.ndarray, unit: str) -> pd.DataFrame:
    """Table S56. Draw units in first-parent order and weight each parent occurrence."""
    values = []
    for e, q in zip(parents.E_D, parents.Q_D):
        if not (np.isfinite(e) and np.isfinite(q) and e and q):
            raise ValueError("S56 requires finite, non-zero paired contrasts")
        values.append((int((e > 0) == (q > 0)), int(e > 0), e, e - q))
    units = [np.flatnonzero(groups == g).tolist() for g in range(int(groups.max()) + 1)]
    n = len(units)

    def means(rows):
        return tuple(math.fsum(col) / len(rows) for col in zip(*rows))

    # The parent and cluster schemes each start with a new Python RNG.
    rng = random.Random(CLUSTER_SEED)
    samples = [[] for _ in S56_METRICS]
    for _ in range(S56_DRAWS):
        sample = [values[i] for _ in range(n) for i in units[rng.randrange(n)]]
        for column, value in zip(samples, means(sample)):
            column.append(value)
    rows = []
    for name, estimate, column in zip(S56_METRICS, means(values), samples):
        column.sort()
        lo, hi = (column[rank - 1] for rank in S56_RANKS)
        rows.append((name, unit, len(values), n, S56_DRAWS, CLUSTER_SEED,
                     *S56_RANKS, estimate, lo, hi))
    return pd.DataFrame(rows, columns=[
        "statistic", "resampling_unit", "n_parents", "n_units", "draws", "seed",
        "lower_rank", "upper_rank", "estimate", "lower_95", "upper_95",
    ])


def cluster_intervals(parents: pd.DataFrame, distance: int) -> tuple[np.ndarray, pd.DataFrame]:
    groups = hamming_clusters(parents.index, distance)
    return groups + 1, _intervals(parents, groups, "cluster")


def s56_intervals(parents: pd.DataFrame) -> pd.DataFrame:
    # The S55 rows follow lexicographic sequence order, unlike S58's ID order.
    parents = parents.sort_index()
    if parents.index.has_duplicates or parents.empty:
        raise ValueError("Expected one row per parent sequence")
    clustered = cluster_intervals(parents, 2)[1]
    individual = _intervals(parents, np.arange(len(parents)), "parent")
    return pd.concat([clustered, individual], ignore_index=True)


def site_contrasts(sites: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """S63 averages over sites. S63a weights each contributing parent equally."""
    by_site = sites.groupby("surface").agg(
        sites=("gap", "size"), unadjusted=("gap", "mean"), adjusted=("adjusted", "mean"),
    )
    parent_means = sites.groupby(["sequence_id", "surface"]).FWY.mean()
    by_parent = parent_means.groupby("surface").agg(["size", "mean", "std"])
    by_parent = by_parent.rename(columns={"size": "parents"})
    by_parent["substitutions"] = by_site.sites * len(CLASSES["Aromatic"])
    by_parent["per_edit_mean"] = sites.groupby("surface").FWY.mean()
    by_site["per_parent_aro"] = by_parent["mean"]
    return tuple(t.reindex(SURFACES).rename_axis("polymer").reset_index()
                 for t in (by_site, by_parent))


def threshold_counts(parents: pd.DataFrame) -> pd.DataFrame:
    out = []
    for threshold in THRESHOLDS:
        keep = (parents.E_D.abs() > threshold) & (parents.Q_D.abs() > threshold)
        out.append({"threshold": threshold, "eligible": keep.sum(),
                    "agree": parents.loc[keep, "agree"].sum()})
    return pd.DataFrame(out)


def scale_counts(parents: pd.DataFrame, ratios: list[float]) -> pd.DataFrame:
    """Distinguish persistence of original shifts from new crossings."""
    original = parents.E_D > 0
    opposed = original & parents.opposite
    parallel = original & (parents.E_dPE * parents.E_dPET > 0)
    out = []
    for ratio in ratios:
        if not np.isfinite(ratio) or ratio <= 0:
            raise ValueError("Relative scale must be finite and positive")
        positive = parents.E_dPE - ratio * parents.E_dPET > 0
        out.append({
            "r": ratio, "original_opposed": opposed.sum(), "original_parallel": parallel.sum(),
            "retained_opposed": (positive & opposed).sum(),
            "retained_parallel": (positive & parallel).sum(),
            "all_positive": positive.sum(),
        })
    return pd.DataFrame(out)


def analyse(df: pd.DataFrame, ratios: list[float]) -> dict[str, pd.DataFrame]:
    """Compute all summaries from a validated matched scan."""
    ids = sorted(df.sequence_id.unique())
    weights = draw_counts(len(ids), 10_000, PARENT_SEED)
    edits = classify(df)
    terminal = terminal_effects(edits, ids)
    results = {
        f"primary72_{n}": joint_tests(terminal, weights[:n]) for n in (500, 10_000)
    }
    # Repeat the correction on the 60 remaining tests for the S58 sensitivity check.
    without_gly = terminal.loc[:, terminal.columns.get_level_values("cls") != "Gly"]
    results["S58_without_gly"] = joint_tests(without_gly, weights[:500])
    if len(df) > len(edits):
        legacy = terminal_effects(classify(df, legacy=True), ids)
        results["legacy72"] = joint_tests(legacy, weights[:500])
    means = edits.groupby(["sequence_id", "surface", "source", "cls"]).delta_score.mean()
    classes = means.unstack(["surface", "source", "cls"]).reindex(ids)
    results["primary_classes"] = summarise(classes.loc[:, classes.count() >= 5], weights)
    sites = polar_sites(edits)
    by_parent = sites.groupby(["sequence_id", "surface"]).mean().unstack("surface").reindex(ids)
    if (by_parent.count() < 5).any():
        raise ValueError("At least five parents with matched polar sites are required")
    results["S63_weighting"], results["S63a"] = site_contrasts(sites)
    results["matched_sites"] = sites.reset_index()
    results["matched"] = summarise(by_parent, weights)
    positions, parents = isomer_pairs(edits)
    results["isomer_sites"] = positions
    results["scale_sensitivity"] = scale_counts(parents, ratios)
    results["thresholds"] = threshold_counts(parents)
    for distance in (1, 2):
        parents[f"cluster{distance}"] = hamming_clusters(parents.index, distance) + 1
    results["S56_intervals"] = s56_intervals(parents)
    results["parents"] = parents.reset_index()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CSV, CSV.gz or Parquet")
    parser.add_argument("--output", type=Path, required=True, help="New analysis directory")
    parser.add_argument("--panel", default=PANEL, help="Exact source_dataset label")
    parser.add_argument("--ratio", action="append", type=float, default=[],
                        help="Additional relative PET scale, repeatable")
    parser.add_argument("--plot", action="store_true", help="Export supplementary diagnostics as SVG and PNG")
    args = parser.parse_args()
    df = read_panel(args.input, args.panel)
    ratios = sorted(set(RATIOS).union(args.ratio))
    results = analyse(df, ratios)
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a new or empty output directory to avoid mixing analyses")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, frame in results.items():
        frame.to_csv(args.output / f"{name}.csv", index=False)
    metadata = {
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "matched_rows": len(df), "parents": df.sequence_id.nunique(),
        "primary_rows": int(df.to_aa.isin(list(AMINO_ACIDS)).sum()),
        "primary_classes": CLASSES, "legacy_included": "legacy72" in results,
        "parent_seed": PARENT_SEED, "cluster_seed": CLUSTER_SEED,
        "numpy": np.__version__, "pandas": pd.__version__,
    }
    (args.output / "analysis.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if args.plot:
        from .diagnostics import plot

        plot(results, args.output)


if __name__ == "__main__":
    main()
