#!/usr/bin/env python
"""Audit and draw Supplementary Fig. 2 from the frozen six-surface atlas.

Project inputs are opened read-only. All generated files are written beside
this script.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image
from pypdf import PdfReader


VERSION = "1.0.0"
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SUPP1 = ROOT / "figures" / "supplementary" / "Supplementary_Fig1"
SURFACES = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]
DISPLAY = {"PE": "PE", "PP": "PP", "PET": "PET", "PVC": "PVC", "NYLON": "nylon", "PMMA": "PMMA"}
COLORS = {
    "PE": "#4C78A8",
    "PP": "#72A0C1",
    "PET": "#D97757",
    "PVC": "#B85C72",
    "NYLON": "#65A46E",
    "PMMA": "#9A7BB5",
}
EXPECTED = {"PE": 715_508, "PP": 433_487, "PET": 381_065, "PVC": 208_608, "NYLON": 142_614, "PMMA": 196_071}
EXPECTED_TOTAL = 2_077_353
EXPECTED_UNIQUE = 2_077_284
DISPLAY_SCORE_MAX = 50.0
ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWY")
FINAL = ROOT / "sequence_surface_dataset_real5d_6surface.csv"
BUILDER = ROOT / "build_sequence_surface_dataset_real5d_6surface.py"
RAW = {
    "PE": ROOT / "data2" / "PE.csv",
    "PP": ROOT / "data2" / "PP.csv",
    "PET": ROOT / "data2" / "PET.csv",
    "PVC": ROOT / "data2" / "PVC.csv",
    "NYLON": ROOT / "data2" / "Nylon.csv",
    "PMMA": ROOT / "data2" / "PMMA.csv",
}

SCORE_SUMMARY = OUT / "source_data_suppfig2_score_summary.csv"
HISTOGRAMS = OUT / "source_data_suppfig2_histograms.csv"
ECDF = OUT / "source_data_suppfig2_ecdf.csv"
SEQUENCE_COUNTS = OUT / "source_data_suppfig2_sequence_counts.csv"
MULTIPLICITY = OUT / "source_data_suppfig2_multiplicity.csv"
DUP_GROUPS = OUT / "source_data_suppfig2_duplicate_groups.csv.gz"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 8.4,
        "axes.labelsize": 9.0,
        "axes.titlesize": 8.6,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "axes.linewidth": 0.7,
        "lines.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "svg.hashsalt": "suppfig2-v1",
    }
)


def sha256(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            h.update(block)
    return h.hexdigest()


def configure_log() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(OUT / "Supplementary_Fig2_run.log", mode="a", encoding="utf-8")],
        force=True,
    )


def normalize_raw(path: Path) -> tuple[pd.DataFrame, dict]:
    frame = pd.read_csv(path, usecols=["Sequence", "Score"])
    raw_n = len(frame)
    seq_missing = frame["Sequence"].isna()
    score_numeric = pd.to_numeric(frame["Score"], errors="coerce")
    score_missing = score_numeric.isna() & frame["Score"].isna()
    score_nonfinite = ~np.isfinite(score_numeric.fillna(np.nan).to_numpy(float)) & ~score_numeric.isna()
    seq = frame["Sequence"].astype("string").str.strip().str.upper()
    nonmissing = (~seq_missing) & seq.notna() & seq.ne("")
    finite = score_numeric.notna() & np.isfinite(score_numeric.to_numpy(float))
    length_valid = seq.str.len().eq(12).fillna(False)
    alphabet_valid = seq.map(lambda x: bool(x) and set(str(x)).issubset(ALPHABET) if pd.notna(x) else False)
    valid = nonmissing & finite & length_valid & alphabet_valid
    out = pd.DataFrame({"Sequence": seq[valid].astype(str), "Score": score_numeric[valid].astype(float)})
    stats = {
        "raw_records": int(raw_n),
        "valid_records": int(len(out)),
        "missing_sequence": int(seq_missing.sum()),
        "missing_score": int(score_missing.sum()),
        "nonfinite_score": int(score_nonfinite.sum()),
        "invalid_length": int((nonmissing & ~length_valid).sum()),
        "unsupported_symbols": int((nonmissing & length_valid & ~alphabet_valid).sum()),
    }
    return out, stats


def inventory_entry(path: Path, classification: str, basis: str, surface_hint: str | None = None) -> dict:
    stat = path.stat()
    row_count = None
    columns = []
    seq_col = surface_col = score_col = None
    counts = {}
    minimum = maximum = None
    missing = nonfinite = None
    if path.suffix.lower() == ".csv":
        header = pd.read_csv(path, nrows=0)
        columns = header.columns.tolist()
        seq_col = next((c for c in ["Sequence", "sequence", "seq"] if c in columns), None)
        surface_col = next((c for c in ["surface", "Surface"] if c in columns), None)
        score_col = next((c for c in ["Score", "score", "NET_E"] if c in columns), None)
        if path in RAW.values():
            data = pd.read_csv(path, usecols=[seq_col, score_col])
        elif path == FINAL:
            data = pd.read_csv(path, usecols=[seq_col, surface_col, score_col])
        elif path.name.endswith("7surface.csv"):
            data = pd.read_csv(path, usecols=[seq_col, surface_col, score_col])
        else:
            data = pd.read_csv(path)
        row_count = len(data)
        if surface_col and surface_col in data:
            counts = data[surface_col].astype(str).value_counts().to_dict()
        elif surface_hint:
            counts = {surface_hint: row_count}
        if score_col and score_col in data:
            score = pd.to_numeric(data[score_col], errors="coerce")
            finite = np.isfinite(score.to_numpy(float))
            missing = int(score.isna().sum())
            nonfinite = int((~finite & score.notna().to_numpy()).sum())
            if finite.any():
                minimum, maximum = float(score[finite].min()), float(score[finite].max())
    return {
        "classification": classification,
        "absolute_path": str(path),
        "type": path.suffix.lower() or "file",
        "bytes": int(stat.st_size),
        "rows": row_count,
        "columns": columns,
        "sequence_column": seq_col,
        "surface_column": surface_col,
        "score_column": score_col,
        "surface_counts": counts,
        "score_minimum": minimum,
        "score_maximum": maximum,
        "missing_scores": missing,
        "nonfinite_scores": nonfinite,
        "modified_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
        "sha256": sha256(path),
        "basis": basis,
    }


def build_inventory() -> list[dict]:
    entries = []
    for surface, path in RAW.items():
        entries.append(
            inventory_entry(
                path,
                "valid pre-dedup source after verified QC",
                "Selected by the frozen six-surface builder; Supplementary Fig. 1 independently found no pre-dedup QC exclusions.",
                DISPLAY[surface],
            )
        )
    entries.append(inventory_entry(FINAL, "formal final deduplicated atlas", "Exact frozen counts and direct input to the current Figure 1."))
    seven = ROOT / "sequence_surface_dataset_real5d_7surface.csv"
    if seven.exists():
        entries.append(inventory_entry(seven, "unrelated historical atlas", "Includes PS and is outside the six-surface manuscript scope."))
    for path, classification, basis in [
        (BUILDER, "cleaning code", "Defines source mapping, Score column, normalization and minimum-score retention."),
        (SUPP1 / "Supplementary_Fig1_input_manifest.json", "verified provenance", "Previously audited formal input manifest."),
        (SUPP1 / "source_data_suppfig1_final_audit.csv", "verified provenance", "Previously audited final surface counts and integrity."),
        (ROOT / "figure1_cde_final_20260723" / "source_data" / "fig1c_surface_counts.csv", "current-paper source data", "Independent current Figure 1 count reconciliation."),
    ]:
        if path.exists():
            if path.suffix.lower() == ".csv":
                entries.append(inventory_entry(path, classification, basis))
            else:
                stat = path.stat()
                entries.append(
                    {
                        "classification": classification,
                        "absolute_path": str(path),
                        "type": path.suffix.lower() or "file",
                        "bytes": int(stat.st_size),
                        "rows": None,
                        "columns": [],
                        "sequence_column": None,
                        "surface_column": None,
                        "score_column": None,
                        "surface_counts": {},
                        "score_minimum": None,
                        "score_maximum": None,
                        "missing_scores": None,
                        "nonfinite_scores": None,
                        "modified_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                        "sha256": sha256(path),
                        "basis": basis,
                    }
                )
    lines = [
        "# Supplementary Fig. 2 data inventory",
        "",
        "The formal inputs were selected by concordance among the frozen builder, the audited Supplementary Fig. 1 manifest, exact six-surface counts, current Figure 1 source data and direct column/content checks. Predicted scores, generated candidates and counterfactual outputs were excluded.",
        "",
        "| Classification | Absolute path | Type | Bytes | Rows | Columns | Surface counts | Score range | Missing/non-finite | Modified (UTC) | SHA256 | Basis |",
        "|---|---|---:|---:|---:|---|---|---|---|---|---|---|",
    ]
    for e in entries:
        counts = ", ".join(f"{DISPLAY.get(str(k), str(k))}={int(v):,}" for k, v in e["surface_counts"].items()) or "n/a"
        score_range = "n/a" if e["score_minimum"] is None else f"{e['score_minimum']:.8g} to {e['score_maximum']:.8g}"
        miss = "n/a" if e["missing_scores"] is None else f"{e['missing_scores']}/{e['nonfinite_scores']}"
        rows_display = "n/a" if e["rows"] is None else f"{e['rows']:,}"
        lines.append(
            f"| {e['classification']} | `{e['absolute_path']}` | {e['type']} | {e['bytes']:,} | "
            f"{rows_display} | {', '.join(e['columns']) or 'n/a'} | {counts} | "
            f"{score_range} | {miss} | {e['modified_utc']} | `{e['sha256']}` | {e['basis']} |"
        )
    (OUT / "Supplementary_Fig2_data_inventory.md").write_text("\n".join(lines), encoding="utf-8")
    return entries


def analyze() -> dict:
    logging.info("Reading formal final atlas")
    final = pd.read_csv(FINAL, usecols=["Sequence", "surface", "Score"])
    final["surface"] = final["surface"].astype(str).str.upper()
    final["Sequence"] = final["Sequence"].astype(str).str.strip().str.upper()
    final["Score"] = pd.to_numeric(final["Score"], errors="raise").astype(float)
    final_counts = final["surface"].value_counts().to_dict()
    final_duplicates = int(final.duplicated(["Sequence", "surface"]).sum())

    summary_rows = []
    quantiles = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    for surface in SURFACES:
        score = final.loc[final["surface"] == surface, "Score"]
        q = score.quantile(quantiles)
        summary_rows.append(
            {
                "surface": DISPLAY[surface],
                "n": len(score),
                "minimum": score.min(),
                "q01": q.loc[0.01],
                "q05": q.loc[0.05],
                "q10": q.loc[0.10],
                "q25": q.loc[0.25],
                "median": q.loc[0.50],
                "q75": q.loc[0.75],
                "q90": q.loc[0.90],
                "q95": q.loc[0.95],
                "q99": q.loc[0.99],
                "maximum": score.max(),
                "mean": score.mean(),
                "standard_deviation": score.std(ddof=1),
                "iqr": q.loc[0.75] - q.loc[0.25],
                "unique_score_values": score.nunique(),
            }
        )
    score_summary = pd.DataFrame(summary_rows)
    score_summary.to_csv(SCORE_SUMMARY, index=False, float_format="%.12g")

    pooled = final["Score"].to_numpy(float)
    pooled_q25, pooled_q75 = np.quantile(pooled, [0.25, 0.75])
    fd_width = 2 * (pooled_q75 - pooled_q25) / np.cbrt(len(pooled))
    fd_bins = int(math.ceil((pooled.max() - pooled.min()) / fd_width))
    n_bins = int(min(180, max(60, fd_bins)))
    edges = np.linspace(pooled.min(), pooled.max(), n_bins + 1)
    hist_rows, ecdf_parts = [], []
    for surface in SURFACES:
        score = final.loc[final["surface"] == surface, "Score"].to_numpy(float)
        count, _ = np.histogram(score, bins=edges)
        cumulative = np.cumsum(count)
        width = np.diff(edges)
        for i in range(n_bins):
            hist_rows.append(
                {
                    "surface": DISPLAY[surface],
                    "bin_index": i,
                    "bin_left": edges[i],
                    "bin_right": edges[i + 1],
                    "count": int(count[i]),
                    "density": count[i] / (len(score) * width[i]),
                    "cumulative_count": int(cumulative[i]),
                }
            )
        vc = pd.Series(score).value_counts(sort=False).sort_index()
        cumulative_score = vc.cumsum()
        ecdf_parts.append(
            pd.DataFrame(
                {
                    "surface": DISPLAY[surface],
                    "score": vc.index.to_numpy(float),
                    "count_at_score": vc.to_numpy(np.int64),
                    "cumulative_count": cumulative_score.to_numpy(np.int64),
                    "cumulative_fraction": cumulative_score.to_numpy(float) / len(score),
                }
            )
        )
    hist = pd.DataFrame(hist_rows)
    hist.to_csv(HISTOGRAMS, index=False, float_format="%.12g")
    ecdf = pd.concat(ecdf_parts, ignore_index=True)
    ecdf.to_csv(ECDF, index=False, float_format="%.12g")

    raw_stats = {}
    sequence_rows, multiplicity_rows, duplicate_parts = [], [], []
    exact_duplicate_rows = {}
    different_score_groups = {}
    weighted_totals = {}
    multiplicity_group_totals = {}
    for surface in SURFACES:
        logging.info("Analyzing valid pre-dedup records for %s", surface)
        valid, qc = normalize_raw(RAW[surface])
        raw_stats[surface] = qc
        grouped = valid.groupby("Sequence", sort=False)["Score"]
        agg = grouped.agg(multiplicity="size", minimum_score="min", median_score="median", mean_score="mean", maximum_score="max")
        unique_groups = len(agg)
        final_n = EXPECTED[surface]
        sequence_rows.append(
            {
                "surface": DISPLAY[surface],
                "valid_pre_dedup_records": len(valid),
                "unique_valid_sequences": valid["Sequence"].nunique(),
                "unique_sequence_surface_groups": unique_groups,
                "final_retained_pairs": final_n,
                "records_removed_by_deduplication": len(valid) - unique_groups,
                "duplication_rate": 1 - unique_groups / len(valid),
                "retention_fraction": unique_groups / len(valid),
            }
        )
        cats = pd.cut(agg["multiplicity"], bins=[0, 1, 2, 3, np.inf], labels=["1", "2", "3", ">=4"])
        cat_counts = cats.value_counts(sort=False)
        for category in ["1", "2", "3", ">=4"]:
            subset = agg.loc[cats.astype(str) == category, "multiplicity"]
            multiplicity_rows.append(
                {
                    "surface": DISPLAY[surface],
                    "multiplicity_category": category,
                    "group_count": int(cat_counts.get(category, 0)),
                    "group_fraction": float(cat_counts.get(category, 0) / unique_groups),
                    "records_represented": int(subset.sum()),
                }
            )
        duplicated = agg[agg["multiplicity"] >= 2].copy()
        if len(duplicated):
            retained = (
                final.loc[final["surface"] == surface, ["Sequence", "Score"]]
                .drop_duplicates("Sequence")
                .set_index("Sequence")["Score"]
            )
            duplicated["retained_score"] = retained.reindex(duplicated.index)
            duplicated["score_range"] = duplicated["maximum_score"] - duplicated["minimum_score"]
            duplicated["delta_retain"] = duplicated["median_score"] - duplicated["minimum_score"]
            duplicated["delta_mean"] = duplicated["mean_score"] - duplicated["minimum_score"]
            duplicated.insert(0, "surface", DISPLAY[surface])
            duplicated.insert(1, "Sequence", duplicated.index)
            duplicate_parts.append(duplicated.reset_index(drop=True))
        exact_duplicate_rows[surface] = int(valid.duplicated(["Sequence", "Score"]).sum())
        score_nunique = grouped.nunique()
        different_score_groups[surface] = int(((agg["multiplicity"] >= 2) & (score_nunique > 1)).sum())
        weighted_totals[surface] = int(agg["multiplicity"].sum())
        multiplicity_group_totals[surface] = int(unique_groups)
    sequence_counts = pd.DataFrame(sequence_rows)
    sequence_counts.to_csv(SEQUENCE_COUNTS, index=False, float_format="%.12g")
    multiplicity = pd.DataFrame(multiplicity_rows)
    multiplicity.to_csv(MULTIPLICITY, index=False, float_format="%.12g")
    duplicate_groups = pd.concat(duplicate_parts, ignore_index=True) if duplicate_parts else pd.DataFrame(
        columns=["surface", "Sequence", "multiplicity", "minimum_score", "median_score", "mean_score", "maximum_score", "retained_score", "score_range", "delta_retain", "delta_mean"]
    )
    duplicate_groups.to_csv(DUP_GROUPS, index=False, compression={"method": "gzip", "mtime": 0}, float_format="%.12g")

    global_unique = int(final["Sequence"].nunique())
    surface_occurrence = final.groupby("Sequence")["surface"].nunique()
    cross_surface = int((surface_occurrence > 1).sum())
    excess_occurrences = int((surface_occurrence - 1).clip(lower=0).sum())
    duplicate_summary = {}
    for surface in SURFACES:
        d = duplicate_groups[duplicate_groups["surface"] == DISPLAY[surface]]
        raw_mult = pd.read_csv(RAW[surface], usecols=["Sequence"]).assign(Sequence=lambda x: x["Sequence"].astype(str).str.strip().str.upper())["Sequence"].value_counts()
        duplicate_summary[DISPLAY[surface]] = {
            "duplicated_group_count": int(len(d)),
            "maximum_multiplicity": int(raw_mult.max()),
            "median_multiplicity_among_duplicated_groups": None if not (raw_mult >= 2).any() else float(raw_mult[raw_mult >= 2].median()),
            "median_delta_retain": None if d.empty else float(d["delta_retain"].median()),
            "mean_delta_retain": None if d.empty else float(d["delta_retain"].mean()),
            "q95_delta_retain": None if d.empty else float(d["delta_retain"].quantile(0.95)),
            "median_score_range": None if d.empty else float(d["score_range"].median()),
            "fraction_delta_retain_positive": None if d.empty else float((d["delta_retain"] > 0).mean()),
            "exact_duplicate_rows_beyond_first": exact_duplicate_rows[surface],
            "repeated_groups_with_different_scores": different_score_groups[surface],
        }

    context = {
        "final_counts": final_counts,
        "final_duplicates": final_duplicates,
        "raw_stats": raw_stats,
        "weighted_totals": weighted_totals,
        "multiplicity_group_totals": multiplicity_group_totals,
        "global_unique": global_unique,
        "cross_surface_sequences": cross_surface,
        "excess_surface_occurrences": excess_occurrences,
        "duplicate_summary": duplicate_summary,
        "histogram_rule": {
            "rule": "pooled Freedman-Diaconis width with a minimum of 60 and maximum of 180 equal-width full-range bins",
            "pooled_iqr": float(pooled_q75 - pooled_q25),
            "freedman_diaconis_width": float(fd_width),
            "uncapped_bin_number": fd_bins,
            "final_bin_number": n_bins,
            "pooled_minimum": float(pooled.min()),
            "pooled_maximum": float(pooled.max()),
        },
    }
    return context


def run_assertions(context: dict) -> list[dict]:
    score_summary = pd.read_csv(SCORE_SUMMARY)
    hist = pd.read_csv(HISTOGRAMS)
    ecdf = pd.read_csv(ECDF)
    seq = pd.read_csv(SEQUENCE_COUNTS)
    mult = pd.read_csv(MULTIPLICITY)
    dup = pd.read_csv(DUP_GROUPS)
    checks = []

    def add(name: str, ok: bool, observed, expected) -> None:
        checks.append({"assertion": name, "passed": bool(ok), "observed": observed, "expected": expected})

    for surface in SURFACES:
        display = DISPLAY[surface]
        observed = int(score_summary.loc[score_summary["surface"] == display, "n"].iloc[0])
        add(f"final {display} count", observed == EXPECTED[surface], observed, EXPECTED[surface])
    add("total final count", int(score_summary["n"].sum()) == EXPECTED_TOTAL, int(score_summary["n"].sum()), EXPECTED_TOTAL)
    hist_sums = hist.groupby("surface")["count"].sum().astype(int).to_dict()
    add("histogram counts reconcile", all(hist_sums[DISPLAY[s]] == EXPECTED[s] for s in SURFACES), hist_sums, EXPECTED)
    ecdf_first = ecdf.groupby("surface")["cumulative_fraction"].first()
    ecdf_last = ecdf.groupby("surface")["cumulative_fraction"].last()
    add("ECDF begins at or above zero and ends exactly at one", bool((ecdf_first >= 0).all() and np.allclose(ecdf_last, 1.0, atol=1e-12)), {"first": ecdf_first.to_dict(), "last": ecdf_last.to_dict()}, "all first values >= 0; all last values = 1")
    ecdf_counts = ecdf.groupby("surface")["cumulative_count"].last().astype(int).to_dict()
    add("ECDF counts reconcile", all(ecdf_counts[DISPLAY[s]] == EXPECTED[s] for s in SURFACES), ecdf_counts, EXPECTED)
    add("no final duplicate pair", context["final_duplicates"] == 0, context["final_duplicates"], 0)
    valid_totals = seq.set_index("surface")["valid_pre_dedup_records"].astype(int).to_dict()
    add("multiplicity-weighted records reconcile", all(context["weighted_totals"][s] == valid_totals[DISPLAY[s]] for s in SURFACES), context["weighted_totals"], valid_totals)
    group_totals = mult.groupby("surface")["group_count"].sum().astype(int).to_dict()
    unique_groups = seq.set_index("surface")["unique_sequence_surface_groups"].astype(int).to_dict()
    add("multiplicity groups reconcile", group_totals == unique_groups, group_totals, unique_groups)
    add("retained duplicate score equals group minimum", bool(dup.empty or np.allclose(dup["retained_score"], dup["minimum_score"], atol=1e-12)), float((dup["retained_score"] - dup["minimum_score"]).abs().max()) if len(dup) else 0, "<=1e-12")
    add("delta_retain non-negative", bool(dup.empty or dup["delta_retain"].min() >= -1e-12), float(dup["delta_retain"].min()) if len(dup) else None, ">=-1e-12")
    plotted_c = seq[["surface", "valid_pre_dedup_records", "unique_valid_sequences", "final_retained_pairs"]]
    add("Panel c source values complete", len(plotted_c) == 6 and plotted_c.notna().all().all(), plotted_c.to_dict("records"), "six complete surface rows")
    reconstructed_d = dup.groupby("surface")["delta_retain"].agg(["count", "median"]).to_dict("index")
    expected_d = {k: {"count": v["duplicated_group_count"], "median": v["median_delta_retain"]} for k, v in context["duplicate_summary"].items() if v["duplicated_group_count"]}
    add("Panel d reconstructable", all(int(reconstructed_d[k]["count"]) == int(v["count"]) and np.isclose(reconstructed_d[k]["median"], v["median"]) for k, v in expected_d.items()), reconstructed_d, expected_d)
    return checks


def panel_label(ax: plt.Axes, letter: str) -> None:
    ax.text(-0.10, 1.06, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")


def decimate_ecdf(frame: pd.DataFrame, maximum: int = 4000) -> pd.DataFrame:
    if len(frame) <= maximum:
        return frame
    idx = np.unique(np.linspace(0, len(frame) - 1, maximum).astype(int))
    return frame.iloc[idx]


def draw_figure(context: dict) -> None:
    summary = pd.read_csv(SCORE_SUMMARY).set_index("surface")
    hist = pd.read_csv(HISTOGRAMS)
    ecdf = pd.read_csv(ECDF)
    seq = pd.read_csv(SEQUENCE_COUNTS).set_index("surface")
    mult = pd.read_csv(MULTIPLICITY)
    dup = pd.read_csv(DUP_GROUPS)
    mm = 1 / 25.4
    fig = plt.figure(figsize=(180 * mm, 185 * mm))
    grid = fig.add_gridspec(2, 2, left=0.085, right=0.985, bottom=0.085, top=0.965, wspace=0.32, hspace=0.36)

    # a: vertically stacked full-range histograms
    container = fig.add_subplot(grid[0, 0])
    panel_label(container, "a")
    container.axis("off")
    x_min, x_max = context["histogram_rule"]["pooled_minimum"], context["histogram_rule"]["pooled_maximum"]
    for i, surface in enumerate(SURFACES):
        display = DISPLAY[surface]
        ax = container.inset_axes([0.10, 0.82 - i * 0.164, 0.88, 0.135])
        d = hist[hist["surface"] == display]
        x = d["bin_left"].to_numpy()
        width = (d["bin_right"] - d["bin_left"]).to_numpy()
        density = d["density"].to_numpy()
        ax.bar(x, density, width=width, align="edge", color=COLORS[surface], alpha=0.78, linewidth=0)
        med = summary.loc[display, "median"]
        ax.axvline(med, color="#222222", lw=0.65, ls="--")
        q01, q99 = summary.loc[display, ["q01", "q99"]]
        ymax = max(density.max(), 1e-12)
        ax.plot([q01, q99], [ymax * 0.92, ymax * 0.92], color="#333333", lw=0.8)
        ax.text(-0.02, 0.50, display, transform=ax.transAxes, ha="right", va="center", color=COLORS[surface], fontsize=8.0, fontweight="bold")
        ax.set_xlim(x_min, DISPLAY_SCORE_MAX)
        ax.set_ylim(0, ymax * 1.12)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(i == 5)
        ax.tick_params(axis="x", bottom=i == 5, labelbottom=i == 5, length=2)
        if i == 5:
            ax.set_xlabel("Computational interaction score")


    # b: complete ECDFs with lower-tail inset
    axb = fig.add_subplot(grid[0, 1])
    panel_label(axb, "b")
    for surface in SURFACES:
        display = DISPLAY[surface]
        d = decimate_ecdf(ecdf[ecdf["surface"] == display])
        axb.plot(d["score"], d["cumulative_fraction"], color=COLORS[surface], label=display, lw=1.05)
    axb.set_xlim(x_min, DISPLAY_SCORE_MAX)
    axb.set_ylim(0, 1.01)
    axb.set_xlabel("Computational interaction score")
    axb.set_ylabel("Cumulative fraction")
    axb.grid(color="#E6E6E6", lw=0.45)
    axb.legend(ncol=3, loc="lower right", handlelength=1.5, columnspacing=0.8)
    inset = axb.inset_axes([0.20, 0.58, 0.43, 0.33])
    tail_right = float(summary["q10"].max())
    for surface in SURFACES:
        display = DISPLAY[surface]
        source = ecdf[ecdf["surface"] == display]
        d = decimate_ecdf(source[source["score"] <= tail_right], 1500)
        inset.plot(d["score"], d["cumulative_fraction"], color=COLORS[surface], lw=0.8)
    inset.set_xlim(x_min, tail_right)
    inset.set_ylim(0, 0.22)

    inset.tick_params(labelsize=7.0)
    inset.grid(color="#ECECEC", lw=0.35)

    # c: valid records, unique sequences and retained pairs
    axc = fig.add_subplot(grid[1, 0])
    panel_label(axc, "c")
    y = np.arange(len(SURFACES))[::-1]
    record_styles = [
        ("valid_pre_dedup_records", "Valid pre-dedup records", "o", "#4A4A4A", 0.14),
        ("unique_valid_sequences", "Unique valid sequences", "D", "#8A8A8A", 0.00),
        ("final_retained_pairs", "Final retained pairs", "x", "#1F1F1F", -0.14),
    ]
    for yi, surface in zip(y, SURFACES):
        display = DISPLAY[surface]
        vals = [seq.loc[display, k] for k, *_ in record_styles]
        axc.plot([min(vals), max(vals)], [yi, yi], color="#C8C8C8", lw=1)
        for key, _, marker, color, offset in record_styles:
            axc.scatter(seq.loc[display, key], yi + offset, marker=marker, color=color, s=24, linewidth=0.8, zorder=3)


    axc.set_yticks(y, [DISPLAY[s] for s in SURFACES])
    for lab, surface in zip(axc.get_yticklabels(), SURFACES):
        lab.set_color(COLORS[surface])
        lab.set_fontweight("bold")
    axc.set_xlim(0, 800_000)
    axc.set_xticks([0, 200_000, 400_000, 600_000, 800_000])
    axc.set_xlabel("Record or sequence count")
    axc.xaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:,.0f}"))
    axc.grid(axis="x", color="#E6E6E6", lw=0.45)
    handles = [Line2D([0], [0], marker=m, color="none", markeredgecolor=c, markerfacecolor=c if m != "x" else "none", label=label, markersize=4.5) for _, label, m, c, _ in record_styles]
    axc.legend(handles=handles, loc="lower right", ncol=1, columnspacing=0.8, handletextpad=0.4)


    # d: multiplicity composition and minimum-retention shift
    host = fig.add_subplot(grid[1, 1])
    panel_label(host, "d")
    host.axis("off")
    left = host.inset_axes([0.00, 0.00, 0.48, 0.82])
    right = host.inset_axes([0.65, 0.00, 0.35, 0.82])
    cat_colors = {"1": "#D9D9D9", "2": "#A6A6A6", "3": "#737373", ">=4": "#3F3F3F"}
    for yi, surface in zip(y, SURFACES):
        display = DISPLAY[surface]
        start = 0
        for category in ["1", "2", "3", ">=4"]:
            frac = float(mult[(mult["surface"] == display) & (mult["multiplicity_category"] == category)]["group_fraction"].iloc[0])
            left.barh(yi, frac, left=start, height=0.58, color=cat_colors[category], edgecolor="white", lw=0.25)
            start += frac
        ndup = context["duplicate_summary"][display]["duplicated_group_count"]

    left.set_yticks(y, [DISPLAY[s] for s in SURFACES])
    left.set_xlim(0, 1.0)
    left.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
    left.spines["left"].set_visible(False)
    left.tick_params(axis="y", length=0)
    left.grid(axis="x", color="#ECECEC", lw=0.4)
    category_handles = [mpl.patches.Patch(color=cat_colors[c]) for c in ["1", "2", "3", ">=4"]]
    host.legend(category_handles, ["1", "2", "3", "≥4"], title="Multiplicity: records per group", ncol=4, loc="upper left", bbox_to_anchor=(0.00, 0.98), fontsize=6.2, title_fontsize=6.7, columnspacing=0.7, handletextpad=0.35)

    box_data, positions, box_colors = [], [], []
    for yi, surface in zip(y, SURFACES):
        display = DISPLAY[surface]
        d = dup.loc[dup["surface"] == display, "delta_retain"].to_numpy(float)
        if len(d):
            box_data.append(d)
            positions.append(yi)
            box_colors.append(COLORS[surface])
        else:
            pass
    if box_data:
        boxes = right.boxplot(box_data, positions=positions, orientation="horizontal", widths=0.50, whis=(5, 95), showfliers=False, patch_artist=True, medianprops={"color": "white", "lw": 1.0}, boxprops={"lw": 0.6}, whiskerprops={"lw": 0.6}, capprops={"lw": 0.6})
        for patch, color in zip(boxes["boxes"], box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.85)
    right.axvline(0, color="#777777", lw=0.7, ls="--")
    right.set_yticks(y, [DISPLAY[s] for s in SURFACES])
    right.set_ylim(-0.65, 5.65)
    right.set_xlabel("Median - minimum score")


    right.grid(axis="x", color="#ECECEC", lw=0.4)
    for yi, surface in zip(y, SURFACES):
        display = DISPLAY[surface]
        ndup = context["duplicate_summary"][display]["duplicated_group_count"]
        if ndup:
            pass

    for ext in ["svg", "pdf", "png"]:
        metadata = {"Date": None, "Creator": "matplotlib"} if ext in {"svg", "pdf"} else {"Software": "matplotlib"}
        fig.savefig(OUT / f"Supplementary_Fig2.{ext}", dpi=600 if ext == "png" else None, metadata=metadata)
    plt.close(fig)


def write_manifest(context: dict, inventory: list[dict]) -> None:
    manifest = {
        "script_version": VERSION,
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "formal_final_atlas": {"path": str(FINAL), "sha256": sha256(FINAL)},
        "valid_pre_dedup_inputs": [{"surface": DISPLAY[s], "path": str(RAW[s]), "sha256": sha256(RAW[s])} for s in SURFACES],
        "column_mapping": {"sequence": "Sequence", "surface": "surface in final atlas; verified source-file assignment before deduplication", "score": "Score"},
        "surface_aliases": {"NYLON": "nylon"},
        "surface_order": [DISPLAY[s] for s in SURFACES],
        "score_direction": "lower computational interaction score indicates more favourable predicted adsorption",
        "duplicate_grouping_keys": ["normalized Sequence", "surface"],
        "retention_rule": "sort valid records by Score ascending and retain the first record per normalized Sequence within surface",
        "histogram_bin_rule": context["histogram_rule"],
        "display_score_range": [context["histogram_rule"]["pooled_minimum"], DISPLAY_SCORE_MAX],
        "ecdf_rendering": "Exact ECDF source data uses all unique observed scores; plotted paths are deterministically decimated to at most 4,000 vertices per surface for vector-file tractability.",
        "input_inventory_sha256": {e["absolute_path"]: e["sha256"] for e in inventory},
    }
    (OUT / "Supplementary_Fig2_input_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def write_caption(context: dict) -> None:
    text = (
        "Supplementary Fig. 2 | Interaction-score landscapes, sequence diversity and within-surface redundancy. "
        "a, Distributions of the raw computational interaction scores in the final deduplicated six-surface atlas, shown on a common score window ending at 50. "
        "Densities are normalized independently within each surface; dashed lines mark medians and horizontal segments span the "
        "1st–99th percentiles. Lower scores indicate more favourable predicted adsorption. b, Empirical cumulative distributions "
        "computed from all final observations, with an inset enlarging the strongest-binding tail. Scores are computational "
        "interaction scores rather than experimental affinities and were not standardized, calibrated, winsorized or truncated. "
        "c, Valid records before deduplication, unique valid peptide sequences and final retained peptide-surface pairs. Unique valid "
        "sequences and retained pairs overlap because one score is retained per normalized sequence within each surface. The final "
        f"atlas contains {EXPECTED_TOTAL:,} peptide-surface pairs and {context['global_unique']:,} globally unique peptide sequences. "
        "d, Multiplicity of valid pre-dedup peptide-surface groups (left) and the distribution of the data-processing shift "
        r"$\Delta_{\mathrm{retain}}$ = median score - minimum score among groups with multiplicity at least two (right). "
        "Repeated peptide-surface records were consolidated by retaining the minimum valid score. Panels c and d use valid pre-dedup "
        "records where explicitly stated. Positive delta-retain values indicate that minimum-score retention assigns a lower retained "
        "value than the within-group median; this is a data-processing diagnostic rather than an adsorption-effect or experimental-affinity estimate."
    )
    (OUT / "Supplementary_Fig2_caption.txt").write_text(text, encoding="utf-8")


def validate_outputs(checks: list[dict]) -> dict:
    score = pd.read_csv(SCORE_SUMMARY)
    hist = pd.read_csv(HISTOGRAMS)
    ecdf = pd.read_csv(ECDF)
    seq = pd.read_csv(SEQUENCE_COUNTS)
    mult = pd.read_csv(MULTIPLICITY)
    dup = pd.read_csv(DUP_GROUPS)
    png = Image.open(OUT / "Supplementary_Fig2.png")
    svg_text = (OUT / "Supplementary_Fig2.svg").read_text(encoding="utf-8")
    pdf = PdfReader(OUT / "Supplementary_Fig2.pdf")
    resources = pdf.pages[0]["/Resources"].get_object()
    xobjects = resources.get("/XObject", {})
    xobjects = xobjects.get_object() if hasattr(xobjects, "get_object") else xobjects
    image_xobjects = [str(k) for k, v in xobjects.items() if v.get_object().get("/Subtype") == "/Image"]
    validation = {
        "all_17_assertions_passed": len(checks) == 17 and all(x["passed"] for x in checks),
        "all_source_data_reloaded": all(len(x) > 0 for x in [score, hist, ecdf, seq, mult]) and dup is not None,
        "figure_source_surface_order": score["surface"].tolist() == [DISPLAY[s] for s in SURFACES],
        "svg_has_editable_text": "<text" in svg_text,
        "pdf_single_page": len(pdf.pages) == 1,
        "pdf_image_xobjects": image_xobjects,
        "pdf_is_vector_only": len(image_xobjects) == 0,
        "png_pixels": list(png.size),
        "png_dpi": list(png.info.get("dpi", ())),
        "png_is_600dpi": bool(png.info.get("dpi") and all(abs(v - 600) < 1 for v in png.info["dpi"])),
    }
    validation["all_passed"] = all(v for k, v in validation.items() if k not in {"pdf_image_xobjects", "png_pixels", "png_dpi"})
    return validation


def write_report(context: dict, checks: list[dict], validation: dict) -> None:
    summary = pd.read_csv(SCORE_SUMMARY)
    seq = pd.read_csv(SEQUENCE_COUNTS)
    lines = [
        "# Supplementary Fig. 2 audit report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Figure contract",
        "",
        "- Core conclusion: the six raw training-label landscapes differ, while within-surface redundancy and minimum-score retention are independently auditable from valid pre-dedup records.",
        "- Evidence chain: full distributions (a), complete ECDFs (b), record/sequence counts (c), and multiplicity plus retention shift (d).",
        "- Archetype: quantitative grid.",
        "",
        "## Formal inputs and score definition",
        "",
        f"- Final atlas: `{FINAL}`.",
        f"- Pre-dedup sources: `{ROOT / 'data2'}` (six verified surface-specific files).",
        f"- Builder: `{BUILDER}`.",
        "- `Score` is selected from the verified builder and final-atlas schema; it is a computational interaction score, not a prediction file or experimental affinity.",
        "- Lower scores indicate more favourable predicted adsorption.",
        "",
        "## Score summary",
        "",
        "```csv\n" + summary.to_csv(index=False) + "```",
        "",
        "## Sequence and duplicate counts",
        "",
        "```csv\n" + seq.to_csv(index=False) + "```",
        "",
        f"- Global final peptide-surface pairs: {EXPECTED_TOTAL:,}.",
        f"- Global unique peptide sequences: {context['global_unique']:,}.",
        f"- Sequences present on more than one surface: {context['cross_surface_sequences']:,}.",
        f"- Excess surface occurrences beyond one per global sequence: {context['excess_surface_occurrences']:,}.",
        f"- Historical 2,077,284 interpretation: {'verified' if context['global_unique'] == EXPECTED_UNIQUE else 'not verified'}.",
        "",
        "## Duplicate diagnostics",
        "",
    ]
    for surface in [DISPLAY[s] for s in SURFACES]:
        d = context["duplicate_summary"][surface]
        lines.append(
            f"- {surface}: duplicated groups={d['duplicated_group_count']:,}; maximum multiplicity={d['maximum_multiplicity']}; "
            f"median duplicated-group multiplicity={d['median_multiplicity_among_duplicated_groups']}; "
            f"median delta-retain={d['median_delta_retain']}; q95 delta-retain={d['q95_delta_retain']}; "
            f"groups with different scores={d['repeated_groups_with_different_scores']:,}; "
            f"exact repeated rows beyond first={d['exact_duplicate_rows_beyond_first']:,}."
        )
    lines.extend(["", "## Mandatory assertions", "", "| Assertion | Result | Observed | Expected |", "|---|---|---|---|"])
    for item in checks:
        lines.append(f"| {item['assertion']} | {'PASS' if item['passed'] else 'FAIL'} | `{item['observed']}` | `{item['expected']}` |")
    lines.extend(["", "## Export and reproducibility validation", "", "```json", json.dumps(validation, indent=2), "```", "", "## Provenance boundary", "", "- No predicted-score, test-prediction, generated-candidate or counterfactual file was used.", "- PS is excluded.", "- No project input was modified."])
    (OUT / "Supplementary_Fig2_audit_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-inventory", action="store_true", help="Reuse the existing inventory markdown while independently rerunning all numerical analyses.")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    configure_log()
    logging.info("Build start; script version %s", VERSION)
    inventory_path = OUT / "Supplementary_Fig2_data_inventory.md"
    inventory = build_inventory() if not args.skip_inventory or not inventory_path.exists() else [
        {"absolute_path": str(FINAL), "sha256": sha256(FINAL)}
    ] + [{"absolute_path": str(RAW[s]), "sha256": sha256(RAW[s])} for s in SURFACES]
    context = analyze()
    checks = run_assertions(context)
    if not all(x["passed"] for x in checks):
        blocker = ["# Supplementary Fig. 2 blocker report", "", "Formal figure export was stopped because mandatory assertions failed.", ""]
        blocker.extend(f"- {x['assertion']}: observed `{x['observed']}`, expected `{x['expected']}`." for x in checks if not x["passed"])
        (OUT / "Supplementary_Fig2_BLOCKER_REPORT.md").write_text("\n".join(blocker), encoding="utf-8")
        write_report(context, checks, {"all_passed": False})
        raise SystemExit("Mandatory assertion failure; see blocker report.")
    blocker = OUT / "Supplementary_Fig2_BLOCKER_REPORT.md"
    if blocker.exists():
        blocker.unlink()
    draw_figure(context)
    write_manifest(context, inventory)
    write_caption(context)
    validation = validate_outputs(checks)
    write_report(context, checks, validation)
    logging.info("Build complete; assertions=%d/%d; validation=%s", sum(x["passed"] for x in checks), len(checks), validation)
    print(
        json.dumps(
            {
                "final_total": EXPECTED_TOTAL,
                "global_unique_sequences": context["global_unique"],
                "cross_surface_sequences": context["cross_surface_sequences"],
                "duplicate_summary": context["duplicate_summary"],
                "assertions_passed": sum(x["passed"] for x in checks),
                "assertions_total": len(checks),
                "validation": validation,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()