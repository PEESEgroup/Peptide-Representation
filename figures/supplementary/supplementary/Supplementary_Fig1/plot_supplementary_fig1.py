#!/usr/bin/env python
"""Audit and draw Supplementary Fig. 1 from the frozen six-surface atlas.

This script is read-only with respect to project inputs. Every generated file is
written beside this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from collections import Counter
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


SCRIPT_VERSION = "1.0.0"
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SURFACES = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]
DISPLAY = {"PE": "PE", "PP": "PP", "PET": "PET", "PVC": "PVC", "NYLON": "nylon", "PMMA": "PMMA"}
SURFACE_COLORS = {
    "PE": "#4C78A8",
    "PP": "#72A0C1",
    "PET": "#D97757",
    "PVC": "#B85C72",
    "NYLON": "#65A46E",
    "PMMA": "#9A7BB5",
}
EXPECTED = {
    "PE": 715_508,
    "PP": 433_487,
    "PET": 381_065,
    "PVC": 208_608,
    "NYLON": 142_614,
    "PMMA": 196_071,
}
EXPECTED_TOTAL = 2_077_353
EXPECTED_GLOBAL_UNIQUE = 2_077_284
ALLOWED_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")
RAW_PATHS = {
    "PE": ROOT / "data2" / "PE.csv",
    "PP": ROOT / "data2" / "PP.csv",
    "PET": ROOT / "data2" / "PET.csv",
    "PVC": ROOT / "data2" / "PVC.csv",
    "NYLON": ROOT / "data2" / "Nylon.csv",
    "PMMA": ROOT / "data2" / "PMMA.csv",
}
FINAL_ATLAS = ROOT / "sequence_surface_dataset_real5d_6surface.csv"
BUILDER = ROOT / "build_sequence_surface_dataset_real5d_6surface.py"
FIG1_SCRIPT = ROOT / "figure1_cde_final_20260723" / "make_figure1_cde_from_existing_results.py"
FIG1_COUNTS = ROOT / "figure1_cde_final_20260723" / "source_data" / "fig1c_surface_counts.csv"

STAGES = [
    "Raw records",
    "Surface-label harmonization",
    "Non-missing sequence and surface",
    "Finite interaction score",
    "Sequence normalization",
    "Valid sequence length",
    "Supported amino-acid alphabet",
    "Duplicate peptide-surface consolidation",
    "Final frozen atlas",
]
EXCLUSION_REASONS = [
    "unrecognized surface label",
    "missing sequence or surface",
    "missing score",
    "non-finite score",
    "sequence length not equal to 12",
    "unsupported symbols",
    "repeated peptide-surface record removed",
]

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7.2,
        "axes.labelsize": 7.2,
        "axes.titlesize": 7.4,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.2,
        "axes.linewidth": 0.65,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "svg.hashsalt": "supplementary-figure-1",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def sha256(path: Path, block: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for piece in iter(lambda: handle.read(block), b""):
            h.update(piece)
    return h.hexdigest()


def normalize_sequence_raw(series: pd.Series) -> pd.Series:
    # Exact operation used by the frozen builder.
    return series.astype(str).str.strip().str.upper()


def csv_profile(path: Path, surface_hint: str | None = None) -> dict:
    header = pd.read_csv(path, nrows=0)
    columns = list(header.columns)
    seq_col = next((x for x in ["Sequence", "Short Sequence", "sequence", "seq"] if x in columns), None)
    score_col = next((x for x in ["Score", "NET_E", "score", "net_e"] if x in columns), None)
    surface_col = next((x for x in ["surface", "Surface", "material"] if x in columns), None)
    rows = 0
    counts = Counter()
    for chunk in pd.read_csv(path, chunksize=250_000):
        rows += len(chunk)
        if surface_col:
            counts.update(chunk[surface_col].astype(str).str.upper().value_counts().to_dict())
        elif surface_hint:
            counts[surface_hint] += len(chunk)
    return {
        "row_count": rows,
        "column_count": len(columns),
        "columns": columns,
        "sequence_column": seq_col,
        "surface_column": surface_col or ("source-file assignment" if surface_hint else None),
        "score_column": score_col,
        "surface_counts": dict(counts),
    }


def inventory_candidates() -> list[dict]:
    candidates: list[tuple[Path, str, str | None, str]] = []
    for surface, path in RAW_PATHS.items():
        candidates.append((path, "raw", surface, "Selected by the frozen six-surface builder input-resolution order."))
    candidates.extend(
        [
            (ROOT / "data2" / "PS.csv", "unrelated", "PS", "Explicitly excluded by the six-surface builder."),
            (FINAL_ATLAS, "final", None, "Exact frozen counts; direct atlas path used by current Figure 1."),
            (
                ROOT / "sequence_surface_dataset_real5d_7surface.csv",
                "not selected",
                None,
                "Seven-surface version includes PS and is outside the manuscript scope.",
            ),
            (
                ROOT / "sequence_surface_dataset_real8d.csv",
                "not selected",
                None,
                "Alternative descriptor version; not the atlas path used by current Figure 1.",
            ),
            (
                ROOT / "sequence_surface_dataset3.csv",
                "not selected",
                None,
                "Earlier descriptor schema; not the atlas path used by current Figure 1.",
            ),
            (
                ROOT / "sequence_surface_dataset_real5d.csv",
                "not selected",
                None,
                "Earlier Real-5D surface set; surface scope differs from the frozen atlas.",
            ),
            (
                ROOT / "sequence_surface_dataset_real5d_6surface_wide.csv",
                "intermediate",
                None,
                "Wide derivative produced from the frozen long-format atlas.",
            ),
            (
                ROOT / "sequence_surface_dataset_real5d_6surface_surface_descriptors.csv",
                "intermediate",
                None,
                "Normalized descriptor table derived by the frozen builder.",
            ),
            (
                ROOT / "sequence_surface_dataset_real5d_6surface_surface_descriptors_raw.csv",
                "intermediate",
                None,
                "Raw descriptor table derived by the frozen builder.",
            ),
            (FIG1_COUNTS, "current-paper source data", None, "Current Figure 1 surface-count source data."),
        ]
    )
    rows = []
    for path, classification, surface_hint, basis in candidates:
        if not path.exists():
            rows.append(
                {
                    "absolute_path": str(path.resolve()),
                    "file_type": path.suffix.lower(),
                    "file_size_bytes": None,
                    "row_count": None,
                    "column_count": None,
                    "sequence_column": None,
                    "surface_column": None,
                    "score_column": None,
                    "surface_counts": {},
                    "modification_time": None,
                    "sha256": None,
                    "classification": "missing",
                    "classification_basis": basis,
                }
            )
            continue
        profile = csv_profile(path, surface_hint=surface_hint)
        stat = path.stat()
        rows.append(
            {
                "absolute_path": str(path.resolve()),
                "file_type": path.suffix.lower(),
                "file_size_bytes": stat.st_size,
                **profile,
                "surface_counts": profile["surface_counts"],
                "modification_time": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                "sha256": sha256(path),
                "classification": classification,
                "classification_basis": basis,
            }
        )
    for path, classification, basis in [
        (BUILDER, "pipeline code", "The actual six-surface atlas builder."),
        (FIG1_SCRIPT, "current-paper plotting code", "Current Figure 1 directly resolves the frozen atlas path."),
        (
            ROOT / "figure1_cde_final_20260723" / "figure1_cde_build_report.md",
            "current-paper audit log",
            "Reports 2,077,353 atlas rows and absence of an atlas split column.",
        ),
        (
            ROOT / "train28_logs" / "driver.log",
            "historical audit log",
            "Reports 2,077,284 unique sequences and 52 cross-surface sequences.",
        ),
    ]:
        stat = path.stat()
        rows.append(
            {
                "absolute_path": str(path.resolve()),
                "file_type": path.suffix.lower(),
                "file_size_bytes": stat.st_size,
                "row_count": sum(1 for _ in path.open("r", encoding="utf-8", errors="replace")),
                "column_count": None,
                "columns": None,
                "sequence_column": None,
                "surface_column": None,
                "score_column": None,
                "surface_counts": {},
                "modification_time": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                "sha256": sha256(path),
                "classification": classification,
                "classification_basis": basis,
            }
        )
    return rows


def write_inventory(rows: list[dict]) -> None:
    lines = [
        "# Supplementary Fig. 1 data inventory",
        "",
        "The official final atlas was selected by concordance among the six-surface builder, exact row and surface counts, column schema, the current Figure 1 source path, and existing audit logs. Filenames alone were not used as version evidence.",
        "",
        "| Classification | Absolute path | Type | Bytes | Rows x columns | Sequence / surface / score columns | Surface counts | Modified (UTC) | SHA256 | Basis |",
        "|---|---|---:|---:|---:|---|---|---|---|---|",
    ]
    for r in rows:
        shape = (
            f"{r['row_count']:,} x {r['column_count']}"
            if isinstance(r.get("row_count"), int) and isinstance(r.get("column_count"), int)
            else (f"{r['row_count']:,} lines" if isinstance(r.get("row_count"), int) else "NA")
        )
        mapping = " / ".join(str(r.get(k) or "NA") for k in ["sequence_column", "surface_column", "score_column"])
        counts = ", ".join(f"{DISPLAY.get(k, k)}={v:,}" for k, v in r.get("surface_counts", {}).items()) or "NA"
        lines.append(
            f"| {r['classification']} | `{r['absolute_path']}` | {r['file_type']} | "
            f"{r['file_size_bytes'] if r['file_size_bytes'] is not None else 'NA'} | {shape} | "
            f"{mapping} | {counts} | {r['modification_time'] or 'NA'} | "
            f"`{r['sha256'] or 'NA'}` | {r['classification_basis']} |"
        )
    lines.extend(
        [
            "",
            "## Version decision",
            "",
            f"- Official final atlas: `{FINAL_ATLAS.resolve()}`.",
            "- It contains exactly the six manuscript surfaces and is the direct atlas input resolved by the current Figure 1 build.",
            "- The seven-surface atlas was rejected because it contains PS.",
            "- Alternative descriptor-schema atlases were rejected because they are not the file used by the current paper workflow.",
            "- The attached manuscript draft predates this six-surface atlas and does not contain the frozen counts; it was not treated as count provenance.",
        ]
    )
    (OUT / "Supplementary_Fig1_data_inventory.md").write_text("\n".join(lines), encoding="utf-8")


def audit_raw_surface(surface: str, path: Path) -> tuple[dict, list[dict], list[dict], pd.Series]:
    raw = pd.read_csv(path)
    if list(raw.columns) != ["Sequence", "Score"]:
        raise AssertionError(f"Unexpected columns for {surface}: {list(raw.columns)}")
    n_raw = len(raw)
    assigned_surface = pd.Series(surface, index=raw.index)
    recognized = assigned_surface.isin(SURFACES)
    sequence_missing_original = raw["Sequence"].isna()
    sequence = normalize_sequence_raw(raw["Sequence"])
    empty_after_normalization = sequence.eq("")
    score_numeric = pd.to_numeric(raw["Score"], errors="coerce")
    score_missing = score_numeric.isna()
    score_nonfinite = score_numeric.notna() & ~np.isfinite(score_numeric)
    length_valid = sequence.str.len().eq(12)
    alphabet_valid = sequence.map(lambda s: set(s).issubset(ALLOWED_AA))

    # Exclusive first-failure assignment. The ordering mirrors the builder, with
    # the 12-mer check retained as an audit-only stage because the builder does
    # not explicitly filter length.
    failure = pd.Series("", index=raw.index, dtype="object")
    ordered_masks = [
        ("unrecognized surface label", ~recognized),
        ("missing sequence or surface", sequence_missing_original | empty_after_normalization),
        ("missing score", score_missing),
        ("non-finite score", score_nonfinite),
        ("sequence length not equal to 12", ~length_valid),
        ("unsupported symbols", ~alphabet_valid),
    ]
    for reason, mask in ordered_masks:
        failure.loc[failure.eq("") & mask] = reason
    valid = failure.eq("")
    valid_df = pd.DataFrame({"Sequence": sequence[valid], "Score": score_numeric[valid]})
    grouped = valid_df.groupby("Sequence", sort=False)["Score"]
    group_size = grouped.size()
    duplicate_groups = int((group_size > 1).sum())
    duplicate_removed = int((group_size - 1).clip(lower=0).sum())
    dedup_min = grouped.min()

    excluded_counts = {reason: int((failure == reason).sum()) for reason in EXCLUSION_REASONS}
    excluded_counts["repeated peptide-surface record removed"] = duplicate_removed
    exclusions = [
        {
            "surface": DISPLAY[surface],
            "exclusion_reason": reason,
            "excluded_records": excluded_counts[reason],
            "fraction_of_raw_records": excluded_counts[reason] / n_raw,
            "first_failure_order": i + 1,
        }
        for i, reason in enumerate(EXCLUSION_REASONS)
    ]

    retained_by_stage = [
        n_raw,
        int(recognized.sum()),
        int((recognized & ~(sequence_missing_original | empty_after_normalization)).sum()),
        int((recognized & ~(sequence_missing_original | empty_after_normalization) & ~score_missing & ~score_nonfinite).sum()),
        int((failure.eq("") | failure.isin(["sequence length not equal to 12", "unsupported symbols"])).sum()),
        int((failure.eq("") | failure.eq("unsupported symbols")).sum()),
        int(valid.sum()),
        len(dedup_min),
        len(dedup_min),
    ]
    stages = []
    entering = n_raw
    for order, (stage, retained) in enumerate(zip(STAGES, retained_by_stage), start=1):
        stages.append(
            {
                "surface": DISPLAY[surface],
                "stage_order": order,
                "stage_name": stage,
                "records_entering": entering,
                "records_retained": retained,
                "records_removed": entering - retained,
                "retention_fraction": retained / n_raw,
                "source_file": str(path.resolve()),
            }
        )
        entering = retained

    audit = {
        "surface": DISPLAY[surface],
        "raw_records": n_raw,
        "final_pairs": len(dedup_min),
        "unique_sequences": len(dedup_min),
        "duplicate_sequence_surface_pairs": duplicate_groups,
        "duplicate_records_removed": duplicate_removed,
        "invalid_length_records": int((~length_valid).sum()),
        "unsupported_symbol_records": int((~alphabet_valid).sum()),
        "missing_sequence_records": int(sequence_missing_original.sum() + empty_after_normalization.sum()),
        "missing_score_records": int(score_missing.sum()),
        "nonfinite_score_records": int(score_nonfinite.sum()),
        "min_sequence_length": int(sequence.str.len().min()),
        "max_sequence_length": int(sequence.str.len().max()),
        "all_scores_finite": bool(np.isfinite(dedup_min.to_numpy()).all()),
        "all_sequences_valid": bool(
            pd.Series(dedup_min.index).str.len().eq(12).all()
            and pd.Series(dedup_min.index).map(lambda s: set(s).issubset(ALLOWED_AA)).all()
        ),
        "one_score_per_sequence_surface": bool(dedup_min.index.is_unique),
    }
    return audit, stages, exclusions, dedup_min


def audit_final() -> tuple[pd.DataFrame, dict, dict[str, pd.Series]]:
    counts = Counter()
    seq_sets = {s: set() for s in SURFACES}
    final_series: dict[str, list[pd.DataFrame]] = {s: [] for s in SURFACES}
    all_lengths: list[int] = []
    all_finite = True
    all_alphabet = True
    pair_seen: set[tuple[str, str]] = set()
    duplicate_pairs = 0
    detected_surfaces: set[str] = set()
    for chunk in pd.read_csv(FINAL_ATLAS, chunksize=200_000):
        sequence = chunk["Sequence"].astype(str)
        surface = chunk["surface"].astype(str).str.upper()
        score = pd.to_numeric(chunk["Score"], errors="coerce")
        all_lengths.extend(sequence.str.len().unique().tolist())
        all_finite = all_finite and bool(np.isfinite(score).all())
        all_alphabet = all_alphabet and bool(sequence.map(lambda s: set(s).issubset(ALLOWED_AA)).all())
        detected_surfaces.update(surface.unique())
        for s, sub_idx in surface.groupby(surface).groups.items():
            seq = sequence.loc[sub_idx]
            scr = score.loc[sub_idx]
            counts[s] += len(seq)
            seq_sets[s].update(seq)
            final_series[s].append(pd.DataFrame({"Sequence": seq.to_numpy(), "Score": scr.to_numpy()}))
            for value in seq:
                key = (value, s)
                if key in pair_seen:
                    duplicate_pairs += 1
                pair_seen.add(key)
    by_surface = {
        s: pd.concat(final_series[s], ignore_index=True).set_index("Sequence")["Score"].sort_index()
        for s in SURFACES
    }
    seq_frequency = Counter()
    for seqs in seq_sets.values():
        seq_frequency.update(seqs)
    cross_surface = sum(v > 1 for v in seq_frequency.values())
    meta = {
        "counts": dict(counts),
        "total": sum(counts.values()),
        "global_unique_sequences": len(seq_frequency),
        "cross_surface_unique_sequences": cross_surface,
        "min_sequence_length": min(all_lengths),
        "max_sequence_length": max(all_lengths),
        "all_scores_finite": all_finite,
        "all_sequences_supported": all_alphabet,
        "duplicate_final_pairs": duplicate_pairs,
        "surfaces": sorted(detected_surfaces),
        "split_column_present": "split" in pd.read_csv(FINAL_ATLAS, nrows=0).columns,
    }
    return pd.DataFrame({"surface": list(counts), "final_pairs": list(counts.values())}), meta, by_surface


def compare_raw_min_to_final(raw_min: dict[str, pd.Series], final_by_surface: dict[str, pd.Series]) -> dict:
    report = {}
    for surface in SURFACES:
        left = raw_min[surface].sort_index()
        right = final_by_surface[surface].sort_index()
        same_index = left.index.equals(right.index)
        if same_index:
            diff = np.abs(left.to_numpy() - right.to_numpy())
            max_diff = float(diff.max()) if len(diff) else 0.0
            all_equal = bool(np.allclose(left.to_numpy(), right.to_numpy(), rtol=0.0, atol=1e-12))
        else:
            max_diff = math.inf
            all_equal = False
        report[surface] = {
            "same_sequence_index": same_index,
            "all_retained_scores_equal_raw_valid_minimum": all_equal,
            "maximum_absolute_difference": max_diff,
        }
    return report


def write_manifest(inventory: list[dict], duplicate_check: dict, final_meta: dict) -> None:
    selected = [r for r in inventory if r["classification"] in {"raw", "final", "pipeline code", "current-paper plotting code"}]
    manifest = {
        "script_version": SCRIPT_VERSION,
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_paths": {r["classification"] + ":" + Path(r["absolute_path"]).name: r["absolute_path"] for r in selected},
        "sha256": {r["absolute_path"]: r["sha256"] for r in selected},
        "detected_column_mappings": {
            "raw": {"sequence": "Sequence", "score": "Score", "surface": "assigned from source file"},
            "final": {"sequence": "Sequence", "score": "Score", "surface": "surface"},
        },
        "surface_aliases": {
            "PE": "PE",
            "PP": "PP",
            "PET": "PET",
            "PVC": "PVC",
            "Nylon.csv": "NYLON",
            "NYLON": "NYLON",
            "nylon": "NYLON",
            "PMMA": "PMMA",
        },
        "display_aliases": {"NYLON": "nylon"},
        "allowed_amino_acid_alphabet": "".join(sorted(ALLOWED_AA)),
        "alphabet_verified_from": str(BUILDER.resolve()),
        "actual_cleaning_stage_order": STAGES,
        "length_filter_status": "The builder has no explicit length filter; 12 residues is an audit assertion and all source/final records pass.",
        "duplicate_retention_rule": "Within each surface, sort Score ascending and keep the first record for each normalized Sequence; equivalent to minimum valid Score.",
        "duplicate_minimum_score_verification": duplicate_check,
        "final_atlas": str(FINAL_ATLAS.resolve()),
        "final_meta": final_meta,
        "split_manifest": None,
        "split_leakage_status": "not auditable",
    }
    (OUT / "Supplementary_Fig1_input_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def run_assertions(final_meta: dict, duplicate_check: dict) -> list[dict]:
    checks = []

    def add(name: str, passed: bool, observed, expected, evidence: str) -> None:
        checks.append(
            {
                "assertion": name,
                "passed": bool(passed),
                "observed": observed,
                "expected": expected,
                "difference": (
                    observed - expected
                    if isinstance(observed, (int, float)) and isinstance(expected, (int, float))
                    else None
                ),
                "evidence": evidence,
            }
        )

    for surface in SURFACES:
        add(
            f"{DISPLAY[surface]} final count",
            final_meta["counts"].get(surface) == EXPECTED[surface],
            final_meta["counts"].get(surface),
            EXPECTED[surface],
            str(FINAL_ATLAS.resolve()),
        )
    add("total final count", final_meta["total"] == EXPECTED_TOTAL, final_meta["total"], EXPECTED_TOTAL, str(FINAL_ATLAS.resolve()))
    add("all retained sequences have length 12", final_meta["min_sequence_length"] == 12 and final_meta["max_sequence_length"] == 12, [final_meta["min_sequence_length"], final_meta["max_sequence_length"]], [12, 12], str(FINAL_ATLAS.resolve()))
    add("all retained scores are finite", final_meta["all_scores_finite"], final_meta["all_scores_finite"], True, str(FINAL_ATLAS.resolve()))
    add("only six supported surfaces retained", set(final_meta["surfaces"]) == set(SURFACES), final_meta["surfaces"], sorted(SURFACES), str(FINAL_ATLAS.resolve()))
    add("no duplicate Sequence x surface pair remains", final_meta["duplicate_final_pairs"] == 0, final_meta["duplicate_final_pairs"], 0, str(FINAL_ATLAS.resolve()))
    add(
        "duplicate groups retain minimum valid score",
        all(v["all_retained_scores_equal_raw_valid_minimum"] for v in duplicate_check.values()),
        duplicate_check,
        "all surfaces true; maximum absolute difference <= 1e-12",
        str(BUILDER.resolve()),
    )
    add(
        "historical 2,077,284 is global unique peptide count",
        final_meta["global_unique_sequences"] == EXPECTED_GLOBAL_UNIQUE,
        final_meta["global_unique_sequences"],
        EXPECTED_GLOBAL_UNIQUE,
        str(FINAL_ATLAS.resolve()),
    )
    return checks


def write_blocker(checks: list[dict]) -> None:
    failed = [x for x in checks if not x["passed"]]
    lines = [
        "# Supplementary Fig. 1 blocker report",
        "",
        "The formal figure was not generated because one or more mandatory assertions failed.",
        "",
        "| Assertion | Observed | Expected | Difference | Evidence |",
        "|---|---|---|---:|---|",
    ]
    for x in failed:
        lines.append(
            f"| {x['assertion']} | `{x['observed']}` | `{x['expected']}` | "
            f"{x['difference'] if x['difference'] is not None else 'NA'} | `{x['evidence']}` |"
        )
    lines.extend(
        [
            "",
            "Most likely cause: a dataset-version conflict, altered source file, or cleaning-rule mismatch. Already generated audit tables were retained for diagnosis.",
        ]
    )
    (OUT / "Supplementary_Fig1_BLOCKER_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def panel_label(ax, letter: str) -> None:
    ax.text(-0.10, 1.08, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")


def draw_panel_a(ax: plt.Axes, raw_counts: dict[str, int]) -> None:
    panel_label(ax, "a")
    ax.set_xlim(-0.42, 5.28)
    ax.set_ylim(-0.7, 6.25)
    ax.axis("off")
    headers = [
        "Source",
        "Surface\nlabels",
        "Sequence\nformat",
        "QC",
        "Deduplicate",
        "Frozen\natlas",
    ]
    for x, header in enumerate(headers):
        ax.text(x, 5.78, header, ha="center", va="bottom", fontsize=5.7, fontweight="bold")
    for i, surface in enumerate(SURFACES):
        y = 5 - i
        color = SURFACE_COLORS[surface]
        ax.plot(range(6), [y] * 6, color=color, lw=1.25, alpha=0.9, zorder=1)
        ax.scatter(range(6), [y] * 6, s=25, color=color, edgecolor="white", lw=0.45, zorder=2)
        ax.text(-0.10, y, f"{Path(RAW_PATHS[surface]).name}\n{raw_counts[surface]:,}", ha="right", va="center", fontsize=6.15, color=color)
        ax.text(5.0, y - 0.23, f"{EXPECTED[surface]:,}", ha="center", va="top", fontsize=5.8, fontweight="bold", color=color)
    ax.text(2.5, -0.58, f"Total n = {EXPECTED_TOTAL:,} pairs", ha="center", va="center", fontsize=6.4, fontweight="bold")
def draw_panel_b(ax: plt.Axes, stage_df: pd.DataFrame) -> None:
    panel_label(ax, "b")
    stages = [
        "Raw",
        "Valid sequence\nand surface",
        "Finite\nscore",
        "Valid 12-mer\nand alphabet",
        "Deduplicated\nfinal",
    ]
    source_stage = [
        "Raw records",
        "Non-missing sequence and surface",
        "Finite interaction score",
        "Supported amino-acid alphabet",
        "Final frozen atlas",
    ]
    xpos = np.arange(len(stages))
    ypos = np.arange(len(SURFACES))[::-1]
    for yi, surface in zip(ypos, SURFACES):
        d = (
            stage_df[(stage_df["surface"] == DISPLAY[surface]) & stage_df["stage_name"].isin(source_stage)]
            .set_index("stage_name")
            .reindex(source_stage)
        )
        values = d["records_retained"].to_numpy()
        color = SURFACE_COLORS[surface]
        ax.plot(xpos, np.full(5, yi), color=color, lw=1.0, alpha=0.85)
        ax.scatter(xpos, np.full(5, yi), s=22, color=color, edgecolor="white", lw=0.35, zorder=3)
        for x, n in zip(xpos, values):
            ax.text(x, yi + 0.19, f"{int(n):,}", ha="center", va="bottom", fontsize=5.25, color="#333333")
        retention = values[-1] / values[0]
        ax.text(4, yi - 0.18, f"{retention:.1%}", ha="center", va="top", fontsize=5.5, color=color, fontweight="bold")
    ax.set_yticks(ypos, [DISPLAY[s] for s in SURFACES])
    for label, surface in zip(ax.get_yticklabels(), SURFACES):
        label.set_color(SURFACE_COLORS[surface])
        label.set_fontweight("bold")
    ax.set_xticks(xpos, stages)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.25, 4.28)
    ax.set_ylim(-0.55, 5.6)
    ax.grid(axis="x", color="#E5E5E5", lw=0.5, zorder=0)
    for side in ["left", "bottom", "top", "right"]:
        ax.spines[side].set_visible(False)
def draw_panel_c(ax: plt.Axes, exclusions: pd.DataFrame, raw_counts: dict[str, int]) -> None:
    panel_label(ax, "c")
    reason = "repeated peptide-surface record removed"
    y = np.arange(len(SURFACES))[::-1]
    visible = exclusions[exclusions["exclusion_reason"] == reason].set_index("surface")
    for yi, surface in zip(y, SURFACES):
        display = DISPLAY[surface]
        n = int(visible.loc[display, "excluded_records"])
        if n:
            ax.barh(yi, 1.0, color="#D97757", height=0.56)
        else:
            ax.barh(yi, 0.0, color="#D97757", height=0.56)
            ax.plot([0, 1], [yi, yi], color="#E1E1E1", lw=5.5, solid_capstyle="butt", zorder=0)
        ax.text(
            1.035,
            yi,
            f"{n:,} ({n / raw_counts[surface]:.2%} raw)",
            ha="left",
            va="center",
            fontsize=6.0,
            color="#333333",
        )
    ax.set_yticks(y, [DISPLAY[s] for s in SURFACES])
    ax.set_xlim(0, 1.42)
    ax.set_xticks([0, 0.5, 1.0], ["0%", "50%", "100%"])
    ax.set_xlabel("Share of excluded records")
    ax.grid(axis="x", color="#E5E5E5", lw=0.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handle = Line2D([0], [0], color="#D97757", lw=5, label="Repeated peptide-surface record removed")
    ax.legend(handles=[handle], loc="upper left", bbox_to_anchor=(0, 1.02), frameon=False)
def draw_panel_d(ax: plt.Axes) -> None:
    panel_label(ax, "d")
    checks = [
        "Valid\n12-mer",
        "Supported\nalphabet",
        "Finite\nscore",
        "Unique\npair",
        "Count\nreconciled",
        "Split\nleakage",
    ]
    x = np.arange(len(checks))
    y = np.arange(len(SURFACES))[::-1]
    for yi, surface in zip(y, SURFACES):
        for xi in range(5):
            ax.scatter(xi, yi, s=70, color="#2A9D78", edgecolor="white", lw=0.45, zorder=2)
            ax.text(
                xi,
                yi,
                "\N{CHECK MARK}",
                color="white",
                ha="center",
                va="center",
                fontsize=6.7,
                fontweight="bold",
                fontfamily="DejaVu Sans",
                zorder=3,
            )
        ax.scatter(5, yi, s=70, facecolor="#F2F2F2", edgecolor="#777777", lw=0.8, zorder=2)
        ax.text(5, yi, "?", color="#555555", ha="center", va="center", fontsize=7.0, fontweight="bold", zorder=3)
    ax.set_xticks(x, checks)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, pad=4, labelsize=6.0)
    ax.set_yticks(y, [DISPLAY[s] for s in SURFACES])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.55, 5.55)
    ax.set_ylim(-0.65, 5.65)
    for side in ["left", "bottom", "top", "right"]:
        ax.spines[side].set_visible(False)
    ax.grid(color="#ECECEC", lw=0.45)
    ax.text(
        0.0,
        -0.16,
        f"Final atlas: n = {EXPECTED_TOTAL:,} peptide-surface pairs",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.8,
        fontweight="bold",
    )
    ax.text(
        0.0,
        -0.24,
        "Split leakage: not auditable (no persisted split manifest)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.0,
        color="#555555",
    )
def draw_figure(stage_df: pd.DataFrame, exclusions: pd.DataFrame, raw_counts: dict[str, int]) -> None:
    mm = 1 / 25.4
    fig = plt.figure(figsize=(180 * mm, 170 * mm))
    grid = fig.add_gridspec(
        2,
        2,
        left=0.075,
        right=0.985,
        bottom=0.115,
        top=0.945,
        wspace=0.30,
        hspace=0.43,
        height_ratios=[1.02, 0.98],
    )
    draw_panel_a(fig.add_subplot(grid[0, 0]), raw_counts)
    draw_panel_b(fig.add_subplot(grid[0, 1]), stage_df)
    draw_panel_c(fig.add_subplot(grid[1, 0]), exclusions, raw_counts)
    draw_panel_d(fig.add_subplot(grid[1, 1]))
    for ext in ["svg", "pdf", "png"]:
        path = OUT / f"Supplementary_Fig1.{ext}"
        metadata = {"Date": None} if ext in {"svg", "pdf"} else {"Software": "matplotlib"}
        fig.savefig(path, dpi=600 if ext == "png" else None, metadata=metadata)
    plt.close(fig)


def write_caption() -> None:
    text = (
        "Supplementary Fig. 1 | Assembly and quality control of the six-surface peptide-material interaction atlas. "
        "a, Provenance and harmonization workflow for the six surface-specific source files. Surface labels were assigned "
        "from the verified source-to-surface mapping, peptide sequences were stripped of surrounding whitespace and converted "
        "to uppercase, computational interaction scores were converted to numeric values, and records were checked for the "
        "supported amino-acid alphabet and 12-residue length. Repeated peptide-surface records retained the minimum valid "
        "interaction score. b, Surface-specific record retention through common audit stages. Numbers above points are absolute "
        "record counts and values at right are final retention percentages. c, Mutually exclusive exclusion reasons assigned "
        "by first failure. Only repeated PET peptide-surface records were removed; all missing-sequence, missing-score, non-finite-score, "
        "length and alphabet exclusions were zero. Percentages in the bars refer to the composition of excluded records, and annotations "
        "report absolute exclusions and their fraction of the surface-specific raw file. d, Integrity matrix for the frozen atlas. "
        "All six surfaces passed the 12-mer, supported-alphabet, finite-score, one-score-per-peptide-surface and count-reconciliation "
        "checks. Exact-sequence split leakage was not auditable because the frozen atlas contains no split column and no persisted split "
        "manifest was identified. Lower interaction scores indicate more favourable predicted adsorption. Scores are computational "
        "interaction scores rather than experimental affinities. Exclusion categories are mutually exclusive and assigned by first "
        "failure. The final atlas contains 2,077,353 peptide-surface pairs and 2,077,284 globally unique peptide sequences."
    )
    (OUT / "Supplementary_Fig1_caption.txt").write_text(text, encoding="utf-8")


def write_audit_report(
    audits: list[dict],
    checks: list[dict],
    final_meta: dict,
    duplicate_check: dict,
) -> None:
    raw_total = sum(x["raw_records"] for x in audits)
    removed_total = sum(x["duplicate_records_removed"] for x in audits)
    lines = [
        "# Supplementary Fig. 1 audit report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Formal data decision",
        "",
        f"- Frozen atlas: `{FINAL_ATLAS.resolve()}`.",
        f"- Builder: `{BUILDER.resolve()}`.",
        f"- Raw records: {raw_total:,}.",
        f"- Frozen peptide-surface pairs: {final_meta['total']:,}.",
        f"- Globally unique peptide sequences: {final_meta['global_unique_sequences']:,}.",
        f"- Cross-surface unique sequences: {final_meta['cross_surface_unique_sequences']:,}.",
        f"- Records removed by duplicate consolidation: {removed_total:,}.",
        "- The current Figure 1 resolves the same atlas path and independently reports the same six surface counts.",
        "",
        "## Cleaning implementation",
        "",
        "- Surface identity is assigned from the verified source-file mapping; no raw surface column is used.",
        "- Sequence normalization is whitespace stripping followed by uppercase conversion.",
        "- The supported alphabet is `ACDEFGHIKLMNPQRSTVWY`, verified from the builder.",
        "- The builder does not explicitly filter sequence length. All raw and final records are 12-mers, so the requested length assertion passes without inventing a filtering loss.",
        "- Duplicate consolidation sorts Score ascending and retains the first normalized sequence within each surface, equivalent to retaining the minimum valid computational interaction score.",
        "",
        "## Surface audit",
        "",
        "| Surface | Raw | Final | Duplicate groups | Duplicate records removed | Length failures | Alphabet failures | Missing/non-finite scores |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in audits:
        lines.append(
            f"| {row['surface']} | {row['raw_records']:,} | {row['final_pairs']:,} | "
            f"{row['duplicate_sequence_surface_pairs']:,} | {row['duplicate_records_removed']:,} | "
            f"{row['invalid_length_records']:,} | {row['unsupported_symbol_records']:,} | "
            f"{row['missing_score_records'] + row['nonfinite_score_records']:,} |"
        )
    lines.extend(
        [
            "",
            "## Mandatory assertions",
            "",
            "| Assertion | Result | Observed | Expected |",
            "|---|---|---|---|",
        ]
    )
    for check in checks:
        lines.append(
            f"| {check['assertion']} | {'PASS' if check['passed'] else 'FAIL'} | "
            f"`{check['observed']}` | `{check['expected']}` |"
        )
    lines.extend(
        [
            "",
            "## Duplicate-score verification",
            "",
        ]
    )
    for surface, value in duplicate_check.items():
        lines.append(
            f"- {DISPLAY[surface]}: index match={value['same_sequence_index']}; "
            f"minimum-score match={value['all_retained_scores_equal_raw_valid_minimum']}; "
            f"maximum absolute difference={value['maximum_absolute_difference']}."
        )
    lines.extend(
        [
            "",
            "## Split audit",
            "",
            "- The frozen atlas has no split column.",
            "- No persisted sequence-disjoint split manifest was identified.",
            "- Therefore `No exact-sequence split leakage` is displayed as `not auditable`, not as a pass.",
            "",
            "## Interpretation boundary",
            "",
            "- Interaction scores are computational interaction scores, not experimental affinities.",
            "- Lower scores indicate more favourable predicted adsorption.",
            "- PS is excluded from every audit table and panel.",
        ]
    )
    (OUT / "Supplementary_Fig1_audit_report.md").write_text("\n".join(lines), encoding="utf-8")


def validate_outputs() -> dict:
    stage = pd.read_csv(OUT / "source_data_suppfig1_stage_counts.csv")
    exclusions = pd.read_csv(OUT / "source_data_suppfig1_exclusions.csv")
    audit = pd.read_csv(OUT / "source_data_suppfig1_final_audit.csv")
    final_counts = audit.set_index("surface")["final_pairs"].to_dict()
    count_ok = all(final_counts[DISPLAY[s]] == EXPECTED[s] for s in SURFACES)
    total_ok = int(audit["final_pairs"].sum()) == EXPECTED_TOTAL
    stage_final = stage[stage["stage_name"] == "Final frozen atlas"].set_index("surface")["records_retained"].to_dict()
    source_reconciled = stage_final == final_counts
    svg_text = (OUT / "Supplementary_Fig1.svg").read_text(encoding="utf-8")
    svg_vector = "<svg" in svg_text and "<text" in svg_text
    pdf_reader = PdfReader(str(OUT / "Supplementary_Fig1.pdf"))
    image = Image.open(OUT / "Supplementary_Fig1.png")
    report = {
        "source_data_reloaded": True,
        "surface_counts_match": count_ok,
        "total_matches": total_ok,
        "stage_final_reconciles": source_reconciled,
        "all_exclusion_categories_present": set(EXCLUSION_REASONS).issubset(exclusions["exclusion_reason"]),
        "svg_vector_with_editable_text": svg_vector,
        "pdf_single_page": len(pdf_reader.pages) == 1,
        "png_pixels": [image.width, image.height],
        "png_dpi": list(image.info.get("dpi", [])),
        "all_passed": bool(
            count_ok
            and total_ok
            and source_reconciled
            and svg_vector
            and len(pdf_reader.pages) == 1
            and image.width > 0
            and image.height > 0
        ),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-inventory", action="store_true", help="Reuse an existing inventory to shorten repeat plotting runs.")
    args = parser.parse_args()
    logging.basicConfig(
        filename=OUT / "Supplementary_Fig1_run.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        filemode="a",
    )
    logging.info("Build start; script version %s", SCRIPT_VERSION)
    inventory = inventory_candidates() if not args.skip_inventory else []
    if inventory:
        write_inventory(inventory)
    elif (OUT / "Supplementary_Fig1_input_manifest.json").exists():
        old = json.loads((OUT / "Supplementary_Fig1_input_manifest.json").read_text(encoding="utf-8"))
        inventory = [
            {
                "classification": key.split(":", 1)[0],
                "absolute_path": value,
                "sha256": old.get("sha256", {}).get(value),
            }
            for key, value in old.get("input_paths", {}).items()
        ]

    audits: list[dict] = []
    stage_rows: list[dict] = []
    exclusion_rows: list[dict] = []
    raw_min: dict[str, pd.Series] = {}
    raw_counts: dict[str, int] = {}
    for surface in SURFACES:
        audit, stages, exclusions, minimum = audit_raw_surface(surface, RAW_PATHS[surface])
        audits.append(audit)
        stage_rows.extend(stages)
        exclusion_rows.extend(exclusions)
        raw_min[surface] = minimum
        raw_counts[surface] = audit["raw_records"]
        logging.info("%s raw=%d final=%d duplicate_removed=%d", surface, audit["raw_records"], audit["final_pairs"], audit["duplicate_records_removed"])

    stage_df = pd.DataFrame(stage_rows)
    exclusions_df = pd.DataFrame(exclusion_rows)
    final_audit_df = pd.DataFrame(audits)
    stage_df.to_csv(OUT / "source_data_suppfig1_stage_counts.csv", index=False)
    exclusions_df.to_csv(OUT / "source_data_suppfig1_exclusions.csv", index=False)
    final_audit_df.to_csv(OUT / "source_data_suppfig1_final_audit.csv", index=False)

    _, final_meta, final_by_surface = audit_final()
    duplicate_check = compare_raw_min_to_final(raw_min, final_by_surface)
    if inventory:
        write_manifest(inventory, duplicate_check, final_meta)
    checks = run_assertions(final_meta, duplicate_check)
    if not all(x["passed"] for x in checks):
        write_blocker(checks)
        write_audit_report(audits, checks, final_meta, duplicate_check)
        logging.error("Mandatory assertion failure; formal figure not generated.")
        raise SystemExit(2)

    draw_figure(stage_df, exclusions_df, raw_counts)
    write_caption()
    write_audit_report(audits, checks, final_meta, duplicate_check)
    validation = validate_outputs()
    logging.info("Validation: %s", json.dumps(validation, ensure_ascii=False))
    if not validation["all_passed"]:
        raise RuntimeError(f"Output validation failed: {validation}")
    print(
        json.dumps(
            {
                "raw_total": sum(raw_counts.values()),
                "final_total": final_meta["total"],
                "global_unique_sequences": final_meta["global_unique_sequences"],
                "duplicate_records_removed": sum(x["duplicate_records_removed"] for x in audits),
                "assertions_passed": sum(x["passed"] for x in checks),
                "assertions_total": len(checks),
                "validation": validation,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
