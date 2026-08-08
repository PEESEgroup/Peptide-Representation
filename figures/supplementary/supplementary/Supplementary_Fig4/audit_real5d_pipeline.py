#!/usr/bin/env python
"""Read-only audit and source-data build for Supplementary Fig. 4."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]

BUILDER = ROOT / "build_sequence_surface_dataset_real5d_6surface.py"
FINAL_DATA = ROOT / "sequence_surface_dataset_real5d_6surface.csv"
RAW_TABLE = ROOT / "sequence_surface_dataset_real5d_6surface_surface_descriptors_raw.csv"
SCALED_TABLE = ROOT / "sequence_surface_dataset_real5d_6surface_surface_descriptors.csv"
TRAIN_CODE = ROOT / "train_sequence_surface_baseline32_descriptor_aware_scmtp.py"
BASE_CODE = ROOT / "train_sequence_surface_baseline18_moe_surface.py"
LOSO_CODE = ROOT / "train_sequence_surface_baseline33_loso_descriptor_scmtp.py"
LOSO_SCALE_CODE = ROOT / "train_sequence_surface_baseline34B_richer_descriptor_scale_scmtp.py"
INFER_CODE = (
    ROOT
    / "train32_inference_wrapper_package_v2_seqfeatfix"
    / "train32_inference_wrapper_package"
    / "scripts"
    / "infer_train32_candidates.py"
)
CKPT = (
    ROOT
    / "seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp"
    / "k1_default"
    / "best_train32_model.pt"
)
CKPT_CONFIG = CKPT.parent / "train32_config.json"
ROUTING_MATRIX = ROOT / "figure3_revision" / "data" / "fig3b_surface_expert_matrix.csv"
ROUTING_PROVENANCE = ROOT / "figure3_revision" / "reports" / "data_provenance.md"
DOWNSTREAM_FAMILY_MAP = (
    ROOT
    / "aux_pretraining_server_package"
    / "final_checkpoints"
    / "aux_surface_family_selected"
    / "downstream_surface_family_map.csv"
)

SURFACES = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]
DISPLAY = {"NYLON": "nylon", **{s: s for s in SURFACES if s != "NYLON"}}
RAW_KEYS = ["gamma_d", "gamma_p", "delta_D", "delta_P", "delta_H"]
BUILDER_RAW_KEYS = ["gamma_d", "gamma_p", "deltaD", "deltaP", "deltaH"]
MODEL_COLUMNS = [
    "surface_energy_dispersion_norm",
    "surface_energy_polar_norm",
    "hsp_deltaD_norm",
    "hsp_deltaP_norm",
    "hsp_deltaH_norm",
]
DIVISORS = np.asarray([40.0, 15.0, 25.0, 20.0, 20.0], dtype=float)
SURFACE_COLORS = {
    "PE": "#4C78A8",
    "PP": "#72A0C1",
    "PET": "#D97757",
    "PVC": "#B85C72",
    "NYLON": "#65A46E",
    "PMMA": "#9A7BB5",
}
MARKERS = {
    "polyolefin": "o",
    "polyester": "s",
    "halogenated vinyl polymer": "^",
    "polyamide": "D",
    "poly(methacrylate)": "P",
}
CHEMICAL_FAMILY = {
    "PE": "polyolefin",
    "PP": "polyolefin",
    "PET": "polyester",
    "PVC": "halogenated vinyl polymer",
    "NYLON": "polyamide",
    "PMMA": "poly(methacrylate)",
}
COARSE_PROPERTY = {
    "PE": "non-polar hydrocarbon polymer",
    "PP": "non-polar hydrocarbon polymer",
    "PET": "aromatic ester-containing polymer",
    "PVC": "chlorinated vinyl polymer",
    "NYLON": "amide-containing, hydrogen-bonding polymer",
    "PMMA": "acrylic ester-containing polymer",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_builder_module():
    spec = importlib.util.spec_from_file_location("suppfig4_real5d_builder", BUILDER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {BUILDER}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def literal_assignment(path: Path, name: str):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id == name for t in targets):
                return ast.literal_eval(node.value)
    raise KeyError(f"{name} not found in {path}")


def inspect_checkpoint() -> dict:
    """Load only trusted tensor/primitive metadata using torch weights_only=True."""
    torch_python = Path(os.environ.get("SUPPFIG4_TORCH_PYTHON", sys.executable))
    if not torch_python.exists():
        return {"status": "not inspected", "reason": f"torch runtime missing: {torch_python}"}
    code = r"""
import json, os, torch
p = os.environ["SUPPFIG4_CKPT"]
o = torch.load(p, map_location="cpu", weights_only=True)
sd = o.get("model", o.get("state_dict", {}))
shapes = {k: list(v.shape) for k, v in sd.items() if "surface_encoder" in k and hasattr(v, "shape")}
keep = {
    "status": "weights_only inspection passed",
    "keys": sorted(o.keys()),
    "surface_feature_columns": o.get("surface_feature_columns"),
    "surface2idx": o.get("surface2idx"),
    "surface_target_stats": o.get("surface_target_stats"),
    "surface_to_family": o.get("surface_to_family"),
    "variant_config": o.get("variant_config"),
    "model_type": o.get("model_type"),
    "surface_encoder_shapes": shapes,
}
print(json.dumps(keep))
"""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["SUPPFIG4_CKPT"] = str(CKPT)
    run = subprocess.run(
        [str(torch_python), "-c", code],
        env=env,
        check=False,
        capture_output=True,
    )
    stdout = run.stdout.decode("utf-8", errors="strict")
    if run.returncode != 0:
        stderr = run.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"weights_only checkpoint inspection failed: {stderr}")
    return json.loads(stdout.strip().splitlines()[-1])


def verify_final_dataset(scaled: pd.DataFrame) -> dict:
    expected = {
        row.surface: row[MODEL_COLUMNS].to_numpy(dtype=float)
        for _, row in scaled.set_index("surface", drop=False).iterrows()
    }
    observed: dict[str, list[np.ndarray]] = {s: [] for s in SURFACES}
    row_count = 0
    for chunk in pd.read_csv(
        FINAL_DATA,
        usecols=["surface"] + MODEL_COLUMNS,
        chunksize=250_000,
    ):
        chunk["surface"] = chunk["surface"].astype(str).str.upper()
        row_count += len(chunk)
        for surface, group in chunk.groupby("surface", sort=False):
            values = group[MODEL_COLUMNS].drop_duplicates().to_numpy(dtype=float)
            observed.setdefault(surface, []).extend(values)
    unique_values = {}
    for surface in SURFACES:
        if not observed[surface]:
            raise AssertionError(f"Surface absent from final dataset: {surface}")
        arr = np.unique(np.vstack(observed[surface]), axis=0)
        unique_values[surface] = arr.tolist()
        if arr.shape != (1, 5):
            raise AssertionError(f"{surface} has {arr.shape[0]} descriptor vectors")
        np.testing.assert_allclose(arr[0], expected[surface], rtol=0, atol=1e-9)
    return {"row_count": row_count, "unique_descriptor_vectors": unique_values}


def pca_centered(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    centered = x - mean
    u, s, vt = np.linalg.svd(centered, full_matrices=False)
    scores = u[:, :2] * s[:2]
    loadings = vt[:2].T
    for j in range(2):
        k = int(np.argmax(np.abs(loadings[:, j])))
        if loadings[k, j] < 0:
            loadings[:, j] *= -1
            scores[:, j] *= -1
    variance = (s**2) / (len(x) - 1)
    explained = variance / variance.sum()
    return scores, loadings, explained[:2], mean


def build_source_data() -> dict:
    required = [
        BUILDER,
        FINAL_DATA,
        RAW_TABLE,
        SCALED_TABLE,
        TRAIN_CODE,
        BASE_CODE,
        LOSO_CODE,
        INFER_CODE,
        CKPT,
        CKPT_CONFIG,
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    builder = load_builder_module()
    raw_code = builder.RAW_SURFACE_VALUES
    scaled_code = builder.SURFACE_FEATURES
    order_code = list(builder.SURFACE_FEATURE_COLUMNS)
    if order_code != MODEL_COLUMNS:
        raise AssertionError(f"Unexpected builder descriptor order: {order_code}")

    raw_disk = pd.read_csv(RAW_TABLE)
    raw_disk["surface"] = raw_disk["surface"].astype(str).str.upper()
    scaled_disk = pd.read_csv(SCALED_TABLE)
    scaled_disk["surface"] = scaled_disk["surface"].astype(str).str.upper()
    raw_disk = raw_disk.set_index("surface").loc[SURFACES].reset_index()
    scaled_disk = scaled_disk.set_index("surface").loc[SURFACES].reset_index()

    raw_matrix = np.asarray(
        [[raw_code[s][k] for k in BUILDER_RAW_KEYS] for s in SURFACES],
        dtype=float,
    )
    scaled_full = raw_matrix / DIVISORS
    scaled_project = np.asarray([scaled_code[s] for s in SURFACES], dtype=float)
    np.testing.assert_allclose(
        raw_disk[BUILDER_RAW_KEYS].to_numpy(float), raw_matrix, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        scaled_disk[MODEL_COLUMNS].to_numpy(float), scaled_project, rtol=0, atol=1e-12
    )
    # The builder uses Python's scalar round(..., 3). At the binary midpoint
    # 36.3/40, this stores NYLON gamma_d as 0.907 rather than NumPy's 0.908.
    # The formal project value is checked against the full-precision division
    # with the prespecified 1e-3 tolerance.
    np.testing.assert_allclose(scaled_project, scaled_full, rtol=0, atol=1e-3)

    infer_defaults = literal_assignment(INFER_CODE, "REAL5D_DEFAULT")
    infer_columns = literal_assignment(INFER_CODE, "REAL5D_COLUMNS_DEFAULT")
    if list(infer_columns) != MODEL_COLUMNS:
        raise AssertionError(f"Inference descriptor order differs: {infer_columns}")
    infer_matrix = np.asarray([infer_defaults[s] for s in SURFACES], dtype=float)
    np.testing.assert_allclose(infer_matrix, scaled_project, rtol=0, atol=1e-12)

    checkpoint = inspect_checkpoint()
    if checkpoint.get("status") != "weights_only inspection passed":
        raise AssertionError(f"Checkpoint metadata unavailable: {checkpoint}")
    if checkpoint.get("surface_feature_columns") != MODEL_COLUMNS:
        raise AssertionError("Checkpoint descriptor order differs from builder")
    expected_map = {s: i for i, s in enumerate(SURFACES)}
    if checkpoint.get("surface2idx") != expected_map:
        raise AssertionError(f"Checkpoint surface mapping differs: {checkpoint.get('surface2idx')}")
    first_descriptor_shape = checkpoint["surface_encoder_shapes"].get(
        "surface_encoder.descriptor_encoder.0.weight"
    )
    if first_descriptor_shape != [32, 5]:
        raise AssertionError(f"Unexpected descriptor encoder input shape: {first_descriptor_shape}")
    if any(k in checkpoint["keys"] for k in ["descriptor_mean", "descriptor_std", "descriptor_scaler"]):
        raise AssertionError("Checkpoint unexpectedly stores descriptor standardization statistics")

    dataset_audit = verify_final_dataset(scaled_disk)

    raw_rows = []
    for i, surface in enumerate(SURFACES):
        raw_rows.append(
            {
                "surface": DISPLAY[surface],
                "chemical_family": CHEMICAL_FAMILY[surface],
                **dict(zip(RAW_KEYS, raw_matrix[i])),
                "surface_energy_unit": "mN m^-1 (equivalent to mJ m^-2)",
                "hansen_unit": "MPa^0.5",
                "value_source": "literature-informed project constants",
                "source_reference": "not encoded in the project builder",
                "source_file": str(BUILDER.resolve()),
            }
        )
    raw_out = pd.DataFrame(raw_rows)
    raw_out.to_csv(OUT / "source_data_suppfig4_raw_descriptors.csv", index=False)

    scaled_rows = []
    for i, surface in enumerate(SURFACES):
        row = {
            "surface": DISPLAY[surface],
            "normalization_stage": "fixed-scaled model input",
            "gamma_d_value": scaled_project[i, 0],
            "gamma_p_value": scaled_project[i, 1],
            "delta_D_value": scaled_project[i, 2],
            "delta_P_value": scaled_project[i, 3],
            "delta_H_value": scaled_project[i, 4],
            "gamma_d_full_precision": scaled_full[i, 0],
            "gamma_p_full_precision": scaled_full[i, 1],
            "delta_D_full_precision": scaled_full[i, 2],
            "delta_P_full_precision": scaled_full[i, 3],
            "delta_H_full_precision": scaled_full[i, 4],
            "gamma_d_divisor": DIVISORS[0],
            "gamma_p_divisor": DIVISORS[1],
            "delta_D_divisor": DIVISORS[2],
            "delta_P_divisor": DIVISORS[3],
            "delta_H_divisor": DIVISORS[4],
        }
        scaled_rows.append(row)
    scaled_out = pd.DataFrame(scaled_rows)
    scaled_out.to_csv(OUT / "source_data_suppfig4_scaled_descriptors.csv", index=False)

    projection = raw_out[
        ["surface", "chemical_family", "gamma_d", "gamma_p", "delta_D", "delta_P", "delta_H"]
    ].copy()
    projection["surface_color"] = [SURFACE_COLORS[s] for s in SURFACES]
    projection["marker"] = [MARKERS[CHEMICAL_FAMILY[s]] for s in SURFACES]
    projection.to_csv(OUT / "source_data_suppfig4_projection_coordinates.csv", index=False)

    scores, loadings, explained, pca_mean = pca_centered(scaled_project)
    pca_scores = pd.DataFrame(
        {
            "surface": [DISPLAY[s] for s in SURFACES],
            "chemical_family": [CHEMICAL_FAMILY[s] for s in SURFACES],
            "PC1": scores[:, 0],
            "PC2": scores[:, 1],
            "explained_variance_PC1": explained[0],
            "explained_variance_PC2": explained[1],
            "descriptor_stage_used": "fixed-scaled model input (project-stored values)",
        }
    )
    pca_scores.to_csv(OUT / "source_data_suppfig4_pca_scores.csv", index=False)
    pca_loadings = pd.DataFrame(
        {
            "descriptor": RAW_KEYS,
            "PC1_loading": loadings[:, 0],
            "PC2_loading": loadings[:, 1],
            "descriptor_stage_used": "fixed-scaled model input (project-stored values)",
        }
    )
    pca_loadings.to_csv(OUT / "source_data_suppfig4_pca_loadings.csv", index=False)

    pd.DataFrame(
        [
            {
                "status": "not applicable to the frozen model",
                "reason": "The frozen model uses fixed reference scaling only; descriptor z-standardization is not implemented.",
            }
        ]
    ).to_csv(OUT / "source_data_suppfig4_loso_normalization.csv", index=False)

    distance_rows = []
    for i, held in enumerate(SURFACES):
        train_mask = np.arange(len(SURFACES)) != i
        train = scaled_project[train_mask]
        held_vec = scaled_project[i]
        mean = train.mean(axis=0)
        std = train.std(axis=0, ddof=0)
        if np.any(std <= 0):
            raise AssertionError(f"Zero diagnostic descriptor standard deviation for {held}")
        held_z = (held_vec - mean) / std
        train_z = (train - mean) / std
        pair_dist = np.linalg.norm(train_z - held_z, axis=1)
        train_names = [s for j, s in enumerate(SURFACES) if j != i]
        nearest_idx = int(np.argmin(pair_dist))
        in_range = np.logical_and(held_vec >= train.min(axis=0), held_vec <= train.max(axis=0))
        distance_rows.append(
            {
                "held_out_surface": DISPLAY[held],
                "euclidean_z_distance": float(np.linalg.norm(held_z)),
                "nearest_training_surface": DISPLAY[train_names[nearest_idx]],
                "nearest_training_distance": float(pair_dist[nearest_idx]),
                "inside_training_range_count": int(in_range.sum()),
                "outside_training_range_count": int((~in_range).sum()),
                "distance_role": "diagnostic_only",
            }
        )
    distance_out = pd.DataFrame(distance_rows)
    distance_out.to_csv(OUT / "source_data_suppfig4_loso_distance.csv", index=False)

    family_rows = []
    for surface in SURFACES:
        family_rows.append(
            {
                "surface": DISPLAY[surface],
                "predefined_chemical_family": CHEMICAL_FAMILY[surface],
                "coarse_chemical_property": COARSE_PROPERTY[surface],
                "routing_group_if_supported": "",
                "routing_group_role": "not_assigned",
                "evidence_file": str(ROUTING_MATRIX.resolve()),
            }
        )
    family_out = pd.DataFrame(family_rows)
    family_out.to_csv(OUT / "source_data_suppfig4_family_annotations.csv", index=False)

    recomputed_scores = (scaled_project - pca_mean) @ loadings
    np.testing.assert_allclose(recomputed_scores, scores, rtol=0, atol=1e-12)
    if not np.isfinite(raw_matrix).all() or not np.isfinite(scaled_project).all():
        raise AssertionError("Non-finite descriptor value")

    training_text = TRAIN_CODE.read_text(encoding="utf-8")
    base_text = BASE_CODE.read_text(encoding="utf-8")
    loso_text = LOSO_CODE.read_text(encoding="utf-8")
    infer_text = INFER_CODE.read_text(encoding="utf-8")
    descriptor_z_tokens = [
        "descriptor_mean",
        "descriptor_std",
        "StandardScaler",
        "surface_feats.mean(",
        "surface_feats.std(",
    ]
    descriptor_z_found = {
        token: [
            str(path)
            for path, text in [
                (TRAIN_CODE, training_text),
                (BASE_CODE, base_text),
                (LOSO_CODE, loso_text),
                (INFER_CODE, infer_text),
            ]
            if token in text
        ]
        for token in descriptor_z_tokens
    }
    if any(descriptor_z_found.values()):
        raise AssertionError(f"Possible descriptor z-standardization found: {descriptor_z_found}")

    inventory_paths = [
        BUILDER,
        RAW_TABLE,
        SCALED_TABLE,
        FINAL_DATA,
        TRAIN_CODE,
        BASE_CODE,
        INFER_CODE,
        CKPT_CONFIG,
        CKPT,
        LOSO_CODE,
        LOSO_SCALE_CODE,
        DOWNSTREAM_FAMILY_MAP,
        ROUTING_MATRIX,
        ROUTING_PROVENANCE,
    ]
    inventory_rows = []
    roles = {
        BUILDER: "formal six-surface dataset builder and descriptor constants",
        RAW_TABLE: "formal raw descriptor export",
        SCALED_TABLE: "formal fixed-scaled descriptor export",
        FINAL_DATA: "frozen six-surface atlas consumed by training",
        TRAIN_CODE: "frozen-model training implementation",
        BASE_CODE: "dataset loader, surface mapping and surface encoder base",
        INFER_CODE: "frozen-model candidate inference implementation",
        CKPT_CONFIG: "frozen-model run configuration",
        CKPT: "frozen-model checkpoint metadata and weights",
        LOSO_CODE: "strict descriptor-only LOSO implementation",
        LOSO_SCALE_CODE: "later strict LOSO score-scale implementation",
        DOWNSTREAM_FAMILY_MAP: "downstream chemical-family metadata; not learned routing",
        ROUTING_MATRIX: "surface-by-expert routing output with checkpoint-native indices",
        ROUTING_PROVENANCE: "routing provenance and interpretation boundary",
    }
    for path in inventory_paths:
        if path.exists():
            inventory_rows.append(
                {
                    "path": str(path.resolve()),
                    "role": roles.get(path, ""),
                    "descriptor_order": ";".join(MODEL_COLUMNS)
                    if path in [BUILDER, SCALED_TABLE, FINAL_DATA, TRAIN_CODE, BASE_CODE, INFER_CODE, CKPT]
                    else "",
                    "normalization": "fixed reference scaling"
                    if path in [BUILDER, SCALED_TABLE, FINAL_DATA, TRAIN_CODE, BASE_CODE, INFER_CODE, CKPT]
                    else "not a descriptor-normalization source",
                    "descriptor_statistics_stored": "no",
                    "changes_by_loso_fold": "no",
                    "association": "current frozen model"
                    if path in [BUILDER, RAW_TABLE, SCALED_TABLE, FINAL_DATA, TRAIN_CODE, BASE_CODE, INFER_CODE, CKPT_CONFIG, CKPT]
                    else "supporting or later analysis",
                    "sha256": sha256(path),
                }
            )
    inventory = pd.DataFrame(inventory_rows)
    lines = [
        "# Supplementary Fig. 4 code inventory",
        "",
        "No AGENTS.md was present under the project root.",
        "",
        "| path | role | descriptor order | normalization | descriptor statistics stored | changes by LOSO fold | association | SHA256 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in inventory.iterrows():
        lines.append(
            f"| `{r['path']}` | {r['role']} | {r['descriptor_order']} | {r['normalization']} | "
            f"{r['descriptor_statistics_stored']} | {r['changes_by_loso_fold']} | {r['association']} | `{r['sha256']}` |"
        )
    (OUT / "Supplementary_Fig4_code_inventory.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest = {
        "figure": "Supplementary Fig. 4",
        "formal_descriptor_source": {
            "builder": str(BUILDER.resolve()),
            "raw_table": str(RAW_TABLE.resolve()),
            "scaled_table": str(SCALED_TABLE.resolve()),
            "frozen_atlas": str(FINAL_DATA.resolve()),
        },
        "training_code": str(TRAIN_CODE.resolve()),
        "inference_code": str(INFER_CODE.resolve()),
        "checkpoint": str(CKPT.resolve()),
        "checkpoint_metadata_inspection": checkpoint,
        "descriptor_order_raw": RAW_KEYS,
        "descriptor_order_model": MODEL_COLUMNS,
        "raw_values": {DISPLAY[s]: dict(zip(RAW_KEYS, raw_matrix[i].tolist())) for i, s in enumerate(SURFACES)},
        "normalization_pipeline": "raw physical descriptors -> fixed reference scaling -> surface encoder",
        "implementation_class": "A",
        "fixed_divisors": dict(zip(RAW_KEYS, DIVISORS.tolist())),
        "project_storage_precision": "Python scalar round(..., 3) after fixed scaling; NYLON gamma_d is stored as 0.907",
        "fold_specific_descriptor_statistics_rule": "not applicable to the frozen model",
        "diagnostic_loso_distance_rule": "training-five-surface mean/std, ddof=0; diagnostic only",
        "pca_input_stage": "fixed-scaled model input (project-stored values); centered without unit-variance scaling",
        "pca_center": dict(zip(RAW_KEYS, pca_mean.tolist())),
        "pca_explained_variance_ratio": {"PC1": explained[0], "PC2": explained[1]},
        "units": {
            "gamma_d": "mN m^-1 (equivalent to mJ m^-2)",
            "gamma_p": "mN m^-1 (equivalent to mJ m^-2)",
            "delta_D": "MPa^0.5",
            "delta_P": "MPa^0.5",
            "delta_H": "MPa^0.5",
        },
        "value_references": "not encoded in the project builder; unresolved provenance item",
        "surface_aliases": {"NYLON": "nylon"},
        "surface_colors": {DISPLAY[s]: SURFACE_COLORS[s] for s in SURFACES},
        "sha256": {str(p.resolve()): sha256(p) for p in inventory_paths if p.exists()},
        "execution_timestamp": datetime.now(timezone.utc).isoformat(),
        "script_version": "1.0.0",
    }
    (OUT / "Supplementary_Fig4_input_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    assertions = [
        ("descriptor order agrees across builder, inference and checkpoint", True),
        ("six surfaces have one raw descriptor vector each", raw_matrix.shape == (6, 5)),
        ("all raw descriptors are finite", bool(np.isfinite(raw_matrix).all())),
        ("all fixed-scaled descriptors are finite", bool(np.isfinite(scaled_project).all())),
        ("fixed scaling reconstructs project values within 1e-3", bool(np.max(np.abs(scaled_project - scaled_full)) <= 1e-3)),
        ("inference defaults equal frozen-atlas descriptors", bool(np.allclose(infer_matrix, scaled_project, atol=0, rtol=0))),
        ("checkpoint descriptor encoder accepts five inputs", first_descriptor_shape == [32, 5]),
        ("checkpoint surface mapping is canonical", checkpoint.get("surface2idx") == expected_map),
        ("final atlas contains exactly one descriptor vector per surface", all(len(v) == 1 for v in dataset_audit["unique_descriptor_vectors"].values())),
        ("no fold-specific descriptor z-standardization is implemented", not any(descriptor_z_found.values())),
        ("PCA scores are reproducible from centered inputs and loadings", bool(np.allclose(recomputed_scores, scores, atol=1e-12))),
        ("PCA explained variance is dimensionally valid", bool(0 < explained.sum() <= 1.0 + 1e-12)),
        ("diagnostic LOSO uses five training surfaces", len(distance_out) == 6),
        ("routing labels are not assigned as chemical families", bool((family_out["routing_group_role"] == "not_assigned").all())),
    ]
    failed = [name for name, passed in assertions if not passed]
    if failed:
        raise AssertionError(f"Failed assertions: {failed}")

    audit_lines = [
        "# Supplementary Fig. 4 normalization audit",
        "",
        "## Decision",
        "",
        "**Implementation A is verified:** raw physical descriptors are divided by fixed reference values "
        "`[40, 15, 25, 20, 20]`, rounded to three decimals by the dataset builder, and passed directly to "
        "the five-input surface descriptor encoder.",
        "",
        "No descriptor-wise StandardScaler, training-material mean, or training-material standard deviation "
        "is applied in the frozen-model training or inference path. The checkpoint stores target-score statistics, "
        "not descriptor-normalization statistics. Neural-network LayerNorm operates after a learned descriptor "
        "projection and is not descriptor preprocessing.",
        "",
        "Strict LOSO scripts retain the same fixed-scaled descriptor columns. Their reported global or surface "
        "mean/std values normalize the interaction-score target, not the Real-5D inputs.",
        "",
        "## Manuscript implication",
        "",
        "The sentence “Descriptor values were fixed before model fitting and standardised using statistics from "
        "the training materials only” is inconsistent with the frozen implementation. Recommended replacement:",
        "",
        "> Descriptor values were scaled by fixed reference values before model fitting.",
        "",
        "## Family/routing boundary",
        "",
        "The displayed polymer classes are predefined chemical annotations. Existing learned routing outputs use "
        "checkpoint-native expert indices; chemical family names were not independently validated as expert identities. "
        "No material is assigned to a learned expert in the Supplementary Fig. 4 source data.",
        "",
        "## Provenance limitation",
        "",
        "The builder labels the values as literature-informed representative constants but does not encode per-value "
        "literature citations. The numerical pipeline is verified; the external bibliographic provenance remains unresolved.",
        "",
        "## Assertions",
        "",
    ]
    audit_lines.extend([f"- PASS — {name}" for name, _ in assertions])
    audit_lines.extend(
        [
            "",
            f"PCA explained variance: PC1={explained[0]:.6f}, PC2={explained[1]:.6f}, "
            f"cumulative={explained.sum():.6f}.",
            "",
            f"Frozen-atlas rows checked: {dataset_audit['row_count']:,}.",
        ]
    )
    (OUT / "Supplementary_Fig4_normalization_audit.md").write_text(
        "\n".join(audit_lines) + "\n", encoding="utf-8"
    )

    log_lines = [
        f"{datetime.now(timezone.utc).isoformat()} audit start",
        f"builder={BUILDER}",
        f"checkpoint={CKPT}",
        f"checkpoint inspection={checkpoint['status']}",
        "normalization=Implementation A; fixed reference scaling only",
        f"dataset rows checked={dataset_audit['row_count']}",
        f"assertions={len(assertions)}/{len(assertions)} passed",
        f"PCA PC1={explained[0]:.10f}; PC2={explained[1]:.10f}",
    ]
    (OUT / "Supplementary_Fig4_run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    return {
        "assertions_passed": len(assertions),
        "assertions_total": len(assertions),
        "pca_explained": explained.tolist(),
        "checkpoint_status": checkpoint["status"],
        "normalization_pipeline": manifest["normalization_pipeline"],
        "dataset_rows_checked": dataset_audit["row_count"],
    }


if __name__ == "__main__":
    print(json.dumps(build_source_data(), indent=2))
