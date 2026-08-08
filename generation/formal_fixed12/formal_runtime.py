"""Runtime adapters that load every scientific dependency from frozen Gate-0."""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ.get("PEPTIDE_MD_ROOT", Path(__file__).resolve().parents[2] / "PET_MD_validation_server")).resolve()
GATE0 = ROOT / "01_panel_selection/generation_v2/00_gate0_frozen_formal"
FILES = GATE0 / "manifests/gate0_baseline_files.csv"
_ROWS = {row["artifact_identity"]: row for row in csv.DictReader(FILES.open())}


def frozen(identity: str) -> Path:
    return Path(_ROWS[identity]["frozen_copy_path"])


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_scoring_modules():
    models = load_module("models", frozen("base_models_code_dependency"))
    t18 = load_module("train_sequence_surface_baseline18_moe_surface", frozen("train18_model_code_dependency"))
    t19 = load_module("train_sequence_surface_baseline19_cached_ablation", frozen("train19_model_code"))
    t30 = load_module("train_sequence_surface_baseline30_sc_motif_tail_pooling", frozen("train30_model_code_dependency"))
    t32 = load_module("train_sequence_surface_baseline32_descriptor_aware_scmtp", frozen("train32_model_code"))
    wrapper = load_module("formal_frozen_train32_wrapper", frozen("train32_inference_wrapper"))
    wrapper.get_module_objects = lambda _code_root: (t19, t32)
    return wrapper, t19, t32


def load_scientific_modules():
    reward = load_module("formal_frozen_robust_reward", frozen("robust_reward_code"))
    matching = load_module("formal_frozen_matched_control", frozen("matched_control_code"))
    acceptance = load_module("formal_frozen_candidate_acceptance", frozen("candidate_acceptance_code"))
    return reward, matching, acceptance


def esm_snapshot() -> Path:
    root = GATE0 / "inputs/esm2_t6_8M_UR50D_model/snapshots"
    snapshots = sorted(path for path in root.iterdir() if path.is_dir())
    if len(snapshots) != 1:
        raise RuntimeError(f"Expected one frozen ESM snapshot, found {snapshots}")
    return snapshots[0]


def score_with_checkpoint(
    sequences: list[str], checkpoint_identity: str, cache: Path, *,
    surfaces: list[str] | None = None, batch_size: int = 1024,
    esm_batch_size: int = 256, device: str = "cuda",
) -> pd.DataFrame:
    wrapper, t19, t32 = load_scoring_modules()
    surfaces = surfaces or ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]
    args = SimpleNamespace(
        input="", output="", code_root=str(GATE0 / "inputs"),
        checkpoint=str(frozen(checkpoint_identity)), train32_root="",
        surfaces=",".join(surfaces), expand_surfaces=True, max_len=12,
        strict_sequences=True, batch_size=batch_size, device=device, chem_dim=6,
        esm_model=str(esm_snapshot()), esm_batch_size=esm_batch_size,
        embedding_cache=str(cache), local_files_only=True,
        prediction_transform="auto", global_mean=None, global_std=None,
        apply_checkpoint_affine=True, save_aux=False, report_json="",
    )
    actual_device = torch.device(device if device == "cpu" or torch.cuda.is_available() else "cpu")
    frame = pd.DataFrame([
        {"input_row": input_row, "Sequence": sequence, "surface": surface}
        for input_row, sequence in enumerate(sequences)
        for surface in surfaces
    ])
    model, _ = wrapper.build_train32_model(t32, actual_device)
    payload, report = wrapper.load_checkpoint_into_model(model, frozen(checkpoint_identity), actual_device)
    embeddings = wrapper.build_esm2_embeddings(sequences, args, actual_device)
    scored = wrapper.run_inference(model, payload, frame, embeddings, t19, t32, args, actual_device, report)
    wide = scored.pivot(index="input_row", columns="surface", values="z_pred").reindex(range(len(sequences)))
    result = wide.reset_index(drop=True)
    result.insert(0, "Sequence", sequences)
    result["mean_offtarget_z"] = result[["PE", "PP", "PVC", "NYLON", "PMMA"]].mean(axis=1)
    result["PET_selectivity_gap"] = result.mean_offtarget_z - result.PET
    if not np.isfinite(result.select_dtypes(include=[np.number]).to_numpy()).all():
        raise RuntimeError("Non-finite frozen-scorer output")
    return result


def frozen_manifest() -> dict:
    return json.loads((GATE0 / "manifests/gate0_baseline_manifest.json").read_text())
