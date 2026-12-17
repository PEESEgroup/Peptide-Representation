#!/usr/bin/env python3
"""
Historical ESM-2 t6 search wrapper. For primary predictions use score_frozen.py.

Interface:
    python models/infer_scmtp_candidates.py --input candidates.csv --output scored.csv --checkpoint HEAD.pt --prediction_transform identity

Input CSV columns:
    Sequence
    surface    optional. If absent, use --surfaces or --expand_surfaces.

Output CSV columns:
    Sequence, surface, predicted_score, z_pred, plus optional auxiliary columns.

Notes
-----
This wrapper is designed for Train32 descriptor-aware SC-MTP k1_default models.
It constructs candidate tensors using:
  * ESM-2 t6 sequence embeddings as 320-d cached-sequence features;
  * amino-acid token ids / masks for the Train32 residue-token stream;
  * explicit sequence physicochemical features;
  * Real-5D and chemistry surface descriptors for PE/PP/PET/PVC/NYLON/PMMA.

The script is intentionally defensive: it searches for the Train32 checkpoint,
tries several compatible state-dict loading modes, and writes a JSON loading report.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

import torch


SURFACES = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]
AA_ALPHABET = list("ACDEFGHIKLMNPQRSTVWY")
AA_SET = set(AA_ALPHABET)

REAL5D_DEFAULT = {
    "PE":    [0.893, 0.000, 0.676, 0.040, 0.140],
    "PP":    [0.753, 0.000, 0.720, 0.000, 0.050],
    "PET":   [0.890, 0.600, 0.728, 0.320, 0.330],
    "PVC":   [0.935, 0.187, 0.768, 0.395, 0.170],
    "NYLON": [0.907, 0.653, 0.696, 0.495, 0.730],
    "PMMA":  [0.675, 0.600, 0.744, 0.525, 0.255],
}

CHEM_DEFAULT = {
    "PE":    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "PP":    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "PET":   [1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    "PVC":   [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    "NYLON": [0.0, 0.0, 1.0, 0.0, 1.0, 1.0],
    "PMMA":  [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
}

REAL5D_COLUMNS_DEFAULT = [
    "surface_energy_dispersion_norm",
    "surface_energy_polar_norm",
    "hsp_deltaD_norm",
    "hsp_deltaP_norm",
    "hsp_deltaH_norm",
]

HYDRO = set("AILMFWYV")
AROM = set("FWYH")
POLAR = set("STNQCY")
POS = set("KRH")
NEG = set("DE")
CHARGED = POS | NEG
AA_MASS = {
    "A": 89.09, "C": 121.16, "D": 133.10, "E": 147.13, "F": 165.19,
    "G": 75.07, "H": 155.16, "I": 131.17, "K": 146.19, "L": 131.17,
    "M": 149.21, "N": 132.12, "P": 115.13, "Q": 146.15, "R": 174.20,
    "S": 105.09, "T": 119.12, "V": 117.15, "W": 204.23, "Y": 181.19,
}

# Fallback order for explicit sequence features. Some historical Train19/Train32
# checkpoints use 7 global physicochemical features + 20 amino-acid composition
# features (=27 total). The wrapper now adapts this list to the input dimension
# expected by the loaded checkpoint.
DEFAULT_SEQ_FEATURE_COLUMNS = [
    "seq_len_norm", "hydrophobic_frac", "aromatic_frac", "polar_frac",
    "charged_frac", "pos_frac", "neg_frac", "net_charge_norm",
    "mass_mean_norm", "w_frac", "f_frac", "y_frac", "r_frac", "k_frac",
    "d_frac", "e_frac", "g_frac", "p_frac",
]
AA_COMPOSITION_COLUMNS = [f"{aa.lower()}_frac" for aa in AA_ALPHABET]
CANONICAL_EXTRA_SEQ_COLUMNS = [
    "length_norm", "mass_mean_norm", "w_frac", "f_frac", "y_frac", "r_frac", "k_frac",
    "d_frac", "e_frac", "g_frac", "p_frac", "c_frac", "h_frac", "i_frac", "l_frac",
    "m_frac", "n_frac", "q_frac", "s_frac", "t_frac", "v_frac", "a_frac",
]


def parse_csv_list(s: str) -> List[str]:
    return [x.strip() for x in str(s).split(",") if x.strip()]


def clean_sequence(seq: str, max_len: int, strict: bool = False) -> str:
    s = str(seq).upper().strip()
    if strict and (not s or not set(s) <= AA_SET or (max_len and len(s) > max_len)):
        raise ValueError("Strict mode requires a canonical sequence within --max_len")
    s = "".join(ch for ch in s if ch.isalpha())
    bad = sorted(set(s) - AA_SET)
    if bad and strict:
        raise ValueError(f"Sequence contains non-canonical amino acids {bad}: {seq}")
    s = "".join(ch for ch in s if ch in AA_SET)
    if max_len and len(s) > max_len:
        s = s[:max_len]
    if not s:
        raise ValueError(f"Empty sequence after cleaning: {seq}")
    return s


def frac(seq: str, chars: set) -> float:
    return sum(a in chars for a in seq) / max(len(seq), 1)


def raw_seq_features(seq: str) -> Dict[str, float]:
    L = max(len(seq), 1)
    counts = {aa: seq.count(aa) for aa in AA_ALPHABET}
    mass = sum(AA_MASS.get(a, 0.0) for a in seq) / L
    out = {
        "seq_len_norm": min(L, 64) / 64.0,
        "length_norm": min(L, 64) / 64.0,
        "length": float(L),
        "hydrophobic_frac": frac(seq, HYDRO),
        "aromatic_frac": frac(seq, AROM),
        "polar_frac": frac(seq, POLAR),
        "charged_frac": frac(seq, CHARGED),
        "pos_frac": frac(seq, POS),
        "positive_frac": frac(seq, POS),
        "neg_frac": frac(seq, NEG),
        "negative_frac": frac(seq, NEG),
        "net_charge_norm": (counts["K"] + counts["R"] + 0.1 * counts["H"] - counts["D"] - counts["E"]) / L,
        "mass_mean_norm": mass / 200.0,
        "w_frac": counts["W"] / L,
        "f_frac": counts["F"] / L,
        "y_frac": counts["Y"] / L,
        "r_frac": counts["R"] / L,
        "k_frac": counts["K"] / L,
        "d_frac": counts["D"] / L,
        "e_frac": counts["E"] / L,
        "g_frac": counts["G"] / L,
        "p_frac": counts["P"] / L,
        "c_frac": counts["C"] / L,
        "h_frac": counts["H"] / L,
        "i_frac": counts["I"] / L,
        "l_frac": counts["L"] / L,
        "m_frac": counts["M"] / L,
        "n_frac": counts["N"] / L,
        "q_frac": counts["Q"] / L,
        "s_frac": counts["S"] / L,
        "t_frac": counts["T"] / L,
        "v_frac": counts["V"] / L,
        "a_frac": counts["A"] / L,
    }
    return out


def seq_feature_value(feats: Dict[str, float], col: str) -> float:
    """Robust feature lookup for historical Train19/Train32 feature names.

    Old training code variants used slightly different names, e.g.
    hydrophobic_fraction vs hydrophobic_frac, A_frac vs a_frac, or simply A.
    This resolver makes inference robust to those aliases.
    """
    if col in feats:
        return float(feats[col])
    c = str(col).strip()
    lc = c.lower()
    if lc in feats:
        return float(feats[lc])

    aliases = {
        "hydrophobic_fraction": "hydrophobic_frac",
        "aromatic_fraction": "aromatic_frac",
        "polar_fraction": "polar_frac",
        "charged_fraction": "charged_frac",
        "positive_fraction": "pos_frac",
        "negative_fraction": "neg_frac",
        "net_charge": "net_charge_norm",
        "length": "length_norm",
        "len_norm": "seq_len_norm",
        "seq_length_norm": "seq_len_norm",
        "molecular_weight_norm": "mass_mean_norm",
        "mw_norm": "mass_mean_norm",
    }
    if lc in aliases and aliases[lc] in feats:
        return float(feats[aliases[lc]])

    # Amino-acid composition aliases: A, a, A_frac, aa_A_frac, frac_A, etc.
    token = lc.replace("aa_", "").replace("frac_", "").replace("_frac", "")
    if len(token) == 1 and token.upper() in AA_SET:
        return float(feats.get(f"{token.lower()}_frac", 0.0))

    return 0.0


def build_seq_feature_matrix(sequences: List[str], columns: List[str]) -> np.ndarray:
    rows = []
    for seq in sequences:
        feats = raw_seq_features(seq)
        rows.append([seq_feature_value(feats, c) for c in columns])
    return np.asarray(rows, dtype=np.float32)


def infer_expected_seq_feature_dim(model) -> Optional[int]:
    """Infer input dimension expected by the model's seq_feature_encoder."""
    for name, module in model.named_modules():
        if "seq_feature_encoder" in name and isinstance(module, torch.nn.Linear):
            return int(module.in_features)
    # Fallback: some wrappers may expose seq_feature_encoder directly.
    enc = getattr(model, "seq_feature_encoder", None)
    if enc is not None:
        for module in enc.modules():
            if isinstance(module, torch.nn.Linear):
                return int(module.in_features)
    return None


def adapt_seq_feature_columns(seq_cols: List[str], expected_dim: Optional[int]) -> List[str]:
    """Adapt feature column list to checkpoint input dimension.

    The observed failure mode was seq_feats shape [B,7] while the checkpoint
    expected [B,27]. In historical runs this usually means the exposed
    SEQUENCE_FEATURE_COLUMNS contained only 7 global features, while the
    trained model additionally used 20 amino-acid composition features.
    """
    cols = list(seq_cols)
    if expected_dim is None:
        return cols
    expected_dim = int(expected_dim)

    if len(cols) == expected_dim:
        return cols

    # Append AA composition first because many Train19/Train32 checkpoints use
    # 7 global features + 20 AA fractions = 27.
    if len(cols) < expected_dim:
        for c in AA_COMPOSITION_COLUMNS:
            if c not in cols:
                cols.append(c)
                if len(cols) == expected_dim:
                    return cols

    if len(cols) < expected_dim:
        for c in CANONICAL_EXTRA_SEQ_COLUMNS + DEFAULT_SEQ_FEATURE_COLUMNS:
            if c not in cols:
                cols.append(c)
                if len(cols) == expected_dim:
                    return cols

    if len(cols) < expected_dim:
        # Last-resort zero columns, explicit and reproducible.
        while len(cols) < expected_dim:
            cols.append(f"zero_pad_{len(cols)}")

    if len(cols) > expected_dim:
        cols = cols[:expected_dim]

    return cols


def get_module_objects(code_root: Path):
    # Preserve the older call signature without importing arbitrary code from a run directory.
    if __package__:
        from . import scmtp_features as t19
        from . import train_descriptor_aware_scmtp as t32
    else:
        import scmtp_features as t19
        import train_descriptor_aware_scmtp as t32
    return t19, t32


def get_surface_maps(t19, t32):
    if hasattr(t19, "base") and hasattr(t19.base, "SURFACE2IDX"):
        surface2idx = dict(t19.base.SURFACE2IDX)
    else:
        surface2idx = {s: i for i, s in enumerate(SURFACES)}

    idx2surface = {idx: surf for surf, idx in surface2idx.items()}

    family2idx = None
    for obj in [getattr(t19, "base", None), t19, t32]:
        if obj is None:
            continue
        for name in ["SURFACE_FAMILY2IDX", "FAMILY2IDX", "SURFACE_EXPERT2IDX"]:
            if hasattr(obj, name):
                maybe = getattr(obj, name)
                if isinstance(maybe, dict):
                    family2idx = dict(maybe)
                    break
        if family2idx is not None:
            break

    def family_idx(surface: str) -> int:
        s = surface.upper()
        if family2idx is None:
            # Conservative fallback. Train32 uses descriptors; family embedding is usually auxiliary.
            return 0
        candidates = [
            s,
            "polyolefin" if s in ["PE", "PP"] else None,
            "ester" if s in ["PET", "PMMA"] else None,
            "halogenated" if s == "PVC" else None,
            "amide" if s == "NYLON" else None,
            "synthetic_polymer",
        ]
        for c in candidates:
            if c is not None and c in family2idx:
                return int(family2idx[c])
        return 0

    return surface2idx, idx2surface, family_idx


def get_feature_columns(t19, t32) -> Tuple[List[str], List[str]]:
    # Surface features should match Train19/Train32 base columns when available.
    if hasattr(t19, "base") and hasattr(t19.base, "SURFACE_FEATURE_COLUMNS"):
        surface_cols = list(t19.base.SURFACE_FEATURE_COLUMNS)
    else:
        surface_cols = REAL5D_COLUMNS_DEFAULT

    seq_cols = None
    for obj in [getattr(t19, "base", None), t19, t32]:
        if obj is None:
            continue
        for name in ["SEQUENCE_FEATURE_COLUMNS", "SEQ_FEATURE_COLUMNS", "SEQUENCE_PHYSICOCHEM_COLUMNS"]:
            if hasattr(obj, name):
                maybe = list(getattr(obj, name))
                if len(maybe) > 0:
                    seq_cols = maybe
                    break
        if seq_cols is not None:
            break
    if seq_cols is None:
        seq_cols = DEFAULT_SEQ_FEATURE_COLUMNS
    return surface_cols, seq_cols


def build_token_ids(sequences: List[str], aa2idx: Dict[str, int], max_len: int) -> Tuple[np.ndarray, np.ndarray]:
    ids = np.zeros((len(sequences), max_len), dtype=np.int64)
    mask = np.zeros((len(sequences), max_len), dtype=np.float32)
    unk = int(aa2idx.get("X", 0))
    for i, seq in enumerate(sequences):
        ss = seq[:max_len]
        for j, aa in enumerate(ss):
            ids[i, j] = int(aa2idx.get(aa, unk))
            mask[i, j] = 1.0
    return ids, mask


def get_aa2idx(t19, t32) -> Dict[str, int]:
    for obj in [getattr(t19, "base", None), t19, t32]:
        if obj is None:
            continue
        for name in ["AA2IDX", "AA_TO_IDX", "AMINO_ACID_TO_IDX"]:
            if hasattr(obj, name):
                m = getattr(obj, name)
                if isinstance(m, dict) and all(aa in m for aa in "ACD"):
                    return {str(k): int(v) for k, v in m.items()}
    # Padding = 0, amino acids = 1..20.
    return {aa: i + 1 for i, aa in enumerate(AA_ALPHABET)}


def find_train32_checkpoint(args, code_root: Path) -> Optional[Path]:
    if args.checkpoint:
        p = Path(args.checkpoint).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"--checkpoint does not exist: {p}")
        return p

    roots = []
    if args.train32_root:
        roots.append(Path(args.train32_root).expanduser())
    roots.extend([
        code_root / "seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp",
        Path.cwd() / "seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp",
        code_root,
    ])

    patterns = [
        "**/k1_default/**/*calibrated*.pt",
        "**/k1_default/**/*best*.pt",
        "**/k1_default/**/*.pt",
        "**/*train32*calibrated*.pt",
        "**/*train32*best*.pt",
        "**/best_train32_model*.pt",
        "**/*.pt",
    ]
    for root in roots:
        if not root.exists():
            continue
        for pat in patterns:
            hits = sorted(root.glob(pat), key=lambda p: ("calibrated" not in p.name.lower(), "best" not in p.name.lower(), len(str(p))))
            if hits:
                return hits[0].resolve()
    return None


def build_train32_model(t32, device: torch.device):
    if not hasattr(t32, "Train32Config") or not hasattr(t32, "Train32SCMTPModel"):
        raise RuntimeError("Expected Train32Config and Train32SCMTPModel in train_descriptor_aware_scmtp.py")

    cfg = t32.Train32Config(
        name="train32_k1_default_inference",
        description="Inference-compatible k=1 surface-conditioned motif-tail pooling model.",
        use_multik_gating=False,
        motif_kernels=(1,),
        use_low_tail_branch=True,
        use_high_tail_branch=True,
        use_gated_global_residual=True,
        use_global_context_in_motif_bank=False,
        descriptor_only_main_prob=1.0,
        descriptor_only_aux_weight=0.0,
        descriptor_consistency_weight=0.0,
        descriptor_noise_std=0.0,
        surface_id_dropout=1.0,
    )
    model = t32.Train32SCMTPModel(cfg).to(device)
    return model, cfg


def _extract_state_dict(payload):
    if isinstance(payload, dict):
        for key in ["model", "state_dict", "model_state_dict"]:
            if key in payload and isinstance(payload[key], dict):
                return payload[key]
        # Maybe payload itself is a state dict.
        if all(torch.is_tensor(v) for v in payload.values()):
            return payload
    raise ValueError("Unsupported checkpoint format; cannot find model/state_dict.")


def _matching_state(model, state):
    model_state = model.state_dict()
    out = {}
    for k, v in state.items():
        if k in model_state and torch.is_tensor(v) and tuple(v.shape) == tuple(model_state[k].shape):
            out[k] = v
    return out


def load_checkpoint_into_model(model, ckpt_path: Path, device: torch.device) -> Tuple[dict, dict]:
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    state = _extract_state_dict(payload)

    candidates = []
    candidates.append(("as_is", state))

    # Train34-style checkpoints may store core.* keys. Strip core. for Train32 model.
    if any(str(k).startswith("core.") for k in state):
        candidates.append(("strip_core", {str(k)[5:]: v for k, v in state.items() if str(k).startswith("core.")}))

    # DataParallel / module prefix.
    if any(str(k).startswith("module.") for k in state):
        candidates.append(("strip_module", {str(k)[7:]: v for k, v in state.items() if str(k).startswith("module.")}))

    best = None
    for name, cand in candidates:
        matching = _matching_state(model, cand)
        if best is None or len(matching) > len(best[1]):
            best = (name, matching)

    if best is None or len(best[1]) == 0:
        raise RuntimeError("No checkpoint tensors match Train32 model shapes. Check cfg/checkpoint compatibility.")

    mode, matching = best
    model.load_state_dict(matching, strict=True)

    report = {
        "checkpoint": str(ckpt_path),
        "load_mode": mode,
        "n_loaded_tensors": len(matching),
        "n_model_tensors": len(model.state_dict()),
        "global_stats": payload.get("global_stats", None) if isinstance(payload, dict) else None,
        "raw_affine_calibration": payload.get("raw_affine_calibration", None) if isinstance(payload, dict) else None,
        "keys_sample": sorted(list(matching.keys()))[:50],
    }
    return payload if isinstance(payload, dict) else {}, report


@torch.no_grad()
def build_esm2_embeddings(sequences: List[str], args, device: torch.device) -> Dict[str, np.ndarray]:
    unique = sorted(set(sequences))
    cache_path = Path(args.embedding_cache).expanduser() if args.embedding_cache else None

    # Load existing cache if possible.
    cache = {}
    if cache_path and cache_path.exists():
        loaded = torch.load(cache_path, map_location="cpu", weights_only=True)
        if not isinstance(loaded, dict) or loaded.get("esm_model") != args.esm_model:
            raise ValueError("Cache model mismatch. Use a fresh cache for this ESM-2 model.")
        for seq, arr in loaded["embeddings"].items():
            cache[str(seq)] = np.asarray(arr, dtype=np.float32)

    missing = [s for s in unique if s not in cache]
    if missing:
        from transformers import AutoTokenizer, EsmModel
        print(f"[ESM-2] Computing embeddings for {len(missing)} new sequences using {args.esm_model}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(args.esm_model, local_files_only=args.local_files_only)
        model = EsmModel.from_pretrained(args.esm_model, local_files_only=args.local_files_only)
        model.eval().to(device)

        batch_size = int(args.esm_batch_size)
        for start in range(0, len(missing), batch_size):
            batch_seqs = missing[start:start + batch_size]
            enc = tokenizer(batch_seqs, return_tensors="pt", padding=True, truncation=True, max_length=args.max_len + 2)
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc).last_hidden_state
            arr = out.detach().cpu().float().numpy()
            attn = enc["attention_mask"].detach().cpu().numpy()

            for i, seq in enumerate(batch_seqs):
                L = min(len(seq), args.max_len)
                # ESM tokenization has BOS at position 0. Residues start at 1.
                resid = arr[i, 1:1 + L, :]
                if resid.shape[0] == 0:
                    # Fallback to attention mask excluding BOS/EOS/PAD.
                    valid = np.where(attn[i] > 0)[0]
                    valid = valid[(valid != 0)]
                    if len(valid) > 0:
                        resid = arr[i, valid, :]
                emb = resid.mean(axis=0).astype(np.float32)
                cache[seq] = emb

        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tensors = {s: torch.as_tensor(x) for s, x in cache.items()}
            torch.save({"embeddings": tensors, "esm_model": args.esm_model}, cache_path)
            print(f"[ESM-2] Saved embedding cache: {cache_path}", flush=True)

    return cache


def build_input_table(args) -> pd.DataFrame:
    df = pd.read_csv(args.input, keep_default_na=False)
    if "Sequence" not in df.columns:
        raise ValueError("Input CSV must contain a Sequence column.")
    df = df.copy()
    df["Sequence"] = [clean_sequence(x, args.max_len, strict=args.strict_sequences) for x in df["Sequence"]]

    if args.expand_surfaces or "surface" not in df.columns:
        surfaces = parse_csv_list(args.surfaces)
        rows = []
        for _, r in df.iterrows():
            for s in surfaces:
                rr = r.to_dict()
                rr["surface"] = s.upper()
                rows.append(rr)
        df = pd.DataFrame(rows)
    else:
        df["surface"] = df["surface"].astype(str).str.upper().str.strip()

    if args.strict_sequences and not df["surface"].isin(SURFACES).all():
        raise ValueError(f"Unknown surface. Expected one of {SURFACES}")
    df = df[df["surface"].isin(SURFACES)].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"No rows left after filtering to surfaces: {SURFACES}")
    return df


def make_surface_matrices(df: pd.DataFrame, surface_cols: List[str], chem_dim: int) -> Tuple[np.ndarray, np.ndarray]:
    feat_rows = []
    chem_rows = []
    for _, row in df.iterrows():
        s = str(row["surface"]).upper()
        defaults = REAL5D_DEFAULT[s]
        feat_map = dict(zip(REAL5D_COLUMNS_DEFAULT, defaults))
        vals = []
        for j, c in enumerate(surface_cols):
            if c in row.index and pd.notna(row[c]):
                vals.append(float(row[c]))
            elif c in feat_map:
                vals.append(float(feat_map[c]))
            elif j < len(defaults):
                vals.append(float(defaults[j]))
            else:
                vals.append(0.0)
        chem = list(CHEM_DEFAULT[s])
        if chem_dim < len(chem):
            chem = chem[:chem_dim]
        elif chem_dim > len(chem):
            chem = chem + [0.0] * (chem_dim - len(chem))
        feat_rows.append(vals)
        chem_rows.append(chem)
    return np.asarray(feat_rows, dtype=np.float32), np.asarray(chem_rows, dtype=np.float32)


def transform_predictions(z: np.ndarray, payload: dict, args) -> np.ndarray:
    # In most Train32-compatible setups, the core outputs normalized score z_pred.
    mode = args.prediction_transform
    global_stats = payload.get("global_stats") if isinstance(payload, dict) else None
    if global_stats is None and args.global_mean is not None and args.global_std is not None:
        global_stats = {"mean": float(args.global_mean), "std": float(args.global_std)}

    if mode == "identity":
        pred = z.copy()
    elif mode in ["global", "auto"]:
        if global_stats is not None and "mean" in global_stats and "std" in global_stats:
            pred = float(global_stats["mean"]) + float(global_stats["std"]) * z
        elif mode == "global":
            raise RuntimeError("--prediction_transform global requested, but no global_stats found. Pass --global_mean and --global_std.")
        else:
            warnings.warn("No global_stats found; using z_pred as predicted_score. For raw scores, pass --global_mean/--global_std.")
            pred = z.copy()
    else:
        raise ValueError(mode)

    # Optional raw affine calibration from checkpoint, if available.
    if args.apply_checkpoint_affine and isinstance(payload, dict):
        aff = payload.get("raw_affine_calibration")
        if isinstance(aff, dict):
            a = float(aff.get("a", aff.get("slope", 1.0)))
            b = float(aff.get("b", aff.get("intercept", 0.0)))
            pred = a * pred + b
    return pred.astype(np.float32)


@torch.no_grad()
def run_inference(model, payload, df: pd.DataFrame, embedding_cache: Dict[str, np.ndarray], t19, t32, args, device: torch.device, report: dict) -> pd.DataFrame:
    model.eval()
    surface2idx, _, family_idx_fn = get_surface_maps(t19, t32)
    surface_cols, seq_cols_raw = get_feature_columns(t19, t32)
    expected_seq_dim = infer_expected_seq_feature_dim(model)
    seq_cols = adapt_seq_feature_columns(seq_cols_raw, expected_seq_dim)
    if expected_seq_dim is not None and len(seq_cols_raw) != len(seq_cols):
        print(
            f"[Train32 infer] adapted sequence features: exposed={len(seq_cols_raw)} -> expected={len(seq_cols)}",
            flush=True,
        )
    aa2idx = get_aa2idx(t19, t32)

    # Prepare invariant arrays.
    seqs = df["Sequence"].astype(str).tolist()
    h_all = np.stack([embedding_cache[s] for s in seqs]).astype(np.float32)
    token_ids_np, token_mask_np = build_token_ids(seqs, aa2idx, args.max_len)
    seq_feats_np = build_seq_feature_matrix(seqs, seq_cols)
    report["seq_feature_columns_used"] = list(seq_cols)
    report["seq_feature_dim_used"] = int(seq_feats_np.shape[1])
    report["seq_feature_dim_expected"] = int(expected_seq_dim) if expected_seq_dim is not None else None
    report["surface_feature_columns_used"] = list(surface_cols)
    surface_feats_np, chem_feats_np = make_surface_matrices(df, surface_cols, chem_dim=args.chem_dim)
    surface_idx_np = np.asarray([surface2idx.get(str(s).upper(), SURFACES.index(str(s).upper())) for s in df["surface"]], dtype=np.int64)
    family_idx_np = np.asarray([family_idx_fn(str(s).upper()) for s in df["surface"]], dtype=np.int64)

    n = len(df)
    z_chunks, aux_rows = [], []
    bs = int(args.batch_size)

    for start in range(0, n, bs):
        end = min(start + bs, n)
        sl = slice(start, end)
        h_seq = torch.from_numpy(h_all[sl]).to(device)
        token_ids = torch.from_numpy(token_ids_np[sl]).to(device)
        token_mask = torch.from_numpy(token_mask_np[sl]).to(device)
        seq_feats = torch.from_numpy(seq_feats_np[sl]).to(device)
        surface_idx = torch.from_numpy(surface_idx_np[sl]).to(device)
        surface_family_idx = torch.from_numpy(family_idx_np[sl]).to(device)
        surface_feats = torch.from_numpy(surface_feats_np[sl]).to(device)
        surface_chem_feats = torch.from_numpy(chem_feats_np[sl]).to(device)

        out = model(
            h_seq,
            token_ids,
            token_mask,
            seq_feats,
            surface_idx,
            surface_family_idx,
            surface_feats,
            surface_chem_feats,
            disable_surface_id=True,
            return_aux=True,
        )
        if isinstance(out, tuple):
            z_pred = out[0]
            aux = out[1] if len(out) > 1 and isinstance(out[1], dict) else {}
        else:
            z_pred = out
            aux = {}

        z_np = z_pred.detach().cpu().float().numpy().reshape(-1)
        z_chunks.append(z_np)

        if args.save_aux:
            for i in range(end - start):
                row = {}
                for k, v in aux.items():
                    if torch.is_tensor(v):
                        vv = v.detach().cpu()
                        if vv.dim() >= 1 and vv.shape[0] == (end - start):
                            item = vv[i]
                            if item.numel() == 1:
                                row[f"aux_{k}"] = float(item.reshape(-1)[0])
                            elif item.numel() <= 8:
                                for j, val in enumerate(item.reshape(-1).tolist()):
                                    row[f"aux_{k}_{j}"] = float(val)
                    elif isinstance(v, (float, int)):
                        row[f"aux_{k}"] = float(v)
                aux_rows.append(row)

    z = np.concatenate(z_chunks, axis=0).astype(np.float32)
    pred = transform_predictions(z, payload, args)

    out_df = df.copy()
    out_df["z_pred"] = z
    out_df["predicted_score"] = pred

    if args.save_aux and len(aux_rows) == len(out_df):
        aux_df = pd.DataFrame(aux_rows)
        out_df = pd.concat([out_df.reset_index(drop=True), aux_df.reset_index(drop=True)], axis=1)

    out_df["scorer"] = "Train32_k1_default_search_wrapper"
    out_df["lower_score_is_better"] = True
    out_df.attrs["report"] = report
    return out_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Input CSV with Sequence and optional surface columns.")
    ap.add_argument("--output", required=True, help="Output scored CSV.")
    ap.add_argument("--code_root", default=".", help="Root for checkpoint discovery only.")
    ap.add_argument("--checkpoint", default="", help="Path to Train32 k1_default checkpoint. If omitted, search common locations.")
    ap.add_argument("--train32_root", default="", help="Optional root directory for Train32 runs.")
    ap.add_argument("--surfaces", default=",".join(SURFACES), help="Surfaces used when expanding input rows.")
    ap.add_argument("--expand_surfaces", action="store_true", help="Ignore input surface and score each sequence on --surfaces.")
    ap.add_argument("--max_len", type=int, default=32)
    ap.add_argument("--strict_sequences", action="store_true")
    ap.add_argument("--batch_size", type=int, default=2048)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chem_dim", type=int, default=6)
    ap.add_argument("--esm_model", default="facebook/esm2_t6_8M_UR50D")
    ap.add_argument("--esm_batch_size", type=int, default=64)
    ap.add_argument("--embedding_cache", default="", help="Optional .pt cache for ESM embeddings.")
    ap.add_argument("--local_files_only", action="store_true")
    ap.add_argument("--prediction_transform", choices=["auto", "global", "identity"], default="identity")
    ap.add_argument("--global_mean", type=float, default=None)
    ap.add_argument("--global_std", type=float, default=None)
    ap.add_argument("--apply_checkpoint_affine", action="store_true")
    ap.add_argument("--save_aux", action="store_true")
    ap.add_argument("--report_json", default="")
    args = ap.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    code_root = Path(args.code_root).expanduser().resolve()
    t19, t32 = get_module_objects(code_root)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    print(f"[Train32 infer] device={device}", flush=True)

    ckpt_path = find_train32_checkpoint(args, code_root)
    if ckpt_path is None:
        raise FileNotFoundError(
            "Could not locate Train32 checkpoint. Pass --checkpoint /path/to/best_train32_model.pt "
            "or --train32_root /path/to/seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp."
        )
    print(f"[Train32 infer] checkpoint={ckpt_path}", flush=True)

    df = build_input_table(args)
    print(f"[Train32 infer] candidates rows={len(df):,}; unique sequences={df['Sequence'].nunique():,}", flush=True)

    model, cfg = build_train32_model(t32, device)
    payload, load_report = load_checkpoint_into_model(model, ckpt_path, device)
    print(f"[Train32 infer] loaded tensors={load_report['n_loaded_tensors']}/{load_report['n_model_tensors']} mode={load_report['load_mode']}", flush=True)

    embedding_cache = build_esm2_embeddings(df["Sequence"].astype(str).tolist(), args, device)
    out_df = run_inference(model, payload, df, embedding_cache, t19, t32, args, device, load_report)

    # Stable ordering: strongest score first per surface if lower score is better.
    out_df = out_df.sort_values(["surface", "predicted_score"], ascending=[True, True]).reset_index(drop=True)
    out_df.to_csv(output_path, index=False)
    print(f"[Train32 infer] wrote: {output_path}", flush=True)

    report = dict(load_report)
    report.update({
        "input": str(input_path),
        "output": str(output_path),
        "n_rows": int(len(out_df)),
        "n_unique_sequences": int(out_df["Sequence"].nunique()),
        "prediction_transform": args.prediction_transform,
        "z_pred_scale": "uncalibrated normalised search score",
        "apply_checkpoint_affine": args.apply_checkpoint_affine,
        "token_ids": get_aa2idx(t19, t32),
        "family_ids": {s: get_surface_maps(t19, t32)[2](s) for s in SURFACES},
        "esm_model": args.esm_model,
        "max_len": args.max_len,
        "code_root": str(code_root),
    })
    report_path = Path(args.report_json).expanduser().resolve() if args.report_json else output_path.with_suffix(".report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[Train32 infer] report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
