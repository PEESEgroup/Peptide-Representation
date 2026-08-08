from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figure2_revision"
LOGS = OUT / "logs"
os.environ.setdefault("MPLCONFIGDIR", str(LOGS))

from models import modifyESM2
import train_sequence_surface_baseline17_v2_cached_stronger as t17
import train_sequence_surface_baseline19_cached_ablation as t19
import train_sequence_surface_baseline30_sc_motif_tail_pooling as t30
import train_sequence_surface_baseline32_descriptor_aware_scmtp as t32


AA = tuple("ACDEFGHIKLMNPQRSTVWY")
AA_SET = set(AA)
SURFACES = ("PE", "PP", "PET", "PVC", "NYLON", "PMMA")


@dataclass(frozen=True)
class LocalInferenceConfig:
    encoder_batch_size: int = 384
    scorer_batch_size: int = 2048
    device: str = "cuda"
    seed: int = 20260723


class LocalSCMTPScorer:
    """Unified RTX-2060 inference path for wild type, mutants and aux evidence."""

    def __init__(self, config: LocalInferenceConfig = LocalInferenceConfig()):
        self.config = config
        if config.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        self.device = torch.device(config.device)
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(config.seed)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False

        stage1_path = (
            ROOT / "seq2surface_runs_transf_6suf_real5d_train17_v2_cached_stronger"
            / "stage1_best_adapter.pt"
        )
        model_path = (
            ROOT / "seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp"
            / "k1_default" / "best_train32_model_calibrated.pt"
        )
        self.stage1_path = stage1_path
        self.model_path = model_path
        stage1 = torch.load(stage1_path, map_location="cpu", weights_only=False)
        payload = torch.load(model_path, map_location="cpu", weights_only=False)
        self.payload = payload

        self.seq_encoder = modifyESM2().to(self.device)
        self.seq_adapter = t17.SequenceAdapter().to(self.device)
        self.seq_encoder.load_state_dict(stage1["seq_encoder"], strict=True)
        self.seq_adapter.load_state_dict(stage1["seq_adapter"], strict=True)
        self.seq_encoder.eval()
        self.seq_adapter.eval()

        cfg = t32.Train32Config(**payload["variant_config"])
        self.model = t32.Train32SCMTPModel(cfg).to(self.device)
        self.model.load_state_dict(payload["model"], strict=True)
        self.model.eval()
        self.surface_stats = payload["surface_target_stats"]
        self.calibration = payload["surface_affine_calibration"]
        self.descriptor_cols = list(t19.base.SURFACE_FEATURE_COLUMNS)
        self.surface_descriptors = self._load_surface_descriptors()

    def _load_surface_descriptors(self) -> dict[str, np.ndarray]:
        path = ROOT / "sequence_surface_dataset_real5d_6surface.csv"
        data = pd.read_csv(path, usecols=["surface"] + self.descriptor_cols)
        data["surface"] = data["surface"].astype(str).str.upper()
        result = {}
        for surface in SURFACES:
            values = data.loc[data["surface"] == surface, self.descriptor_cols].drop_duplicates()
            if len(values) != 1:
                raise RuntimeError(
                    f"Surface {surface} has {len(values)} distinct descriptor rows; "
                    "a unique descriptor vector is required."
                )
            result[surface] = values.iloc[0].to_numpy(np.float32)
        return result

    @staticmethod
    def validate_sequences(sequences: Iterable[str]) -> list[str]:
        seqs = [str(seq).strip().upper() for seq in sequences]
        bad = [seq for seq in seqs if not seq or not set(seq) <= AA_SET]
        if bad:
            raise ValueError(f"Invalid sequences: {bad[:5]}")
        return seqs

    @torch.inference_mode()
    def encode(self, sequences: Iterable[str]) -> dict[str, np.ndarray]:
        seqs = list(dict.fromkeys(self.validate_sequences(sequences)))
        by_length: dict[int, list[str]] = {}
        for seq in seqs:
            by_length.setdefault(len(seq), []).append(seq)
        encoded: dict[str, np.ndarray] = {}
        for length in sorted(by_length):
            group = by_length[length]
            for start in range(0, len(group), self.config.encoder_batch_size):
                batch = group[start:start + self.config.encoder_batch_size]
                ids = torch.tensor(
                    [[t17.TOK2IDX[aa] for aa in seq] for seq in batch],
                    dtype=torch.long,
                    device=self.device,
                )
                onehot = F.one_hot(ids, num_classes=20).float()
                emb = self.seq_adapter(self.seq_encoder(onehot))
                arr = emb.detach().cpu().numpy().astype(np.float32)
                encoded.update({seq: arr[i] for i, seq in enumerate(batch)})
        return encoded

    def make_frame(self, sequences: Iterable[str], surfaces: Iterable[str]) -> pd.DataFrame:
        seqs = self.validate_sequences(sequences)
        surfs = [str(s).strip().upper() for s in surfaces]
        if len(seqs) != len(surfs):
            raise ValueError("sequences and surfaces must have equal length")
        if any(s not in SURFACES for s in surfs):
            raise ValueError("Unknown surface")
        rows = []
        for seq, surface in zip(seqs, surfs):
            row = {"Sequence": seq, "surface": surface}
            row.update(dict(zip(self.descriptor_cols, self.surface_descriptors[surface])))
            rows.append(row)
        return pd.DataFrame(rows)

    @torch.inference_mode()
    def score(
        self,
        frame: pd.DataFrame,
        embeddings: dict[str, np.ndarray],
        return_evidence: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        required = {"Sequence", "surface", *self.descriptor_cols}
        if not required <= set(frame.columns):
            raise ValueError(f"Missing frame columns: {sorted(required - set(frame.columns))}")
        df = frame.reset_index(drop=True).copy()
        seqs = self.validate_sequences(df["Sequence"])
        if any(seq not in embeddings for seq in seqs):
            raise KeyError("At least one sequence lacks a local embedding.")

        score_parts = []
        evidence_parts = []
        bs = self.config.scorer_batch_size
        for start in range(0, len(df), bs):
            end = min(start + bs, len(df))
            sub = df.iloc[start:end]
            batch_seqs = seqs[start:end]
            h_seq = torch.from_numpy(np.stack([embeddings[s] for s in batch_seqs])).to(self.device)
            token_data = [t30.tokenize_sequence(s, max_len=t32.MAX_SEQ_LEN) for s in batch_seqs]
            token_ids = torch.from_numpy(np.stack([x[0] for x in token_data])).long().to(self.device)
            token_mask = torch.from_numpy(np.stack([x[1] for x in token_data])).float().to(self.device)
            seq_feats = torch.from_numpy(
                np.stack([t19.compute_extended_sequence_features(s) for s in batch_seqs])
            ).float().to(self.device)
            surface_names = sub["surface"].astype(str).str.upper().tolist()
            surface_idx = torch.tensor(
                [t19.base.SURFACE2IDX[s] for s in surface_names],
                dtype=torch.long, device=self.device,
            )
            family_idx = torch.tensor(
                [t19.base.SURFACE_FAMILY2IDX[t19.base.SURFACE_TO_FAMILY[s]] for s in surface_names],
                dtype=torch.long, device=self.device,
            )
            surface_feats = torch.from_numpy(
                sub[self.descriptor_cols].to_numpy(np.float32)
            ).to(self.device)
            chem_feats = torch.from_numpy(
                np.stack([
                    np.asarray(t19.base.SURFACE_CHEMISTRY_FEATURES[s], np.float32)
                    for s in surface_names
                ])
            ).to(self.device)
            output = self.model(
                h_seq, token_ids, token_mask, seq_feats, surface_idx, family_idx,
                surface_feats, chem_feats, disable_surface_id=False,
                return_aux=return_evidence,
            )
            if return_evidence:
                pred_norm, aux = output
            else:
                pred_norm, aux = output, None
            z = pred_norm.detach().cpu().numpy().astype(np.float32)
            sidx = surface_idx.detach().cpu().numpy()
            z_cal = t32.apply_calibration(z, sidx, self.calibration)
            raw = t32.denorm_predictions(z_cal, sidx, self.surface_stats)
            score_parts.append(pd.DataFrame({
                "row_id": np.arange(start, end),
                "predicted_score_norm_local": z_cal,
                "predicted_score_local": raw,
            }))
            if return_evidence:
                base = aux["base_attn"].detach().cpu().numpy().astype(np.float32).mean(axis=1)
                for local_i, (seq, surface) in enumerate(zip(batch_seqs, surface_names)):
                    for pos, residue in enumerate(seq, start=1):
                        evidence_parts.append({
                            "row_id": start + local_i,
                            "Sequence": seq,
                            "surface": surface,
                            "position": pos,
                            "residue": residue,
                            "pooling_evidence": float(base[local_i, pos - 1]),
                        })
        scores = pd.concat(score_parts, ignore_index=True)
        evidence = pd.DataFrame(evidence_parts) if return_evidence else None
        return scores, evidence

    def environment_record(self) -> dict:
        return {
            "device": str(self.device),
            "gpu": torch.cuda.get_device_name(0) if self.device.type == "cuda" else None,
            "torch": torch.__version__,
            "stage1_checkpoint": str(self.stage1_path.resolve()),
            "scmtp_checkpoint": str(self.model_path.resolve()),
            "surface_id_disabled": False,
            "pooling_evidence": "mean base_attn across four gated queries",
            "prediction_calibration": "saved validation-only surface affine calibration",
        }


def write_environment_record(scorer: LocalSCMTPScorer) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / "local_rtx2060_inference_environment.json").write_text(
        json.dumps(scorer.environment_record(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
