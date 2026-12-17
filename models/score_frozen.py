"""Calibrated primary predictions for 12-residue peptides in the source alphabet."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

if __package__:
    from . import train_descriptor_aware_scmtp as head
    from .infer_scmtp_candidates import REAL5D_DEFAULT
else:
    import train_descriptor_aware_scmtp as head
    from infer_scmtp_candidates import REAL5D_DEFAULT

base = head.t19.base
ENCODER_SHA256 = "73a37a6d39da911abc66a70346ad9712800bd6f7f923145746af1846e5328f92"
HEAD_SHA256 = "a52652f1f08c69a619d4b1fa74c93d1fdeefe5e9245b2e9bf89002c217ad3d93"


class GlobalEncoder(nn.Module):
    """Task-trained Train17 encoder with a residual adapter."""
    def __init__(self):
        super().__init__()
        from esm.modules import TransformerLayer, ESM1bLayerNorm

        self.embed_tokens = nn.Embedding(20, 320)
        self.layers = nn.ModuleList(
            TransformerLayer(320, 1280, 20, add_bias_kv=False,
                             use_esm1b_layer_norm=True, use_rotary_embeddings=True)
            for _ in range(8)
        )
        self.emb_layer_norm_after = ESM1bLayerNorm(320)
        self.adapter = nn.Sequential(
            nn.Linear(320, 320), nn.LayerNorm(320), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(320, 320), nn.LayerNorm(320),
        )

    def forward(self, ids):
        # The frozen encoder reuses embedding rows 0 and 1 for the boundary tokens.
        left = ids.new_zeros((len(ids), 1))
        x = self.embed_tokens(torch.cat([left, ids, left + 1], dim=1)).transpose(0, 1)
        for layer in self.layers:
            x, _ = layer(x, self_attn_padding_mask=None, need_head_weights=False)
        pooled = self.emb_layer_norm_after(x).transpose(0, 1)[:, 1:-1].mean(dim=1)
        return pooled + self.adapter(pooled)


def checked_load(path, expected_hash):
    with Path(path).open("rb") as fp:
        if sha256(fp.read()).hexdigest() != expected_hash:
            raise ValueError(f"SHA-256 mismatch for {path}. Expected {expected_hash}")
        fp.seek(0)
        return torch.load(fp, weights_only=True, map_location="cpu")


def load_frozen(encoder_path, head_path):
    first = checked_load(encoder_path, ENCODER_SHA256)
    second = checked_load(head_path, HEAD_SHA256)
    required = {
        "epoch": 106, "surface2idx": base.SURFACE2IDX,
        "surface_family2idx": base.SURFACE_FAMILY2IDX,
        "surface_to_family": base.SURFACE_TO_FAMILY,
        "surface_feature_columns": base.SURFACE_FEATURE_COLUMNS,
        "seq_feature_columns": head.t19.EXT_SEQ_FEATURE_COLUMNS,
        "surface_chemistry_features": base.SURFACE_CHEMISTRY_FEATURES,
        "polymer_chemistry_feature_columns": base.POLYMER_CHEMISTRY_FEATURE_COLUMNS,
    }
    for key, value in required.items():
        if second[key] != value:
            raise ValueError(f"Unexpected Train32 checkpoint metadata for {key}")
    encoder = GlobalEncoder()
    encoder.load_state_dict({**first["seq_encoder"], **first["seq_adapter"]}, strict=True)
    model = head.Train32SCMTPModel(head.Train32Config(**second["variant_config"]))
    model.load_state_dict(second["model"], strict=True)
    return encoder.eval(), model.eval(), second


def validate_pairs(pairs):
    if not {"Sequence", "surface"}.issubset(pairs.columns) or pairs.empty:
        raise ValueError("Provide a nonempty CSV with Sequence and surface columns")
    result = pairs[["Sequence", "surface"]].copy().reset_index(drop=True)
    for col in result:
        result[col] = result[col].astype("string").str.strip().str.upper()
    valid = result.Sequence.str.fullmatch(r"[ADEFGHIKLMNQRSTVWY]{12}", na=False)
    valid &= result.surface.isin(base.SURFACE2IDX)
    if not valid.all():
        row = int(result.index[~valid][0]) + 1
        raise ValueError(f"Invalid data row {row}. Expected a 12-mer without C/P and a known polymer")
    return result


@torch.inference_mode()
def score(pairs, encoder, model, metadata, batch_size=256):
    result = validate_pairs(pairs)
    unique = result.Sequence.unique().tolist()
    index = {seq: i for i, seq in enumerate(unique)}
    embeddings = []
    for i in range(0, len(unique), batch_size):
        ids = [[base.TOK2IDX[aa] for aa in seq] for seq in unique[i:i + batch_size]]
        embeddings.append(encoder(torch.tensor(ids)).numpy())
    data = result.copy()
    data[base.SURFACE_FEATURE_COLUMNS] = [REAL5D_DEFAULT[s] for s in data.surface]
    # Dataset fields shared with the evaluation loader. No observed scores are used.
    data["Score_norm"] = data["Score"] = np.nan
    dataset = head.t30.CachedMotifSurfaceDataset(data, index, np.concatenate(embeddings))
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    output = head.collect_predictions(model, loader, torch.device("cpu"))
    surface = output["surface_idx"]
    z = output["pred_norm"]
    calibrated = head.apply_calibration(z, surface, metadata["surface_affine_calibration"])
    result["scorer"] = "Train17_Train32_k1_default_epoch106"
    result["predicted_score_norm_uncalibrated"] = z
    result["predicted_score_uncalibrated"] = head.denorm_predictions(
        z, surface, metadata["surface_target_stats"])
    result["predicted_score_norm"] = calibrated
    result["predicted_score"] = head.denorm_predictions(
        calibrated, surface, metadata["surface_target_stats"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True, help="Train17 stage1_best_adapter.pt")
    parser.add_argument("--head", type=Path, required=True, help="Train32 best_train32_model_calibrated.pt")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    if args.batch_size < 1 or args.output.resolve() in {
            p.resolve() for p in (args.input, args.encoder, args.head)}:
        parser.error("Choose a positive batch size and a separate output path")
    pairs = validate_pairs(pd.read_csv(args.input, keep_default_na=False))
    result = score(pairs, *load_frozen(args.encoder, args.head), batch_size=args.batch_size)
    result.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
