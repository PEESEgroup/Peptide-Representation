"""Shared feature contract for SC-MTP. Keep the search wrapper's encoding separate."""
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

if __package__:
    from .infer_scmtp_candidates import CHEM_DEFAULT, REAL5D_COLUMNS_DEFAULT, SURFACES
else:
    from infer_scmtp_candidates import CHEM_DEFAULT, REAL5D_COLUMNS_DEFAULT, SURFACES

_AA = "ACDEFGHIKLMNPQRSTVWY"
_FAMILY = ["HYDROPHOBIC_POLYOLEFIN", "ESTER_CONTAINING", "HALOGENATED", "AMIDE_HBONDING"]
_EXPERT = ["HYDROPHOBIC_EXPERT", "ESTER_POLAR_EXPERT", "HALOGENATED_EXPERT", "AMIDE_HBONDING_EXPERT"]
_GROUP = [0, 0, 1, 2, 3, 1]


def _indices(labels):
    return {label: index for index, label in enumerate(labels)}


base = SimpleNamespace(
    CACHE_EMBED_DIM=320,
    AMINO_ACIDS=list(_AA),
    TOK2IDX=_indices(_AA),
    SURFACE2IDX=_indices(SURFACES),
    IDX2SURFACE=dict(enumerate(SURFACES)),
    SURFACE_FAMILY2IDX=_indices(_FAMILY),
    SURFACE_TO_FAMILY=dict(zip(SURFACES, [_FAMILY[i] for i in _GROUP])),
    SURFACE_EXPERT2IDX=_indices(_EXPERT),
    SURFACE_TO_EXPERT=dict(zip(SURFACES, [_EXPERT[i] for i in _GROUP])),
    SURFACE_CHEMISTRY_FEATURES=CHEM_DEFAULT,
    SURFACE_FEATURE_COLUMNS=REAL5D_COLUMNS_DEFAULT,
    POLYMER_CHEMISTRY_FEATURE_COLUMNS=[
        "chem_aromatic_indicator", "chem_ester_indicator", "chem_amide_indicator",
        "chem_chlorine_indicator", "chem_hbond_donor_indicator", "chem_hbond_acceptor_indicator",
    ],
    SEQ_FEATURE_COLUMNS=[
        "seq_hydrophobic_fraction", "seq_aromatic_fraction", "seq_positive_fraction",
        "seq_negative_fraction", "seq_polar_fraction", "seq_net_charge_density", "seq_length_norm",
    ],
)
EXT_SEQ_FEATURE_COLUMNS = base.SEQ_FEATURE_COLUMNS + [f"aa_frac_{aa}" for aa in _AA]
CACHE_DIR = Path(os.environ.get("SCMTP_CACHE_DIR", "sequence_cache"))


def compute_extended_sequence_features(seq):
    if not seq or set(seq).difference(_AA):
        raise ValueError("Expected a nonempty uppercase peptide in the canonical alphabet")
    counts = Counter(seq)
    n = len(seq)
    groups = ["AILMFWYV", "FWY", "KRH", "DE", "STNQYC"]
    fractions = [sum(counts[a] for a in group) / n for group in groups]
    return np.asarray(
        fractions + [fractions[2] - fractions[3], min(n / 50, 1)]
        + [counts[a] / n for a in _AA], dtype=np.float32,
    )


class SequenceFeatureEncoderV19(nn.Module):
    def __init__(self, feat_dim=27, hidden_dim=96, dropout=0.04):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.ReLU(),
        )

    def forward(self, x):
        return self.encoder(x)


def _project(in_features, width):
    return nn.Sequential(
        nn.Linear(in_features, width), nn.LayerNorm(width), nn.ReLU(),
        nn.Linear(width, width), nn.ReLU(),
    )


class SurfaceEncoderV19(nn.Module):
    def __init__(self, num_surfaces=6, num_families=4, surface_emb_dim=24,
                 family_emb_dim=12, feat_dim=5, chem_feat_dim=6, descriptor_dim=32,
                 chemistry_dim=24, hidden_dim=96, surface_id_dropout=0.04):
        super().__init__()
        self.surface_emb = nn.Embedding(num_surfaces, surface_emb_dim)
        self.family_emb = nn.Embedding(num_families, family_emb_dim)
        self.surface_id_dropout = surface_id_dropout
        self.descriptor_encoder = _project(feat_dim, descriptor_dim)
        self.chemistry_encoder = _project(chem_feat_dim, chemistry_dim)
        width = surface_emb_dim + family_emb_dim + descriptor_dim + chemistry_dim
        self.out = nn.Sequential(
            nn.Linear(width, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(),
            nn.Dropout(0.04), nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )

    def forward(self, surface_idx, surface_family_idx, surface_feats,
                surface_chem_feats, disable_surface_id=False):
        identity = self.surface_emb(surface_idx)
        family = self.family_emb(surface_family_idx)
        if disable_surface_id:
            identity, family = torch.zeros_like(identity), torch.zeros_like(family)
        elif self.training and self.surface_id_dropout > 0:
            keep = torch.rand(identity.shape[0], 1, device=identity.device) > self.surface_id_dropout
            identity, family = identity * keep, family * keep
        inputs = [identity, family, self.descriptor_encoder(surface_feats),
                  self.chemistry_encoder(surface_chem_feats)]
        return self.out(torch.cat(inputs, dim=-1))


def atlas_path():
    return Path(os.environ.get("SCMTP_ATLAS", "sequence_surface_dataset_real5d_6surface.csv"))


def _restore_frozen_index(atlas, binary):
    """Train17 assigned integer IDs after lexicographic sorting of unique sequences."""
    for path, digest in [
        (atlas, "dbb95ec4537e716e4e24df8a242f26095c84588e2e8473c1a5d5e4b573f343ac"),
        (binary, "157564f5b1ec233c82e91df19f2838eb3f774b3d596586ff7f35daad95e2b507"),
    ]:
        actual = sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
                actual.update(chunk)
        if actual.hexdigest() != digest:
            raise ValueError("Unknown atlas/cache pair. Supply the matching sequence_index.csv.")
    seqs = pd.read_csv(atlas, usecols=["Sequence"], keep_default_na=False).Sequence
    unique = seqs.str.strip().str.upper().drop_duplicates().sort_values(ignore_index=True)
    return pd.DataFrame({"seq_id": np.arange(len(unique)), "Sequence": unique})


def load_cache(cache_dir=CACHE_DIR):
    root = Path(cache_dir)
    with np.load(root / "sequence_embeddings_shape.npz") as info:
        shape = int(info["n_sequences"].item()), int(info["emb_dim"].item())
    path = root / "sequence_index.csv"
    binary = root / "sequence_embeddings.float32.dat"
    if path.is_file():
        index = pd.read_csv(path, keep_default_na=False)
    else:
        index = _restore_frozen_index(atlas_path(), binary)
    if (shape != (len(index), base.CACHE_EMBED_DIM) or not index.Sequence.is_unique
            or not np.array_equal(np.sort(index.seq_id), np.arange(shape[0]))):
        raise ValueError("Inconsistent embedding index, dimensions or row IDs")
    embeddings = np.memmap(binary, mode="r", dtype="float32", shape=shape)
    return shape, dict(zip(index.Sequence, index.seq_id)), embeddings


def prepare_data():
    """Split unique sequences before fitting within-polymer normalisation."""
    df = pd.read_csv(atlas_path(), keep_default_na=False)
    for col in ["Sequence", "surface"]:
        df[col] = df[col].str.strip().str.upper()
    numeric = ["Score", *base.SURFACE_FEATURE_COLUMNS]
    df[numeric] = df[numeric].astype(np.float32)
    if not df.surface.isin(SURFACES).all() or not np.isfinite(df[numeric].values).all():
        raise ValueError("Invalid polymer or non-finite score/descriptor")
    seqs = df.Sequence.drop_duplicates().sample(frac=1, random_state=42)
    cut1 = int(len(seqs) * 0.70)
    cut2 = cut1 + int(len(seqs) * 0.15)
    train = df[df.Sequence.isin(seqs.iloc[:cut1])]
    stats = {}
    for name in SURFACES:
        y = train.loc[train.surface == name, "Score"].to_numpy()
        if not len(y) or y.std() == 0:
            raise ValueError(f"Training set has no within-polymer variation for {name}")
        stats[name] = {"mean": float(y.mean()), "std": float(y.std())}
        mask = df.surface == name
        df.loc[mask, "Score_norm"] = (df.loc[mask, "Score"] - y.mean()) / y.std()
    folds = [df[df.Sequence.isin(keys)].reset_index(drop=True)
             for keys in (seqs.iloc[:cut1], seqs.iloc[cut1:cut2], seqs.iloc[cut2:])]
    return (*folds, stats)


def build_surface_sampler(df, alpha, num_samples):
    counts = df.surface.value_counts()
    weights = df.surface.map(counts).to_numpy(dtype=float) ** (-alpha)
    return torch.utils.data.WeightedRandomSampler(weights, min(len(df), num_samples), replacement=True)
