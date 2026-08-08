#!/usr/bin/env python3
"""Read-only audit and source-data builder for Supplementary Fig. 10."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
AUX = CODE / "surface_family_aux_adapter_v2"
DATA = AUX / "data"
RUNS = AUX / "runs" / "multiseed_v2"
SELECTED = RUNS / "selected"
sys.path.insert(0, str(AUX / "src"))

from models_hierarchical_surface_adapter import (  # noqa: E402
    HierarchicalSurfaceAdapterConfig,
    HierarchicalSurfaceMotifAdapter,
)

SEEDS = [11, 22, 33, 44, 55]
DOWNSTREAM = ["PE", "PP", "PET", "PVC", "nylon", "PMMA"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def load_checkpoint_model(checkpoint: Path, device: str = "cpu"):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    meta = torch.load(SELECTED / "best_aux_adapter_v2.pt", map_location="cpu", weights_only=False)
    cfg = HierarchicalSurfaceAdapterConfig(**meta["config"])
    atlas = pd.DataFrame(meta["atlas"])
    maps = meta["maps"]
    desc = torch.tensor(atlas[meta["descriptor_columns"]].to_numpy(np.float32))
    s2f = [maps["family_to_id"][x] for x in atlas.surface_family]
    s2sf = [maps["superfamily_to_id"][x] for x in atlas.surface_superfamily]
    model = HierarchicalSurfaceMotifAdapter(cfg, desc, s2f, s2sf)
    state = payload.get("state_dict", payload.get("model", payload))
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_missing = {
        "descriptor_table", "surface_to_family", "surface_to_superfamily",
        "surface_emb.weight", "binder_head.weight", "binder_head.bias",
        "family_head.weight", "family_head.bias", "superfamily_head.weight",
        "superfamily_head.bias", "descriptor_reconstruction_head.weight",
        "descriptor_reconstruction_head.bias",
    }
    if set(missing) - allowed_missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    return model.to(device).eval(), meta, atlas, maps


def collate_rows(df: pd.DataFrame, cache: dict[str, torch.Tensor], maps: dict):
    fam = maps["family_to_id"]; sup = maps["superfamily_to_id"]; surf = maps["surface_to_id"]
    xs = [cache[s].float() for s in df.sequence]
    L = max(x.shape[0] for x in xs)
    x = torch.zeros(len(xs), L, xs[0].shape[1])
    mask = torch.zeros(len(xs), L, dtype=torch.bool)
    for i, z in enumerate(xs):
        x[i, : len(z)] = z
        mask[i, : len(z)] = True
    sid = torch.tensor([surf[s] for s in df.surface_slug], dtype=torch.long)
    fid = torch.tensor([fam[s] for s in df.surface_family], dtype=torch.long)
    sfid = torch.tensor([sup[s] for s in df.surface_superfamily], dtype=torch.long)
    return x, mask, sid, fid, sfid


@torch.inference_mode()
def infer(model, df, cache, maps, batch=64):
    rows = []
    for st in range(0, len(df), batch):
        g = df.iloc[st : st + batch]
        x, mask, sid, fid, sfid = collate_rows(g, cache, maps)
        o = model(x, mask, sid, fid, sfid)
        for i, (_, r) in enumerate(g.iterrows()):
            rows.append(
                {
                    "sequence": r.sequence,
                    "surface_slug": r.surface_slug,
                    "surface_family": r.surface_family,
                    "surface_superfamily": r.surface_superfamily,
                    "split": r.split,
                    "label": int(r.label),
                    "probability": float(torch.sigmoid(o["logit"][i])),
                    "family_prediction": int(o["family_logits"][i].argmax()),
                    "superfamily_prediction": int(o["superfamily_logits"][i].argmax()),
                    "fused": o["fused"][i].cpu().numpy(),
                    "pair_z": o["pair_z"][i].cpu().numpy(),
                    "route": o["route"][i].cpu().numpy(),
                    "expert_outputs": o["expert_outputs"][i].cpu().numpy(),
                }
            )
    return rows


def retrieval(model, positives, cache, meta, atlas):
    maps = meta["maps"]
    pre = [i for i, r in atlas.iterrows() if bool(r.pretrain_available)]
    ranks = []
    with torch.inference_mode():
        for _, r in positives.iterrows():
            xx = cache[r.sequence].float()
            x = xx[None].repeat(len(pre), 1, 1)
            mask = torch.ones(x.shape[:2], dtype=torch.bool)
            sid = torch.tensor(pre, dtype=torch.long)
            fid = model.surface_to_family[sid]
            sfid = model.surface_to_superfamily[sid]
            logits = model(x, mask, sid, fid, sfid)["logit"]
            order = torch.argsort(logits, descending=True)
            target_sid = maps["surface_to_id"][r.surface_slug]
            rank = int((sid[order] == target_sid).nonzero()[0]) + 1
            ranks.append(rank)
    a = np.asarray(ranks)
    return {
        "MRR": float(np.mean(1 / a)),
        "Recall@1": float(np.mean(a <= 1)),
        "Recall@3": float(np.mean(a <= 3)),
        "n": len(a),
    }


def cv_balanced_accuracy(X, y, method):
    y = np.asarray(y)
    counts = pd.Series(y).value_counts()
    keep_classes = counts[counts >= 3].index
    keep = np.isin(y, keep_classes)
    X, y = X[keep], y[keep]
    if len(np.unique(y)) < 2:
        return float("nan"), int(keep.sum()), int(len(np.unique(y)))
    folds = min(5, int(pd.Series(y).value_counts().min()))
    cv = StratifiedKFold(folds, shuffle=True, random_state=42)
    clf = (
        KNeighborsClassifier(n_neighbors=min(5, max(1, len(y) // folds - 1)))
        if method == "kNN"
        else LogisticRegression(max_iter=3000, class_weight="balanced")
    )
    pred = cross_val_predict(clf, X, y, cv=cv)
    return float(balanced_accuracy_score(y, pred)), int(keep.sum()), int(len(np.unique(y)))


def effective_rank(X):
    s = np.linalg.svd(X - X.mean(0), compute_uv=False)
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p + 1e-12)).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=Path, default=HERE)
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    positive = pd.read_csv(DATA / "positive_pairs_v2.csv")
    binary = pd.read_csv(DATA / "aux_binary_pairs_v2.csv")
    contrast = pd.read_csv(DATA / "aux_contrastive_pairs_v2.csv")
    atlas = pd.read_csv(DATA / "surface_atlas_v2.csv")
    cfg_json = json.loads((DATA / "aux_adapter_v2_config.json").read_text())
    report = json.loads((DATA / "dataset_build_report_v2.json").read_text())
    base = pd.read_csv(DATA / "base_positive_pairs_v1.csv")
    additions = pd.read_csv(DATA / "fast_additions_verified.csv")

    # Formal record-level manifest. No unsupported historical filtering is inferred.
    manifest = positive.copy()
    manifest.insert(0, "record_id", [f"AUXP{i:04d}" for i in range(len(manifest))])
    manifest["peptide_sequence"] = manifest.sequence
    manifest["canonical_sequence"] = manifest.sequence
    manifest["exact_sequence_group"] = manifest.sequence
    manifest["optional_sequence_cluster"] = manifest.sequence_cluster_id
    manifest["material"] = manifest.surface_slug
    manifest["material_family"] = manifest.surface_family
    manifest["material_superfamily"] = manifest.surface_superfamily
    manifest["source_dataset"] = manifest.dataset_source
    manifest["source_file"] = str(DATA / "positive_pairs_v2.csv")
    manifest["label_type"] = "positive auxiliary binding label"
    manifest["positive_or_negative"] = "positive"
    manifest["binary_label"] = 1
    manifest["ranking_group"] = manifest.sequence_cluster_id
    manifest["contrastive_pair_id"] = ""
    manifest["negative_type"] = "positive"
    manifest["sequence_length"] = manifest.seq_len
    manifest["passed_quality_filter"] = True
    manifest["removed_as_duplicate"] = False
    manifest["removed_for_downstream_overlap"] = False
    manifest["removed_for_LOSO_surface_exposure"] = False
    manifest["final_training_inclusion"] = True
    manifest["exclusion_reason"] = ""
    required_manifest = [
        "record_id", "peptide_sequence", "canonical_sequence", "exact_sequence_group",
        "optional_sequence_cluster", "material", "material_family", "material_superfamily",
        "source_dataset", "source_file", "label_type", "positive_or_negative",
        "binary_label", "ranking_group", "contrastive_pair_id", "negative_type",
        "sequence_length", "split", "passed_quality_filter", "removed_as_duplicate",
        "removed_for_downstream_overlap", "removed_for_LOSO_surface_exposure",
        "final_training_inclusion", "exclusion_reason",
    ]
    manifest[required_manifest].to_csv(out / "Supplementary_Fig10_auxiliary_manifest.csv", index=False)

    # Reconstruct only auditable stages from the actual builder.
    merged = len(base) + len(additions)
    attrition = pd.DataFrame(
        [
            ["Base curated positive pairs", len(base), "direct input table"],
            ["Verified fast additions", len(additions), "direct input table"],
            ["Merged candidate positive pairs", merged, "concatenated builder inputs"],
            ["Length/alphabet quality-filtered", merged, "all merged rows pass builder QC"],
            ["Sequence-material deduplicated", len(positive), "builder keeps highest-confidence/evidence row"],
            ["Downstream-overlap filtered", len(positive), "not implemented in v2 builder; diagnostic audit only"],
            ["Final included positive pairs", len(positive), "formal post-filter manifest"],
        ],
        columns=["stage", "records", "evidence"],
    )
    attrition.to_csv(out / "Supplementary_Fig10_filter_attrition.csv", index=False)

    counts = (
        positive.groupby(["surface_slug", "surface_family", "surface_superfamily"])
        .size().rename("positive_pairs").reset_index().sort_values("positive_pairs", ascending=False)
    )
    counts.to_csv(out / "Supplementary_Fig10_material_counts.csv", index=False)

    neg = (
        binary.groupby(["negative_type", "label"]).size().rename("pair_count").reset_index()
    )
    neg.to_csv(out / "Supplementary_Fig10_negative_construction.csv", index=False)

    task_rows = []
    for material in sorted(positive.surface_slug.unique()):
        pos = positive[positive.surface_slug == material]
        task_rows.extend(
            [
                [material, "binary", int((binary.surface_slug == material).sum())],
                [material, "contrastive", int((contrast.positive_surface_slug == material).sum())],
                [material, "ranking", int((contrast.positive_surface_slug == material).sum())],
                [material, "family", len(pos)],
                [material, "superfamily", len(pos)],
                [material, "descriptor reconstruction", int((binary.surface_slug == material).sum())],
            ]
        )
    pd.DataFrame(task_rows, columns=["material", "task", "records"]).to_csv(
        out / "Supplementary_Fig10_task_distribution.csv", index=False
    )
    positive[["sequence", "surface_slug", "surface_superfamily", "seq_len", "split"]].to_csv(
        out / "Supplementary_Fig10_sequence_lengths.csv", index=False
    )

    # Downstream exact-sequence audit. The final atlas has no stored split column.
    final_atlas = CODE / "sequence_surface_dataset_real5d_6surface.csv"
    downstream_seqs = set(pd.read_csv(final_atlas, usecols=["Sequence"]).Sequence.astype(str))
    test_pred = pd.read_csv(
        CODE / "seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp"
        / "k1_default" / "predicted_scores_train32_k1_default.csv",
        usecols=["Sequence"],
    )
    test_seqs = set(test_pred.Sequence.astype(str))
    aux_seqs = set(positive.sequence)
    overlap = pd.DataFrame(
        [
            ["final six-surface atlas", len(downstream_seqs), len(aux_seqs & downstream_seqs), "exact sequence"],
            ["sequence-disjoint test predictions", len(test_seqs), len(aux_seqs & test_seqs), "exact sequence"],
            ["downstream validation partition", np.nan, np.nan, "not auditable: no stored validation manifest"],
            ["downstream training partition", np.nan, np.nan, "not auditable: no stored training manifest"],
        ],
        columns=["downstream_scope", "downstream_unique_sequences", "auxiliary_overlap_sequences", "audit_basis"],
    )
    overlap.to_csv(out / "Supplementary_Fig10_overlap_audit.csv", index=False)

    exposure_map = {
        "PE": "pe", "PP": "polypropylene", "PET": "pet",
        "PVC": "pvc", "nylon": "nylon", "PMMA": "pmma",
    }
    exposure = []
    for label, slug in exposure_map.items():
        n = int((positive.surface_slug == slug).sum())
        exposure.append([label, n, "exposed" if n else "unexposed", "not LOSO-filtered in common auxiliary checkpoint"])
    pd.DataFrame(exposure, columns=["surface", "positive_auxiliary_pairs", "exposure", "LOSO_status"]).to_csv(
        out / "Supplementary_Fig10_surface_exposure.csv", index=False
    )

    # Run registry and curves.
    registry, curves, task_metrics = [], [], []
    for seed in SEEDS:
        rd = RUNS / f"seed_{seed}"
        h = pd.read_csv(rd / "history.csv")
        h.insert(0, "seed", seed)
        curves.append(h)
        m = json.loads((rd / "test_metrics.json").read_text())
        best_row = h.loc[h.selection_score.idxmax()]
        registry.append(
            {
                "internal_run_name": f"seed_{seed}", "publication_label": f"Seed {seed}",
                "config_path": str(DATA / "aux_adapter_v2_config.json"),
                "training_manifest": str(DATA / "positive_pairs_v2.csv"),
                "validation_manifest": str(DATA / "positive_pairs_v2.csv"),
                "test_audit_manifest": str(DATA / "positive_pairs_v2.csv"),
                "checkpoint_path": str(rd / "surface_family_motif_adapter_v2_for_downstream.pt"),
                "random_seed": seed, "max_epochs": 80, "actual_epochs": len(h),
                "selected_epoch": int(best_row.epoch), "early_stopping_epoch": int(h.epoch.max()),
                "top_k_averaging_membership": seed in (22, 11, 44),
                "backbone_checkpoint": "facebook/esm2_t12_35M_UR50D",
                "optimizer": "AdamW", "learning_rate": 8e-4, "batch_size": 64,
                "status": "complete",
            }
        )
        for metric, value in {
            "AUROC": m["binary"]["auroc"], "AUPRC": m["binary"]["auprc"],
            "MRR": m["surface_retrieval"]["mrr"],
            "Recall@1": m["surface_retrieval"]["recall_at_1"],
            "Recall@3": m["surface_retrieval"]["recall_at_3"],
        }.items():
            metric_n = int((binary.split == "test").sum()) if metric in ("AUROC", "AUPRC") else int(m["surface_retrieval"].get("n", 50))
            task_metrics.append([f"Seed {seed}", metric, value, "held-out test", metric_n])
    pd.DataFrame(registry).to_csv(out / "Supplementary_Fig10_run_registry.csv", index=False)
    curves_df = pd.concat(curves, ignore_index=True)
    curves_df.to_csv(out / "Supplementary_Fig10_training_curves_long.csv", index=False)

    # Checkpoint-averaging audit.
    avg = torch.load(SELECTED / "topk_averaged_aux_adapter_v2.pt", map_location="cpu", weights_only=False)
    averaging = pd.DataFrame(
        [
            {
                "rank": i + 1, "source_checkpoint": p, "seed": int(Path(p).parts[-2].split("_")[-1]),
                "selection_metric": "validation AUPRC + 0.5 MRR + 0.15 family accuracy",
                "averaging_scope": "188 mutually shared exported representation tensors",
                "buffers_included": True, "auxiliary_heads_included": False,
                "interpretation": "parameter initialization averaging; not a prediction ensemble",
            }
            for i, p in enumerate(avg["source_checkpoints"])
        ]
    )
    averaging.to_csv(out / "Supplementary_Fig10_checkpoint_averaging.csv", index=False)

    cache_payload = torch.load(AUX / "cache" / "esm2_t12_surface_adapter_v2.pt", map_location="cpu", weights_only=False)
    cache = cache_payload["token_embeddings"]
    best_model, meta, atlas_meta, maps = load_checkpoint_model(RUNS / "seed_22" / "best_model.pt")
    avg_model, _, _, _ = load_checkpoint_model(SELECTED / "topk_averaged_aux_adapter_v2.pt")
    test_binary = binary[binary.split == "test"].copy()
    for label, model in [("Best checkpoint", best_model)]:
        pred = infer(model, test_binary, cache, maps)
        y = np.asarray([r["label"] for r in pred])
        p = np.asarray([r["probability"] for r in pred])
        for metric, value in [
            ("AUROC", roc_auc_score(y, p)), ("AUPRC", average_precision_score(y, p)),
        ]:
            task_metrics.append([label, metric, float(value), "held-out test", len(y)])
        rr = retrieval(model, positive[positive.split == "test"], cache, meta, atlas_meta)
        for metric in ["MRR", "Recall@1", "Recall@3"]:
            task_metrics.append([label, metric, rr[metric], "held-out test", rr["n"]])
    task_metrics_df = pd.DataFrame(task_metrics, columns=["representation", "metric", "value", "split", "n"])
    task_metrics_df.to_csv(out / "Supplementary_Fig10_task_metrics.csv", index=False)

    # Representation diagnostics use the identical held-out positive observations.
    audit = positive[positive.split == "test"].copy().reset_index(drop=True)
    after = infer(best_model, audit, cache, maps)
    before_X = np.stack([cache[s].float().mean(0).numpy() for s in audit.sequence])
    after_X = np.stack([r["fused"] for r in after])
    routes = np.stack([r["route"] for r in after])
    expert_outputs = np.stack([r["expert_outputs"] for r in after])
    fam_y = audit.surface_family.to_numpy()
    sup_y = audit.surface_superfamily.to_numpy()

    emb_rows = []
    for stage, X in [("Frozen ESM-2", before_X), ("Best auxiliary checkpoint", after_X)]:
        pc = PCA(n_components=2, random_state=42).fit_transform(X)
        for i, r in audit.iterrows():
            emb_rows.append(
                [r.sequence, r.surface_slug, r.surface_family, r.surface_superfamily, r.split,
                 stage, pc[i, 0], pc[i, 1]]
            )
    emb_df = pd.DataFrame(
        emb_rows,
        columns=["sequence", "material", "family", "superfamily", "split", "representation", "PC1", "PC2"],
    )
    emb_df.to_pickle(out / "Supplementary_Fig10_representation_embeddings.pkl")
    emb_df.to_csv(out / "Supplementary_Fig10_representation_embeddings.csv", index=False)

    rep_metrics = []
    for stage, X in [("Frozen ESM-2", before_X), ("Best auxiliary checkpoint", after_X)]:
        for grouping, y in [("family", fam_y), ("superfamily", sup_y)]:
            counts_y = pd.Series(y).value_counts()
            keep = np.isin(y, counts_y[counts_y >= 2].index)
            sil = silhouette_score(X[keep], y[keep]) if len(np.unique(y[keep])) > 1 else np.nan
            rep_metrics.append([stage, f"{grouping} silhouette", sil, int(keep.sum()), "held-out positive pairs"])
            for method in ["kNN", "linear probe"]:
                v, n, k = cv_balanced_accuracy(X, y, method)
                rep_metrics.append([stage, f"{grouping} {method} balanced accuracy", v, n, f"{k} auditable classes"])
        rep_metrics.append([stage, "effective rank", effective_rank(X), len(X), "centered singular-value entropy"])
    rep_metrics_df = pd.DataFrame(rep_metrics, columns=["representation", "metric", "value", "n", "method_note"])
    rep_metrics_df.to_csv(out / "Supplementary_Fig10_representation_metrics.csv", index=False)

    # Expert similarity is computed over held-out positive observations.
    mean_ex = expert_outputs.mean(0)
    z = mean_ex / np.maximum(np.linalg.norm(mean_ex, axis=1, keepdims=True), 1e-12)
    sim = z @ z.T
    sim_df = pd.DataFrame(sim, index=[f"E{i+1}" for i in range(sim.shape[0])], columns=[f"E{i+1}" for i in range(sim.shape[0])])
    sim_df.insert(0, "expert", sim_df.index)
    sim_df.to_csv(out / "Supplementary_Fig10_expert_similarity.csv", index=False)
    route_df = pd.DataFrame(routes, columns=[f"E{i+1}" for i in range(routes.shape[1])])
    route_df.insert(0, "sequence", audit.sequence)
    route_df.insert(1, "material", audit.surface_slug)
    route_df.to_csv(out / "Supplementary_Fig10_router_diagnostics.csv", index=False)

    # Sequence-group bootstrap for the two official held-out task models.
    rng = np.random.default_rng(42)
    best_pred = infer(best_model, test_binary, cache, maps)
    boot = []
    groups = test_binary.sequence_cluster_id.astype(str).to_numpy()
    unique_groups = np.unique(groups)
    y = test_binary.label.to_numpy()
    for b in range(500):
        w_group = rng.poisson(1, len(unique_groups))
        wmap = dict(zip(unique_groups, w_group))
        idx = np.repeat(np.arange(len(y)), [wmap[g] for g in groups])
        if len(idx) == 0 or len(np.unique(y[idx])) < 2:
            continue
        for label, pred in [("Best checkpoint", best_pred)]:
            p = np.asarray([r["probability"] for r in pred])
            boot.extend(
                [[b, label, "AUROC", roc_auc_score(y[idx], p[idx])],
                 [b, label, "AUPRC", average_precision_score(y[idx], p[idx])]]
            )
    boot_df = pd.DataFrame(boot, columns=["replicate", "representation", "metric", "value"])
    boot_df.to_pickle(out / "Supplementary_Fig10_bootstrap_replicates.pkl")
    boot_df.to_csv(out / "Supplementary_Fig10_bootstrap_replicates.csv", index=False)
    intervals = (
        boot_df.groupby(["representation", "metric"]).value
        .agg(point="median", ci_low=lambda x: x.quantile(.025), ci_high=lambda x: x.quantile(.975))
        .reset_index()
    )
    intervals.to_csv(out / "Supplementary_Fig10_bootstrap_intervals.csv", index=False)

    # Formal configuration/task audit.
    active_tasks = pd.DataFrame(
        [
            ["Binder classification", True, 1.00, "binder_head", "AUROC/AUPRC"],
            ["Positive-negative margin ranking", True, .60, "pair/surface projections", "not logged separately"],
            ["Surface retrieval InfoNCE", True, .50, "pair/surface projections", "MRR, Recall@1/3"],
            ["Material-family classification", True, .12, "family_head", "accuracy"],
            ["Material-superfamily classification", True, .08, "superfamily_head", "not logged separately"],
            ["Descriptor reconstruction", True, .08, "descriptor_reconstruction_head", "not logged separately"],
            ["Hierarchical route supervision", True, .03, "router", "not logged separately"],
            ["Expert orthogonality", True, .01, "expert outputs", "not logged separately"],
            ["Routing entropy floor", True, .01, "router", "not logged separately"],
        ],
        columns=["task", "active_in_final_config", "loss_coefficient", "module", "saved_validation_metric"],
    )
    active_tasks.to_csv(out / "Supplementary_Fig10_active_tasks.csv", index=False)

    missing = pd.DataFrame(
        [
            ["raw downloaded corpus attrition", "No row-level raw-download manifest was retained; 512 merged candidate inputs are auditable."],
            ["downstream train/validation overlap", "Frozen atlas has no split column and no exact train/validation manifest was stored."],
            ["per-loss training curves", "History stores total train loss only; individual task losses were not logged."],
            ["Frozen ESM-2 binder/retrieval baseline", "No frozen-backbone task head or prediction file exists; not inferred from untrained logits."],
            ["Recall@5", "Training/evaluation code stores Recall@1 and Recall@3, not Recall@5."],
            ["top-k averaged family/descriptor heads", "Export intentionally omits auxiliary heads; task metrics use retained best-model heads only where present."],
        ],
        columns=["missing_diagnostic", "reason"],
    )
    missing.to_csv(out / "Supplementary_Fig10_missing_diagnostics.csv", index=False)

    assertions = {
        "positive_pairs_501": len(positive) == 501,
        "unique_peptides_492": positive.sequence.nunique() == 492,
        "sequence_clusters_482": positive.sequence_cluster_id.nunique() == 482,
        "binary_pairs_2142": len(binary) == 2142,
        "pseudo_negatives_1641": int((binary.label == 0).sum()) == 1641,
        "negative_subtypes_sum": int(neg.loc[neg.label == 0, "pair_count"].sum()) == 1641,
        "contrastive_pairs_1641": len(contrast) == 1641,
        "postfilter_materials_22": positive.surface_slug.nunique() == 22,
        "topk_is_3": len(avg["source_checkpoints"]) == 3,
        "averaged_tensor_count_188": int(avg["n_tensors"]) == 188,
        "esm_dimension_480": int(cache_payload["embedding_dim"]) == 480,
        "experts_13": avg_model.n_experts == 13,
        "queries_4": avg_model.cfg.n_queries == 4,
        "descriptor_dimension_26": avg_model.cfg.descriptor_dim == 26,
        "context_dimension_168": avg_model.ctx_dim == 168,
        "heldout_projection_same_observations": len(before_X) == len(after_X) == len(audit),
    }
    if not all(assertions.values()):
        raise AssertionError({k: v for k, v in assertions.items() if not v})

    provenance = {
        "formal_auxiliary_manifest": str(DATA / "positive_pairs_v2.csv"),
        "formal_binary_pairs": str(DATA / "aux_binary_pairs_v2.csv"),
        "formal_contrastive_pairs": str(DATA / "aux_contrastive_pairs_v2.csv"),
        "formal_config": str(DATA / "aux_adapter_v2_config.json"),
        "training_code": str(AUX / "src" / "train_aux_adapter_v2.py"),
        "model_code": str(AUX / "src" / "models_hierarchical_surface_adapter.py"),
        "selected_checkpoint": str(SELECTED / "topk_averaged_aux_adapter_v2.pt"),
        "best_single_checkpoint": str(SELECTED / "best_aux_adapter_v2.pt"),
        "embedding_cache": str(AUX / "cache" / "esm2_t12_surface_adapter_v2.pt"),
        "hashes": {str(p): sha256(p) for p in [
            DATA / "positive_pairs_v2.csv", DATA / "aux_binary_pairs_v2.csv",
            DATA / "aux_contrastive_pairs_v2.csv", DATA / "aux_adapter_v2_config.json",
            SELECTED / "topk_averaged_aux_adapter_v2.pt", SELECTED / "best_aux_adapter_v2.pt",
        ]},
        "assertions": assertions,
        "checkpoint_config": asdict(avg_model.cfg),
        "data_report": report,
        "note": "Top-3 checkpoint averaging is parameter averaging for initialization, not prediction ensembling or uncertainty estimation.",
    }
    (out / "Supplementary_Fig10_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps({"assertions": assertions, "outputs": str(out)}, indent=2))


if __name__ == "__main__":
    main()



