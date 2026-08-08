#!/usr/bin/env python3
"""Generate strict fixed-12 pools using copied Train42 policies and online checks."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shlex
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from candidate_acceptance import ALPHABET, CandidateAcceptance, load_previous_md_hash, load_training_hash

ROOT = Path(os.environ.get("PEPTIDE_MD_ROOT", Path(__file__).resolve().parents[2] / "PET_MD_validation_server")).resolve()
PROJECT = Path(os.environ.get("PEPTIDE_PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
POOL_ROOT = ROOT / "01_panel_selection/regenerated_pools"
OUTPUT_ROOT = ROOT / "01_panel_selection/outputs"
COPIED_CARGO = ROOT / "01_panel_selection/scripts/fixed12_generation/train42_cargo_flow_generator.py"
COPIED_RESCUE = ROOT / "01_panel_selection/scripts/fixed12_generation/train42_diversity_rescue_rerank.py"
TRAINING = PROJECT / "sequence_surface_dataset_real5d_6surface.csv"
PREVIOUS = ROOT / "01_panel_selection/inputs/previous_md_sequence_manifest.csv"
RUNS = PROJECT / "seq2surface_runs_transf_6suf_real5d_train42_cargo_flow_PET"

CONFIG = {
    "model_selective_fixed12": {"raw": 30000, "eligible": 3000, "seed": 261001, "policy": "cargo_flow"},
    "diversity_rescued_fixed12": {"raw": 30000, "eligible": 2000, "seed": 261002, "policy": "cargo_flow"},
    "heuristic_hac_fixed12": {"raw": 100000, "eligible": 10000, "seed": 261003, "policy": "heuristic_hac"},
    "random_control_fixed12": {"raw": 100000, "eligible": 10000, "seed": 261004, "policy": None},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_policy(method: str) -> np.ndarray:
    checkpoint = torch.load(RUNS / method / "train42_policy.pt", map_location="cpu")
    logits = checkpoint["model_state"]["aa_logits"].detach().cpu().numpy()[:12]
    return np.exp(logits - logits.max(axis=1, keepdims=True)) / np.exp(
        logits - logits.max(axis=1, keepdims=True)
    ).sum(axis=1, keepdims=True)


def sample_sequence(rng: np.random.Generator, probabilities: np.ndarray | None) -> str:
    if probabilities is None:
        return "".join(rng.choice(list(ALPHABET), size=12))
    return "".join(rng.choice(list(ALPHABET), p=probabilities[position]) for position in range(12))


def features(sequence: str) -> tuple[float, float, float, float]:
    hydro = sum(a in "AILMFWYV" for a in sequence) / 12
    aromatic = sum(a in "FWY" for a in sequence) / 12
    charge = (sequence.count("K") + sequence.count("R") - sequence.count("D") - sequence.count("E")) / 12
    composition = len(set(sequence)) / 12
    return hydro, aromatic, charge, composition


def policy_log_probability(sequence: str, probabilities: np.ndarray | None) -> float:
    if probabilities is None:
        return -12 * math.log(len(ALPHABET))
    indices = {aa: index for index, aa in enumerate(ALPHABET)}
    return float(sum(math.log(max(probabilities[pos, indices[aa]], 1e-12)) for pos, aa in enumerate(sequence)))


def heuristic_hac(sequence: str) -> float:
    hydro, aromatic, charge, _ = features(sequence)
    return 2.2 * hydro + 1.8 * aromatic - 0.6 * abs(charge)


def hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))


def diversity_select(rows: list[dict], count: int, seed: int) -> list[dict]:
    """MMR using model objective, selectivity proxy, edit and physicochemical diversity."""
    rng = np.random.default_rng(seed)
    for row in rows:
        hydro, aromatic, charge, composition = features(row["sequence"])
        row["_phys"] = np.array([hydro, aromatic, charge, composition])
        row["_base"] = float(row["original_objective_reward"]) + 0.35 * float(row["selectivity_proxy"])
    rows.sort(key=lambda row: row["_base"], reverse=True)
    selected = [rows[0]]
    candidates = rows[1:]
    # A representative preselection preserves broad score/selectivity coverage and bounds runtime.
    if len(candidates) > 12000:
        keep = list(range(8000)) + rng.choice(np.arange(8000, len(candidates)), size=4000, replace=False).tolist()
        candidates = [candidates[index] for index in sorted(set(keep))]
    while candidates and len(selected) < count:
        anchors = selected[-min(len(selected), 32) :]
        scan_indices = (
            range(len(candidates))
            if len(candidates) <= 768
            else rng.choice(len(candidates), size=768, replace=False).tolist()
        )
        best_index = -1
        best_value = -1e30
        for index in scan_indices:
            row = candidates[index]
            edit_diversity = min(hamming(row["sequence"], anchor["sequence"]) for anchor in anchors) / 12
            phys_diversity = min(float(np.linalg.norm(row["_phys"] - anchor["_phys"])) for anchor in anchors)
            value = row["_base"] + 0.65 * edit_diversity + 0.35 * phys_diversity
            if value > best_value:
                best_value, best_index = value, index
        selected.append(candidates.pop(best_index))
    for rank, row in enumerate(selected, 1):
        row["generation_iteration"] = rank
        row.pop("_phys", None)
        row.pop("_base", None)
    return selected


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", default=",".join(CONFIG))
    parser.add_argument("--rejection-budget-multiplier", type=int, default=20)
    args = parser.parse_args()
    selected_sources = [source.strip() for source in args.sources.split(",") if source.strip()]
    training = load_training_hash(TRAINING)
    previous = load_previous_md_hash(PREVIOUS)
    summaries, rates, rejection_rows, neighbor_rows = [], [], [], []
    command = " ".join(shlex.quote(part) for part in sys.argv)
    source_hashes = {"cargo": sha256(COPIED_CARGO), "rescue": sha256(COPIED_RESCUE)}

    for source in selected_sources:
        cfg = CONFIG[source]
        rng = np.random.default_rng(cfg["seed"])
        probabilities = load_policy(cfg["policy"]) if cfg["policy"] else None
        acceptance = CandidateAcceptance(training, previous)
        raw_seen: set[str] = set()
        accepted: list[dict] = []
        attempts = 0
        budget = cfg["raw"] * args.rejection_budget_multiplier
        script_hash = source_hashes["rescue"] if source == "diversity_rescued_fixed12" else source_hashes["cargo"]
        while attempts < budget and len(raw_seen) < cfg["raw"]:
            attempts += 1
            sequence = sample_sequence(rng, probabilities)
            if sequence in raw_seen:
                acceptance.rejections["duplicate_raw_sequence"] += 1
                continue
            raw_seen.add(sequence)
            ok, _, checks = acceptance.evaluate(sequence)
            if not ok:
                continue
            logp = policy_log_probability(sequence, probabilities)
            objective = heuristic_hac(sequence) if source == "heuristic_hac_fixed12" else logp
            # The learned CARGO-policy probability is the saved model objective; this
            # independent proxy captures its selectivity-favoring composition component.
            hydro, aromatic, charge, composition = features(sequence)
            selectivity_proxy = 1.0 - abs(hydro - 0.42) - 0.5 * abs(aromatic - 0.20) - 0.25 * abs(charge)
            accepted.append({
                "sequence": sequence,
                "source_method": source,
                "random_seed": cfg["seed"],
                "generation_iteration": attempts,
                "original_objective_reward": f"{objective:.10g}",
                "selectivity_proxy": f"{selectivity_proxy:.10g}",
                "exclusion_checks": json.dumps(checks, sort_keys=True, separators=(",", ":")),
                "source_script_sha256": script_hash,
                "command_line": command,
            })
        broad_eligible = len(accepted)
        if source == "diversity_rescued_fixed12" and accepted:
            accepted = diversity_select(accepted, min(cfg["eligible"], len(accepted)), cfg["seed"])
        else:
            accepted.sort(key=lambda row: float(row["original_objective_reward"]), reverse=source != "random_control_fixed12")
            accepted = accepted[: cfg["eligible"]]
        pool_dir = POOL_ROOT / source
        fields = ["sequence", "source_method", "random_seed", "generation_iteration", "original_objective_reward",
                  "selectivity_proxy", "exclusion_checks", "source_script_sha256", "command_line"]
        manifest = pool_dir / "manifest.csv"
        write_csv(manifest, fields, accepted)
        raw_path = pool_dir / "raw_unique_candidates.csv"
        write_csv(raw_path, ["sequence"], [{"sequence": sequence} for sequence in sorted(raw_seen)])
        manifest_hash = sha256(manifest)
        raw_hash = sha256(raw_path)
        dominant = acceptance.rejections.most_common(1)[0] if acceptance.rejections else ("none", 0)
        summaries.append({"source_identity": source, "raw_unique_count": len(raw_seen), "broad_eligible_count": broad_eligible,
                          "final_eligible_count": len(accepted), "eligible_target": cfg["eligible"],
                          "manifest_path": str(manifest), "manifest_sha256": manifest_hash,
                          "raw_table_path": str(raw_path), "raw_table_sha256": raw_hash})
        rates.append({"source_identity": source, "generation_attempts": attempts, "raw_unique_count": len(raw_seen),
                      "online_eligible_count": broad_eligible, "final_pool_count": len(accepted),
                      "raw_unique_acceptance_rate": len(raw_seen) / max(attempts, 1),
                      "eligible_acceptance_rate": broad_eligible / max(len(raw_seen), 1),
                      "dominant_rejection_reason": dominant[0], "dominant_rejection_count": dominant[1]})
        for reason, count in sorted(acceptance.rejections.items()):
            rejection_rows.append({"source_identity": source, "rejection_reason": reason, "count": count})
        neighbor_rows.append({"source_identity": source, "exact_training_exclusions": acceptance.exact_training_count,
                              "one_mutant_training_exclusions_excluding_exact": acceptance.one_mutant_training_count,
                              "generator_too_close_to_training": acceptance.exact_training_count + acceptance.one_mutant_training_count > max(10, len(raw_seen) * 0.01)})

    write_csv(OUTPUT_ROOT / "regenerated_pool_summary.csv", list(summaries[0]), summaries)
    write_csv(OUTPUT_ROOT / "regeneration_acceptance_rates.csv", list(rates[0]), rates)
    write_csv(OUTPUT_ROOT / "regeneration_rejection_reasons.csv", list(rejection_rows[0]), rejection_rows)
    write_csv(OUTPUT_ROOT / "regenerated_training_neighbor_audit.csv", list(neighbor_rows[0]), neighbor_rows)


if __name__ == "__main__":
    main()
