#!/usr/bin/env python3
"""Frozen-normalization PET reward; policy likelihood is intentionally separate."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class FrozenNormalization:
    pet_center: float
    pet_scale: float
    selectivity_center: float
    selectivity_scale: float


@dataclass(frozen=True)
class RewardWeights:
    target: float = .25
    selectivity: float = .20
    matched_pet: float = .20
    matched_selectivity: float = .15
    consensus: float = .10
    disagreement_penalty: float = .05
    ood_penalty: float = .05
    beta: float = 1.0


def robust_scale(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, float)
    center = float(np.median(values))
    scale = float(1.4826 * np.median(np.abs(values - center)))
    return center, max(scale, 1e-6)


def frozen_normalization(design_pet: np.ndarray, design_selectivity: np.ndarray) -> FrozenNormalization:
    pc, ps = robust_scale(design_pet)
    sc, ss = robust_scale(design_selectivity)
    return FrozenNormalization(pc, ps, sc, ss)


def compute_reward(
    *, pet_z: float, selectivity_gap: float, matched_control_pet: np.ndarray,
    matched_control_selectivity: np.ndarray, design_model_pet: np.ndarray,
    design_model_selectivity: np.ndarray, ood_percentile: float,
    normalization: FrozenNormalization, policy_log_probability: float,
    weights: RewardWeights = RewardWeights(),
) -> dict:
    cp = np.asarray(matched_control_pet, float)
    cs = np.asarray(matched_control_selectivity, float)
    mp = np.asarray(design_model_pet, float)
    ms = np.asarray(design_model_selectivity, float)
    target_utility = (normalization.pet_center - pet_z) / normalization.pet_scale
    selectivity_utility = (selectivity_gap - normalization.selectivity_center) / normalization.selectivity_scale
    matched_pet_advantage = (float(np.median(cp)) - pet_z) / normalization.pet_scale
    matched_selectivity_advantage = (selectivity_gap - float(np.median(cs))) / normalization.selectivity_scale
    pet_support = mp <= np.median(cp)
    sel_support = ms >= np.median(cs)
    model_consensus = float(np.mean(pet_support & sel_support))
    cross_model_score_sd = float(np.std(mp, ddof=1)) if len(mp) > 1 else 0.0
    disagreement_penalty = cross_model_score_sd / normalization.pet_scale
    ood_penalty = max((float(ood_percentile) - 95.0) / 5.0, 0.0)
    total_utility = (
        weights.target * target_utility
        + weights.selectivity * selectivity_utility
        + weights.matched_pet * matched_pet_advantage
        + weights.matched_selectivity * matched_selectivity_advantage
        + weights.consensus * model_consensus
        - weights.disagreement_penalty * disagreement_penalty
        - weights.ood_penalty * ood_penalty
    )
    flow_log_reward = weights.beta * float(np.clip(total_utility, -20, 20))
    flow_reward = math.exp(flow_log_reward)
    return {
        "policy_log_probability": float(policy_log_probability),
        "PET_target_utility": target_utility,
        "PET_selectivity_utility": selectivity_utility,
        "matched_control_PET_advantage": matched_pet_advantage,
        "matched_control_selectivity_advantage": matched_selectivity_advantage,
        "model_consensus": model_consensus,
        "cross_model_score_SD": cross_model_score_sd,
        "disagreement_penalty": disagreement_penalty,
        "OOD_penalty": ood_penalty,
        "total_utility": total_utility,
        "flow_log_reward": flow_log_reward,
        "flow_reward": flow_reward,
        "normalization": asdict(normalization),
    }
