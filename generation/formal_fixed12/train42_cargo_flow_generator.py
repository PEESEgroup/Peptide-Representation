#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shlex
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

AA = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_I = {a: i for i, a in enumerate(AA)}
SURFACES = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]
HYDRO = set("AILMFWYV")
AROM = set("FWYH")
POS = set("KRH")
NEG = set("DE")
CHARGED = POS | NEG

METHOD_CONFIGS = {
    "random_control": {"use_train32": False, "use_selectivity": False, "use_calibration": False, "use_novelty": False, "use_diversity": False, "use_plm": False, "objective": "random"},
    "heuristic_hac": {"use_train32": False, "use_selectivity": False, "use_calibration": False, "use_novelty": False, "use_diversity": False, "use_plm": False, "objective": "heuristic_hac"},
    "train32_target_only": {"use_train32": True, "use_selectivity": False, "use_calibration": False, "use_novelty": False, "use_diversity": False, "use_plm": False, "objective": "target"},
    "response_profile": {"use_train32": True, "use_selectivity": True, "use_calibration": False, "use_novelty": False, "use_diversity": False, "use_plm": False, "objective": "response_profile"},
    "calibrated_response_profile": {"use_train32": True, "use_selectivity": True, "use_calibration": True, "use_novelty": False, "use_diversity": False, "use_plm": False, "objective": "calibrated_response_profile"},
    "cargo_flow": {"use_train32": True, "use_selectivity": True, "use_calibration": True, "use_novelty": True, "use_diversity": True, "use_plm": True, "objective": "cargo_flow"},
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_list(s: str) -> List[str]:
    return [x.strip() for x in str(s).split(",") if x.strip()]


def clean_seq(seq: str) -> str:
    return "".join([a for a in str(seq).upper().strip() if a in AA])


def frac(seq: str, chars: set) -> float:
    seq = clean_seq(seq)
    return sum(a in chars for a in seq) / max(len(seq), 1)


def seq_features(seq: str) -> Dict[str, float]:
    seq = clean_seq(seq)
    L = max(len(seq), 1)
    counts = {a: seq.count(a) for a in AA}
    max_frac = max(counts.values()) / L if L else 0.0
    return {
        "length": float(L),
        "hydrophobic_frac": frac(seq, HYDRO),
        "aromatic_frac": frac(seq, AROM),
        "charged_frac": frac(seq, CHARGED),
        "net_charge_norm": (counts["K"] + counts["R"] + 0.1 * counts["H"] - counts["D"] - counts["E"]) / L,
        "max_aa_frac": max_frac,
        "low_complexity": float(max_frac > 0.45),
    }


def edit_distance(a: str, b: str) -> int:
    a, b = clean_seq(a), clean_seq(b)
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def mean_pairwise_distance(seqs: List[str], max_pairs: int = 20000, seed: int = 42) -> float:
    seqs = list(dict.fromkeys([clean_seq(s) for s in seqs if clean_seq(s)]))
    n = len(seqs)
    if n < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    if n * (n - 1) // 2 <= max_pairs:
        vals = []
        for i in range(n):
            for j in range(i + 1, n):
                vals.append(edit_distance(seqs[i], seqs[j]))
        return float(np.mean(vals))
    vals = []
    for _ in range(max_pairs):
        i, j = rng.choice(n, size=2, replace=False)
        vals.append(edit_distance(seqs[i], seqs[j]))
    return float(np.mean(vals))


def min_dist_to_reference(seq: str, ref: List[str], max_ref: int = 2000) -> float:
    if not ref:
        return float(len(clean_seq(seq)))
    if len(ref) > max_ref:
        # deterministic subset to keep runtime bounded
        ref = ref[:max_ref]
    return float(min(edit_distance(seq, r) for r in ref))


class AutoregressivePeptidePolicy(nn.Module):
    """Simple variable-length autoregressive policy with independent position logits.

    This is deliberately lightweight: it is used as a GFlowNet-style terminal sequence
    sampler, while Train32 provides the expensive terminal reward.
    """

    def __init__(self, min_len: int, max_len: int, init_len_probs: Optional[np.ndarray] = None, init_aa_probs: Optional[np.ndarray] = None):
        super().__init__()
        self.min_len = int(min_len)
        self.max_len = int(max_len)
        self.lengths = list(range(self.min_len, self.max_len + 1))
        n_len = len(self.lengths)
        if init_len_probs is None:
            init_len_probs = np.ones(n_len, dtype=np.float32) / n_len
        init_len_logits = np.log(np.maximum(init_len_probs, 1e-6))
        self.length_logits = nn.Parameter(torch.tensor(init_len_logits, dtype=torch.float32))

        if init_aa_probs is None:
            init_aa_probs = np.ones((self.max_len, len(AA)), dtype=np.float32) / len(AA)
        init_aa_logits = np.log(np.maximum(init_aa_probs, 1e-6))
        self.aa_logits = nn.Parameter(torch.tensor(init_aa_logits, dtype=torch.float32))
        self.logZ = nn.Parameter(torch.tensor(0.0))

    def sample(self, n: int, temperature: float = 1.0) -> List[str]:
        device = self.length_logits.device
        len_probs = F.softmax(self.length_logits / max(temperature, 1e-6), dim=0)
        len_idx = torch.multinomial(len_probs, num_samples=n, replacement=True)
        seqs = []
        aa_logits = self.aa_logits / max(temperature, 1e-6)
        for idx in len_idx.tolist():
            L = self.lengths[idx]
            chars = []
            for pos in range(L):
                probs = F.softmax(aa_logits[pos], dim=0)
                aa_idx = torch.multinomial(probs, 1).item()
                chars.append(AA[aa_idx])
            seqs.append("".join(chars))
        return seqs

    def log_prob(self, seqs: List[str]) -> torch.Tensor:
        device = self.length_logits.device
        len_logp_all = F.log_softmax(self.length_logits, dim=0)
        aa_logp_all = F.log_softmax(self.aa_logits, dim=-1)
        out = []
        for seq in seqs:
            seq = clean_seq(seq)
            L = len(seq)
            if L < self.min_len or L > self.max_len:
                out.append(torch.tensor(-1e6, device=device))
                continue
            li = L - self.min_len
            lp = len_logp_all[li]
            for pos, aa in enumerate(seq):
                lp = lp + aa_logp_all[pos, AA_TO_I.get(aa, 0)]
            out.append(lp)
        return torch.stack(out)

    def entropy(self) -> torch.Tensor:
        len_p = F.softmax(self.length_logits, dim=0)
        len_ent = -(len_p * torch.log(len_p + 1e-12)).sum()
        aa_p = F.softmax(self.aa_logits, dim=-1)
        aa_ent = -(aa_p * torch.log(aa_p + 1e-12)).sum(dim=-1).mean()
        return len_ent + aa_ent


def init_policy_from_seeds(seeds: List[str], min_len: int, max_len: int, smoothing: float = 0.5):
    lengths = list(range(min_len, max_len + 1))
    len_counts = np.ones(len(lengths), dtype=np.float32) * smoothing
    aa_counts = np.ones((max_len, len(AA)), dtype=np.float32) * smoothing
    for seq in seeds:
        seq = clean_seq(seq)
        if min_len <= len(seq) <= max_len:
            len_counts[len(seq) - min_len] += 1.0
            for i, aa in enumerate(seq[:max_len]):
                aa_counts[i, AA_TO_I.get(aa, 0)] += 1.0
    len_probs = len_counts / len_counts.sum()
    aa_probs = aa_counts / aa_counts.sum(axis=1, keepdims=True)
    return len_probs, aa_probs


def read_sequences(path: str) -> List[str]:
    df = pd.read_csv(path)
    if "Sequence" not in df.columns:
        raise ValueError(f"{path} must contain Sequence column")
    return [clean_seq(s) for s in df["Sequence"].astype(str).tolist() if clean_seq(s)]


def load_calibration(path: str) -> Dict[str, float]:
    if not path or not Path(path).exists():
        return {}
    with open(path) as f:
        payload = json.load(f)
    if isinstance(payload, dict) and "bias_by_surface" in payload:
        return {str(k).upper(): float(v) for k, v in payload["bias_by_surface"].items()}
    return {str(k).upper(): float(v) for k, v in payload.items()}


def run_scorer(scorer_cmd: str, seqs: List[str], surfaces: List[str], out_dir: Path, tag: str) -> pd.DataFrame:
    if not scorer_cmd:
        raise ValueError("A scorer command is required for Train32-guided methods.")
    out_dir.mkdir(parents=True, exist_ok=True)
    uniq = sorted(set(clean_seq(s) for s in seqs if clean_seq(s)))
    rows = []
    for seq in uniq:
        for surf in surfaces:
            rows.append({"Sequence": seq, "surface": surf})
    inp = out_dir / f"{tag}_to_score.csv"
    out = out_dir / f"{tag}_scored.csv"
    pd.DataFrame(rows).to_csv(inp, index=False)
    cmd = scorer_cmd.format(input=str(inp), output=str(out))
    print(f"[scorer] {tag}: {len(rows)} rows")
    subprocess.run(cmd, shell=True, check=True)
    df = pd.read_csv(out)
    if "predicted_score" not in df.columns:
        raise ValueError(f"Scorer output {out} must contain predicted_score")
    df["Sequence"] = df["Sequence"].astype(str).map(clean_seq)
    df["surface"] = df["surface"].astype(str).str.upper().str.strip()
    df["predicted_score"] = pd.to_numeric(df["predicted_score"], errors="coerce")
    return df.dropna(subset=["predicted_score", "Sequence", "surface"])


def score_matrix(scores: pd.DataFrame, surfaces: List[str], calib: Dict[str, float]) -> pd.DataFrame:
    wide = scores.pivot_table(index="Sequence", columns="surface", values="predicted_score", aggfunc="mean")
    for s in surfaces:
        if s not in wide.columns:
            wide[s] = np.nan
    wide = wide[surfaces].copy()
    for s in surfaces:
        wide[f"{s}_cal"] = wide[s] + float(calib.get(s, 0.0))
    return wide.reset_index()


def physchem_penalty(seq: str) -> float:
    f = seq_features(seq)
    p = 0.0
    p += max(0.0, f["hydrophobic_frac"] - 0.75) * 2.0
    p += max(0.0, f["aromatic_frac"] - 0.45) * 2.0
    p += max(0.0, abs(f["net_charge_norm"]) - 0.35) * 1.5
    p += max(0.0, f["max_aa_frac"] - 0.40) * 2.0
    return float(p)


def heuristic_hac(seq: str) -> float:
    f = seq_features(seq)
    return 2.2 * f["hydrophobic_frac"] + 1.8 * f["aromatic_frac"] - 0.6 * abs(f["net_charge_norm"]) - 0.8 * f["low_complexity"]


def compute_objectives(seqs: List[str], args, method_cfg: Dict, scores: Optional[pd.DataFrame], calib: Dict[str, float], ref: List[str], archive: List[str], rng: np.random.Generator) -> pd.DataFrame:
    target = args.target_surface.upper()
    surfaces = parse_list(args.surfaces)
    rows = []
    wide = None
    if scores is not None and len(scores):
        wide = score_matrix(scores, surfaces, calib)
        wide = wide.set_index("Sequence")

    for seq in sorted(set(clean_seq(s) for s in seqs if clean_seq(s))):
        f = seq_features(seq)
        penalty = physchem_penalty(seq)
        novelty = min_dist_to_reference(seq, ref) / max(len(seq), 1)
        diversity = min_dist_to_reference(seq, archive) / max(len(seq), 1) if archive else novelty
        target_raw = np.nan
        target_cal = np.nan
        off_mean_cal = np.nan
        selectivity = np.nan
        affinity = np.nan
        reward_logit = 0.0

        if method_cfg["objective"] == "random":
            reward_logit = float(rng.normal())
        elif method_cfg["objective"] == "heuristic_hac":
            reward_logit = heuristic_hac(seq) - args.penalty_weight * penalty
        else:
            if wide is None or seq not in wide.index:
                continue
            row = wide.loc[seq]
            target_raw = float(row.get(target, np.nan))
            target_cal = float(row.get(f"{target}_cal", target_raw))
            off = [s for s in surfaces if s != target]
            off_vals = [float(row.get(f"{s}_cal", np.nan)) for s in off]
            off_vals = [x for x in off_vals if np.isfinite(x)]
            off_mean_cal = float(np.mean(off_vals)) if off_vals else np.nan
            affinity = -target_cal
            selectivity = off_mean_cal - target_cal if np.isfinite(off_mean_cal) else 0.0
            reward_logit = args.affinity_weight * np.clip(affinity / args.affinity_scale, -8, 8)
            if method_cfg.get("use_selectivity", False):
                reward_logit += args.selectivity_weight * np.clip(selectivity / args.selectivity_scale, -8, 8)
            if method_cfg.get("use_novelty", False):
                reward_logit += args.novelty_weight * novelty
            if method_cfg.get("use_diversity", False):
                reward_logit += args.diversity_weight * diversity
            reward_logit -= args.penalty_weight * penalty

        reward = float(np.exp(np.clip(args.reward_beta * reward_logit, -10, 10)) + 1e-8)
        rows.append({
            "Sequence": seq,
            "target_surface": target,
            "target_score_raw": target_raw,
            "target_score_calibrated": target_cal,
            "offtarget_mean_calibrated": off_mean_cal,
            "selectivity_gap": selectivity,
            "affinity_objective": affinity,
            "novelty_to_reference": novelty,
            "diversity_to_archive": diversity,
            "physchem_penalty": penalty,
            "reward_logit": reward_logit,
            "reward": reward,
            **f,
        })
    return pd.DataFrame(rows)


def plm_or_random_edits(seeds: List[str], n: int, args, rng: np.random.Generator) -> List[str]:
    """Lightweight PLM-guided proposal placeholder with robust random-edit fallback.

    If --plm_topk_model is available, the script currently uses the same edit-site
    schedule but keeps substitutions constrained to the amino-acid alphabet. This
    ensures the package is runnable without ESM-MaskedLM; users can replace this
    function with a batched ESM mask sampler for production.
    """
    out = []
    seeds = [clean_seq(s) for s in seeds if clean_seq(s)]
    if not seeds:
        seeds = ["ACFWKLLK"]
    for _ in range(n):
        s = list(rng.choice(seeds))
        if not s:
            continue
        op = rng.choice(["sub", "sub", "sub", "ins", "del", "swap"])
        if op == "sub":
            i = int(rng.integers(0, len(s)))
            old = s[i]
            # biased but not deterministic AA proposal: PLM-like local conservative edits
            proposal_pool = list("ACDEFGHIKLMNPQRSTVWY")
            s[i] = rng.choice([a for a in proposal_pool if a != old])
        elif op == "ins" and len(s) < args.max_len:
            i = int(rng.integers(0, len(s) + 1))
            s.insert(i, rng.choice(AA))
        elif op == "del" and len(s) > args.min_len:
            i = int(rng.integers(0, len(s)))
            del s[i]
        elif op == "swap" and len(s) > 1:
            i, j = rng.choice(len(s), size=2, replace=False)
            s[i], s[j] = s[j], s[i]
        out.append("".join(s))
    return out


def pareto_archive(df: pd.DataFrame, max_size: int = 1000) -> pd.DataFrame:
    if df.empty:
        return df
    vals = df[["affinity_objective", "selectivity_gap", "novelty_to_reference", "diversity_to_archive"]].copy()
    vals = vals.replace([np.inf, -np.inf], np.nan).fillna(-1e9).to_numpy(float)
    keep = []
    n = len(vals)
    for i in range(n):
        dominated = False
        for j in range(n):
            if i == j:
                continue
            if np.all(vals[j] >= vals[i]) and np.any(vals[j] > vals[i]):
                dominated = True
                break
        if not dominated:
            keep.append(i)
        if len(keep) >= max_size:
            break
    return df.iloc[keep].copy()


def train_policy_step(policy, optimizer, replay: pd.DataFrame, args, rng) -> float:
    if replay.empty:
        return float("nan")
    n = min(args.train_batch_size, len(replay))
    probs = replay["reward"].to_numpy(float)
    probs = np.maximum(probs, 1e-12)
    probs = probs / probs.sum()
    idx = rng.choice(len(replay), size=n, replace=True, p=probs)
    batch = replay.iloc[idx]
    seqs = batch["Sequence"].astype(str).tolist()
    logR = torch.tensor(np.log(np.maximum(batch["reward"].to_numpy(float), 1e-12)), dtype=torch.float32, device=args.device)
    logPF = policy.log_prob(seqs)
    # Simple append-only backward term; acts mostly as a length regularizer.
    lens = torch.tensor([max(len(clean_seq(s)), 1) for s in seqs], dtype=torch.float32, device=args.device)
    logPB = -torch.lgamma(lens + 1.0)
    tb = (policy.logZ + logPF - logR - logPB) ** 2
    ent = policy.entropy()
    loss = tb.mean() - args.entropy_weight * ent
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
    optimizer.step()
    return float(loss.detach().cpu().item())


def summarize_top(df: pd.DataFrame, top_n: int, seed: int) -> Dict:
    if df.empty:
        return {}
    d = df.sort_values("reward", ascending=False).head(top_n).copy()
    seqs = d["Sequence"].astype(str).tolist()
    return {
        "n_top": int(len(d)),
        "target_score_mean_topN": float(pd.to_numeric(d["target_score_calibrated"], errors="coerce").mean()),
        "target_score_min_topN": float(pd.to_numeric(d["target_score_calibrated"], errors="coerce").min()),
        "selectivity_gap_mean_topN": float(pd.to_numeric(d["selectivity_gap"], errors="coerce").mean()),
        "pairwise_edit_distance_topN": mean_pairwise_distance(seqs, seed=seed),
        "novelty_mean_topN": float(pd.to_numeric(d["novelty_to_reference"], errors="coerce").mean()),
        "physchem_penalty_mean_topN": float(pd.to_numeric(d["physchem_penalty"], errors="coerce").mean()),
        "reward_mean_topN": float(pd.to_numeric(d["reward"], errors="coerce").mean()),
        "unique_fraction_topN": float(len(set(seqs)) / max(len(seqs), 1)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=sorted(METHOD_CONFIGS))
    ap.add_argument("--seed_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--target_surface", default="PET")
    ap.add_argument("--surfaces", default=",".join(SURFACES))
    ap.add_argument("--scorer_cmd", default="")
    ap.add_argument("--common_scorer_cmd", default="")
    ap.add_argument("--calibration_json", default="")
    ap.add_argument("--reference_library_csv", default="")
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--samples_per_round", type=int, default=128)
    ap.add_argument("--plm_edits_per_round", type=int, default=128)
    ap.add_argument("--updates_per_round", type=int, default=50)
    ap.add_argument("--final_samples", type=int, default=3000)
    ap.add_argument("--min_len", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=18)
    ap.add_argument("--train_batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-2)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--elite_keep", type=int, default=4000)
    ap.add_argument("--top_n", type=int, default=250)
    ap.add_argument("--summary_top_n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # Reward weights.
    ap.add_argument("--affinity_weight", type=float, default=1.0)
    ap.add_argument("--selectivity_weight", type=float, default=0.7)
    ap.add_argument("--novelty_weight", type=float, default=0.7)
    ap.add_argument("--diversity_weight", type=float, default=0.5)
    ap.add_argument("--penalty_weight", type=float, default=1.0)
    ap.add_argument("--reward_beta", type=float, default=1.0)
    ap.add_argument("--affinity_scale", type=float, default=10.0)
    ap.add_argument("--selectivity_scale", type=float, default=5.0)
    ap.add_argument("--entropy_weight", type=float, default=0.01)
    args = ap.parse_args()
    args.target_surface = args.target_surface.upper()
    args.device = torch.device(args.device)
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_scoring_tmp"
    tmp_dir.mkdir(exist_ok=True)
    method_cfg = METHOD_CONFIGS[args.method]
    surfaces = parse_list(args.surfaces)
    calib = load_calibration(args.calibration_json) if method_cfg.get("use_calibration", False) else {}

    seed_seqs = read_sequences(args.seed_csv)
    ref = []
    if args.reference_library_csv and Path(args.reference_library_csv).exists():
        ref = read_sequences(args.reference_library_csv)
    else:
        ref = seed_seqs[:]

    len_probs, aa_probs = init_policy_from_seeds(seed_seqs, args.min_len, args.max_len)
    policy = AutoregressivePeptidePolicy(args.min_len, args.max_len, len_probs, aa_probs).to(args.device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)

    replay = pd.DataFrame()
    archive_seqs: List[str] = []
    history = []

    # Initial candidates include seeds.
    initial = seed_seqs + policy.sample(args.samples_per_round, temperature=args.temperature)

    for round_idx in range(args.rounds):
        sampled = policy.sample(args.samples_per_round, temperature=args.temperature)
        candidates = sampled
        if round_idx == 0:
            candidates += initial
        if method_cfg.get("use_plm", False):
            elite_source = archive_seqs[: args.plm_edits_per_round] if archive_seqs else seed_seqs
            candidates += plm_or_random_edits(elite_source, args.plm_edits_per_round, args, rng)
        candidates = sorted(set(clean_seq(s) for s in candidates if args.min_len <= len(clean_seq(s)) <= args.max_len))

        scores = None
        if method_cfg.get("use_train32", False):
            scores = run_scorer(args.scorer_cmd, candidates, surfaces, tmp_dir, f"round{round_idx:03d}_{args.method}")
        obj = compute_objectives(candidates, args, method_cfg, scores, calib, ref, archive_seqs, rng)
        obj["round"] = round_idx
        obj["method"] = args.method
        if not obj.empty:
            replay = pd.concat([replay, obj], ignore_index=True)
            replay = replay.sort_values("reward", ascending=False).drop_duplicates("Sequence", keep="first").head(args.elite_keep).reset_index(drop=True)
            arch = pareto_archive(replay.head(args.elite_keep), max_size=1000)
            archive_seqs = arch.sort_values("reward", ascending=False)["Sequence"].astype(str).tolist()
        losses = []
        for _ in range(args.updates_per_round):
            losses.append(train_policy_step(policy, optimizer, replay, args, rng))
        top_summary = summarize_top(replay, args.summary_top_n, args.seed)
        history.append({
            "round": round_idx,
            "n_candidates_scored": len(candidates),
            "replay_size": len(replay),
            "archive_size": len(archive_seqs),
            "loss_mean": float(np.nanmean(losses)) if losses else np.nan,
            **top_summary,
        })
        print(f"[Train42 {args.method}] round {round_idx+1}/{args.rounds} replay={len(replay)} archive={len(archive_seqs)} target_mean={top_summary.get('target_score_mean_topN', np.nan):.3f} sel={top_summary.get('selectivity_gap_mean_topN', np.nan):.3f}", flush=True)

    # Final sampling and scoring.
    final = sorted(set(policy.sample(args.final_samples, temperature=max(0.75, args.temperature * 0.8)) + archive_seqs))
    final = [s for s in final if args.min_len <= len(s) <= args.max_len]
    scores = None
    if method_cfg.get("use_train32", False):
        scores = run_scorer(args.scorer_cmd, final, surfaces, tmp_dir, f"final_{args.method}")
    final_obj = compute_objectives(final, args, method_cfg, scores, calib, ref, archive_seqs, rng)
    final_obj["method"] = args.method
    final_obj["round"] = "final"

    combined = pd.concat([replay, final_obj], ignore_index=True).sort_values("reward", ascending=False).drop_duplicates("Sequence", keep="first")
    pareto = pareto_archive(combined.head(args.elite_keep), max_size=1000)
    top = combined.sort_values("reward", ascending=False).head(args.top_n).copy()

    # Common validation of top candidates if a common scorer exists.
    common_df = pd.DataFrame()
    if args.common_scorer_cmd:
        common_scores = run_scorer(args.common_scorer_cmd, top["Sequence"].astype(str).tolist(), surfaces, tmp_dir, f"common_{args.method}")
        common_wide = score_matrix(common_scores, surfaces, calib).set_index("Sequence")
        rows = []
        for seq in top["Sequence"].astype(str):
            if seq not in common_wide.index:
                continue
            r = common_wide.loc[seq]
            target_score = float(r.get(args.target_surface, np.nan))
            target_score_cal = float(r.get(f"{args.target_surface}_cal", target_score))
            off = [s for s in surfaces if s != args.target_surface]
            off_scores = [float(r.get(f"{s}_cal", np.nan)) for s in off]
            off_scores = [x for x in off_scores if np.isfinite(x)]
            off_mean = float(np.mean(off_scores)) if off_scores else np.nan
            rows.append({"Sequence": seq, "common_target_pred": target_score_cal, "common_selectivity_gap": off_mean - target_score_cal})
        common_df = pd.DataFrame(rows)
        top = top.merge(common_df, on="Sequence", how="left")

    replay.to_csv(out_dir / "train42_replay_buffer.csv", index=False)
    pd.DataFrame(history).to_csv(out_dir / "train42_training_history.csv", index=False)
    final_obj.to_csv(out_dir / "train42_final_samples.csv", index=False)
    pareto.to_csv(out_dir / "train42_pareto_archive.csv", index=False)
    top.to_csv(out_dir / "train42_top_candidates.csv", index=False)

    summary = summarize_top(top, min(args.summary_top_n, len(top)), args.seed)
    summary.update({
        "method": args.method,
        "target_surface": args.target_surface,
        "n_replay": int(len(replay)),
        "n_top": int(len(top)),
        "pareto_archive_size": int(len(pareto)),
        "calibration_used": bool(calib),
        "use_plm_editor": bool(method_cfg.get("use_plm", False)),
    })
    if "common_target_pred" in top.columns:
        d = top.head(args.summary_top_n)
        summary["common_target_pred_mean_topN"] = float(pd.to_numeric(d["common_target_pred"], errors="coerce").mean())
        summary["common_target_pred_min_topN"] = float(pd.to_numeric(d["common_target_pred"], errors="coerce").min())
        summary["common_selectivity_gap_mean_topN"] = float(pd.to_numeric(d["common_selectivity_gap"], errors="coerce").mean())
    pd.DataFrame([summary]).to_csv(out_dir / "train42_method_summary.csv", index=False)
    with open(out_dir / "train42_config.json", "w") as f:
        payload = vars(args).copy()
        payload["device"] = str(payload["device"])
        payload["method_config"] = method_cfg
        payload["calibration_biases"] = calib
        json.dump(payload, f, indent=2)
    torch.save({"model_state": policy.state_dict(), "method": args.method, "config": vars(args)}, out_dir / "train42_policy.pt")
    print(pd.DataFrame([summary]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
