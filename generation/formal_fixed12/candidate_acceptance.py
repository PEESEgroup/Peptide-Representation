#!/usr/bin/env python3
"""Shared strict, online acceptance checks for fixed-length candidate collection."""
from __future__ import annotations

import csv
import itertools
from collections import Counter
from pathlib import Path

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
ALPHABET_SET = set(ALPHABET)
HYDROPHOBIC = set("AILMFWYV")
AROMATIC = set("FWY")


def normalize(sequence: str) -> str:
    return str(sequence).strip().upper()


def maximum_run(sequence: str) -> int:
    return max((sum(1 for _ in group) for _, group in itertools.groupby(sequence)), default=0)


def load_training_hash(path: Path) -> set[str]:
    sequences: set[str] = set()
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if "Sequence" not in (reader.fieldnames or []):
            raise ValueError(f"{path} lacks Sequence")
        for row in reader:
            sequence = normalize(row["Sequence"])
            if len(sequence) == 12 and set(sequence) <= ALPHABET_SET:
                sequences.add(sequence)
    return sequences


def load_previous_md_hash(path: Path) -> set[str]:
    sequences: set[str] = set()
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"sequence", "exclude_from_confirmatory"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"{path} lacks {sorted(required)}")
        for row in reader:
            if row["exclude_from_confirmatory"].strip().lower() in {"1", "true", "yes", "y"}:
                sequences.add(normalize(row["sequence"]))
    return sequences


class CandidateAcceptance:
    """Candidate-centric strict checks, including 12 x 19 neighbor queries."""

    criteria = (
        "exact_length_12",
        "canonical_alphabet",
        "no_cys",
        "histidine_le_1",
        "proline_le_1",
        "homopolymer_run_le_2",
        "sidechain_charge_range",
        "hydrophobic_fraction_range",
        "aromatic_fraction_range",
        "not_previous_md",
        "not_exact_training",
        "not_one_mutant_training",
        "unique_within_source",
    )

    def __init__(self, training: set[str], previous_md: set[str]):
        self.training = training
        self.previous_md = previous_md
        self.seen: set[str] = set()
        self.rejections: Counter[str] = Counter()
        self.exact_training_count = 0
        self.one_mutant_training_count = 0

    def one_mutant_hit(self, sequence: str) -> bool:
        return any(
            sequence[:position] + residue + sequence[position + 1 :] in self.training
            for position, original in enumerate(sequence)
            for residue in ALPHABET
            if residue != original
        )

    def evaluate(self, raw_sequence: str) -> tuple[bool, str, dict[str, bool]]:
        sequence = normalize(raw_sequence)
        length_ok = len(sequence) == 12
        alphabet_ok = set(sequence) <= ALPHABET_SET
        charge = sequence.count("K") + sequence.count("R") - sequence.count("D") - sequence.count("E")
        hydro = sum(residue in HYDROPHOBIC for residue in sequence) / max(len(sequence), 1)
        aromatic = sum(residue in AROMATIC for residue in sequence) / max(len(sequence), 1)
        exact = length_ok and alphabet_ok and sequence in self.training
        one_mutant = length_ok and alphabet_ok and not exact and self.one_mutant_hit(sequence)
        checks = {
            "exact_length_12": length_ok,
            "canonical_alphabet": alphabet_ok,
            "no_cys": "C" not in sequence,
            "histidine_le_1": sequence.count("H") <= 1,
            "proline_le_1": sequence.count("P") <= 1,
            "homopolymer_run_le_2": maximum_run(sequence) <= 2,
            "sidechain_charge_range": -1 <= charge <= 2,
            "hydrophobic_fraction_range": 0.25 <= hydro <= 0.60,
            "aromatic_fraction_range": 0.08 <= aromatic <= 0.42,
            "not_previous_md": sequence not in self.previous_md,
            "not_exact_training": not exact,
            "not_one_mutant_training": not one_mutant,
            "unique_within_source": sequence not in self.seen,
        }
        if exact:
            self.exact_training_count += 1
        if one_mutant:
            self.one_mutant_training_count += 1
        first_failure = next((criterion for criterion in self.criteria if not checks[criterion]), "")
        if first_failure:
            self.rejections[first_failure] += 1
            return False, first_failure, checks
        self.seen.add(sequence)
        return True, "", checks
