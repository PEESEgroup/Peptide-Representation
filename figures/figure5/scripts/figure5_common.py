from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIGROOT = ROOT / "figure5_revision"
DATA = FIGROOT / "data"
PLOTS = FIGROOT / "plots"
FINAL = FIGROOT / "final"
REPORTS = FIGROOT / "reports"
LOGS = FIGROOT / "logs"

AA = tuple("ACDEFGHIKLMNPQRSTVWY")
AA_SET = set(AA)
HYDROPHOBIC = set("AVILMFWY")
AROMATIC = set("FWY")
POSITIVE = set("KRH")
NEGATIVE = set("DE")
CHARGED = POSITIVE | NEGATIVE
POLAR = set("NQSTC")
SPECIAL = set("GP")

SURFACES = ["PE", "PP", "PET", "PVC", "NYLON", "PMMA"]
PAIRED_SURFACES = ["PE", "PP", "PET"]
SURFACE_FAMILY = {
    "PE": "hydrophobic polyolefin",
    "PP": "hydrophobic polyolefin",
    "PET": "ester-containing",
    "PMMA": "ester-containing",
    "PVC": "halogenated",
    "NYLON": "amide/H-bonding",
}
SURFACE_COLORS = {
    "PE": "#4477AA",
    "PP": "#66A61E",
    "PET": "#D95F02",
    "PVC": "#7570B3",
    "NYLON": "#E6AB02",
    "PMMA": "#1B9E77",
}
METHOD_COLORS = {
    "Random matched": "#B9B9B9",
    "Universal edit": "#4C78A8",
    "Surface-conditioned": "#72A6C8",
    "Conditional grammar": "#2A9D78",
}

TRAIN32_DIR = (
    ROOT
    / "seq2surface_runs_transf_6suf_real5d_train32_descriptor_aware_scmtp"
    / "k1_default"
)
TRAIN32_CONFIG = TRAIN32_DIR / "train32_config.json"
TRAIN32_CKPT = TRAIN32_DIR / "best_train32_model_calibrated.pt"
TRAIN32_PRED = TRAIN32_DIR / "predicted_scores_train32_k1_default.csv"
TRAIN32_SCRIPT = ROOT / "train_sequence_surface_baseline32_descriptor_aware_scmtp.py"
TRAIN32_INFER = (
    ROOT
    / "train32_inference_wrapper_package_v2_seqfeatfix"
    / "train32_inference_wrapper_package"
    / "scripts"
    / "infer_train32_candidates.py"
)
STAGE1_CKPT = (
    ROOT
    / "seq2surface_runs_transf_6suf_real5d_train17_v2_cached_stronger"
    / "stage1_best_adapter.pt"
)
SURFACE_DESC = ROOT / "sequence_surface_dataset_real5d_6surface_surface_descriptors.csv"
SURFACE_DESC_RAW = (
    ROOT / "sequence_surface_dataset_real5d_6surface_surface_descriptors_raw.csv"
)
PAIRED_SOURCE = (
    ROOT
    / "train35C64_PE_PP_PET_export_20260623_1121"
    / "tables"
    / "train35C64_PE_PP_PET_scores_raw_and_calibrated.csv"
)
FIG2A_EFFECTS = ROOT / "figure2_revision" / "data" / "fig2a_counterfactual_effects.parquet"
FIG2D_EFFECTS = ROOT / "figure2_revision" / "data" / "fig2d_counterfactual_effects.parquet"
FIG2A_EVIDENCE = ROOT / "figure2_revision" / "data" / "fig2a_residue_evidence.csv"
PARITY_REPORT = ROOT / "figure2_revision" / "logs" / "train32_parity_report.json"


def ensure_dirs() -> None:
    for path in [DATA, PLOTS, FINAL, REPORTS, LOGS]:
        path.mkdir(parents=True, exist_ok=True)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def region_for(position: int, length: int) -> str:
    if position == 1:
        return "N-terminal residue"
    if position == length:
        return "C-terminal residue"
    return "interior"


def sequence_properties(sequence: str) -> tuple[float, float, int]:
    seq = sequence.upper()
    # Fixed sequence-only bins used by the requested controlled CSE analysis.
    charge = float(sum(aa in POSITIVE for aa in seq) - sum(aa in NEGATIVE for aa in seq))
    hydro = float(sum(aa in HYDROPHOBIC for aa in seq) / len(seq))
    return charge, hydro, len(seq)


def local_motif_class(sequence: str, position: int) -> str:
    """Outcome-independent physicochemical class of a clipped 3-residue window."""
    seq = sequence.upper()
    idx = position - 1
    window = seq[max(0, idx - 1) : min(len(seq), idx + 2)]
    if sum(aa in AROMATIC for aa in window) >= 2:
        return "aromatic-rich"
    if sum(aa in HYDROPHOBIC for aa in window) >= 2:
        return "hydrophobic-rich"
    if sum(aa in CHARGED for aa in window) >= 2:
        return "charged-rich"
    if sum(aa in POLAR for aa in window) >= 2:
        return "polar-rich"
    return "mixed"

