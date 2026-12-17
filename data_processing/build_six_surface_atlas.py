import pandas as pd
from pathlib import Path

# =========================
# Build a 6-surface peptide-surface dataset with literature-informed Real-5D descriptors
# Surfaces: PE, PP, PET, PVC, NYLON, PMMA
# Note: PS is intentionally excluded.
# =========================

# Base directory of this script. This makes the script robust when it is placed
# in the same folder as the CSV files, or when data files are placed under ./data2.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path('data2')

# =========================
# Input data paths
# The script will use the first existing path for each surface.
# This supports both uploaded filenames, e.g. PE(2).csv, and clean names, e.g. data2/PE.csv.
# =========================
SURFACE_INPUT_CANDIDATES = {
    'PE': [
        DATA_DIR / 'PE.csv',
        Path('PE.csv'),
        Path('PE(2).csv'),
        BASE_DIR / 'PE.csv',
        BASE_DIR / 'PE(2).csv',
    ],
    'PP': [
        DATA_DIR / 'PP.csv',
        Path('PP.csv'),
        Path('PP(2).csv'),
        BASE_DIR / 'PP.csv',
        BASE_DIR / 'PP(2).csv',
    ],
    'PET': [
        DATA_DIR / 'PET.csv',
        Path('PET.csv'),
        Path('PET(2).csv'),
        BASE_DIR / 'PET.csv',
        BASE_DIR / 'PET(2).csv',
    ],
    'PVC': [
        DATA_DIR / 'PVC.csv',
        Path('PVC.csv'),
        BASE_DIR / 'PVC.csv',
    ],
    'NYLON': [
        DATA_DIR / 'Nylon.csv',
        DATA_DIR / 'NYLON.csv',
        DATA_DIR / 'Nylon66.csv',
        DATA_DIR / 'Nylon_66.csv',
        Path('Nylon.csv'),
        Path('NYLON.csv'),
        Path('Nylon66.csv'),
        Path('Nylon_66.csv'),
        BASE_DIR / 'Nylon.csv',
        BASE_DIR / 'NYLON.csv',
        BASE_DIR / 'Nylon66.csv',
        BASE_DIR / 'Nylon_66.csv',
    ],
    'PMMA': [
        DATA_DIR / 'PMMA.csv',
        Path('PMMA.csv'),
        BASE_DIR / 'PMMA.csv',
    ],
}

# Output dataset with literature-informed 5D surface descriptors
OUTPUT_PATH = Path('sequence_surface_dataset_real5d_6surface.csv')

# =========================
# Literature-informed Real-5D surface descriptors
#
# Descriptor order:
# 1) surface_energy_dispersion_norm: dispersive surface energy component, normalized by 40 mN/m
# 2) surface_energy_polar_norm: polar surface energy component, normalized by 15 mN/m
# 3) hsp_deltaD_norm: Hansen dispersion parameter, normalized by 25
# 4) hsp_deltaP_norm: Hansen polar parameter, normalized by 20
# 5) hsp_deltaH_norm: Hansen hydrogen-bonding parameter, normalized by 20
#
# Normalization:
#   gamma_d_norm = gamma_d / 40
#   gamma_p_norm = gamma_p / 15
#   hsp_deltaD_norm = deltaD / 25
#   hsp_deltaP_norm = deltaP / 20
#   hsp_deltaH_norm = deltaH / 20
#
# Notes:
# - HSP values are representative literature values and should be treated as indicative descriptors.
# - Surface-energy components depend on surface preparation, aging, roughness, and measurement method.
# - PMMA uses the archived nominal pair. Its primary source and label units remain unverified.
# =========================
SURFACE_FEATURE_COLUMNS = [
    'surface_energy_dispersion_norm',
    'surface_energy_polar_norm',
    'hsp_deltaD_norm',
    'hsp_deltaP_norm',
    'hsp_deltaH_norm',
]

# Raw reference values retained for transparency.
# Units:
#   gamma_d, gamma_p: mN/m or mJ/m^2
#   HSP values: MPa^0.5
# PS is intentionally removed from this dictionary.
RAW_SURFACE_VALUES = {
    # gamma_d, gamma_p, deltaD, deltaP, deltaH
    'PE':    {'gamma_d': 35.7, 'gamma_p': 0.0, 'deltaD': 16.9, 'deltaP': 0.8,  'deltaH': 2.8},
    'PP':    {'gamma_d': 30.1, 'gamma_p': 0.0, 'deltaD': 18.0, 'deltaP': 0.0,  'deltaH': 1.0},
    'PET':   {'gamma_d': 35.6, 'gamma_p': 9.0, 'deltaD': 18.2, 'deltaP': 6.4,  'deltaH': 6.6},
    'PVC':   {'gamma_d': 37.4, 'gamma_p': 2.8, 'deltaD': 19.2, 'deltaP': 7.9,  'deltaH': 3.4},
    'NYLON': {'gamma_d': 36.3, 'gamma_p': 9.8, 'deltaD': 17.4, 'deltaP': 9.9,  'deltaH': 14.6},
    'PMMA':  {'gamma_d': 27.0, 'gamma_p': 9.0, 'deltaD': 18.6, 'deltaP': 10.5, 'deltaH': 5.1},
}


def normalize_surface_values(raw_values: dict) -> dict:
    features = {}
    for surface, v in raw_values.items():
        features[surface] = [
            round(v['gamma_d'] / 40.0, 3),
            round(v['gamma_p'] / 15.0, 3),
            round(v['deltaD'] / 25.0, 3),
            round(v['deltaP'] / 20.0, 3),
            round(v['deltaH'] / 20.0, 3),
        ]
    return features


SURFACE_FEATURES = normalize_surface_values(RAW_SURFACE_VALUES)

# =========================
# Optional parameters
# =========================
TOP_K_PER_SURFACE = None        # e.g. 100000
SAMPLE_PER_SURFACE = None       # e.g. 50000
RANDOM_SEED = 42


def resolve_input_path(surface_name: str) -> Path:
    candidates = SURFACE_INPUT_CANDIDATES[surface_name]
    for path in candidates:
        if path.exists():
            return path
    candidate_list = '\n'.join(str(p) for p in candidates)
    raise FileNotFoundError(
        f'Cannot find input file for {surface_name}. Tried:\n{candidate_list}'
    )


def standardize_surface_df(df: pd.DataFrame, surface_name: str) -> pd.DataFrame:
    """
    Standardize different raw formats into a long-format table:
    ['Sequence', 'Score', 'surface'] + SURFACE_FEATURE_COLUMNS.
    """

    candidate_sequence_cols = ['Sequence', 'Short Sequence', 'sequence', 'seq']
    candidate_score_cols = ['Score', 'NET_E', 'score', 'net_e']

    sequence_col = None
    score_col = None

    for col in candidate_sequence_cols:
        if col in df.columns:
            sequence_col = col
            break

    for col in candidate_score_cols:
        if col in df.columns:
            score_col = col
            break

    if sequence_col is None or score_col is None:
        raise ValueError(
            f'Cannot find valid sequence/score columns for {surface_name}. '
            f'Found columns: {list(df.columns)}'
        )

    out = df[[sequence_col, score_col]].copy()
    out.columns = ['Sequence', 'Score']

    # Keep missing identifiers missing. Stringifying NaN would create the peptide NAN.
    out['Sequence'] = out['Sequence'].astype('string').str.strip().str.upper()
    out['Score'] = pd.to_numeric(out['Score'], errors='coerce')

    out = out.dropna(subset=['Sequence', 'Score'])
    out = out[out['Sequence'] != '']

    valid_aas = set('ACDEFGHIKLMNPQRSTVWY')
    out = out[out['Sequence'].apply(lambda s: set(s).issubset(valid_aas))]

    out['surface'] = surface_name

    feats = SURFACE_FEATURES[surface_name]
    for col, val in zip(SURFACE_FEATURE_COLUMNS, feats):
        out[col] = float(val)

    return out.reset_index(drop=True)


def read_surface_csv(surface_name: str) -> pd.DataFrame:
    path = resolve_input_path(surface_name)
    print(f'Reading {surface_name}: {path}')
    df = pd.read_csv(path)
    return standardize_surface_df(df, surface_name)


def main():
    # PS is intentionally excluded.
    surfaces = ['PE', 'PP', 'PET', 'PVC', 'NYLON', 'PMMA']

    frames = [read_surface_csv(surface) for surface in surfaces]

    processed = []

    for surface_name, df in zip(surfaces, frames):
        # Keep the best score for each sequence within each surface.
        # PepBD-like energy score: lower is better, so ascending=True keeps the most favorable score.
        before = len(df)
        df = (
            df.sort_values('Score', ascending=True)
              .drop_duplicates(subset='Sequence', keep='first')
              .reset_index(drop=True)
        )
        after_dedup = len(df)

        if TOP_K_PER_SURFACE is not None:
            df = df.head(TOP_K_PER_SURFACE)

        if SAMPLE_PER_SURFACE is not None:
            n = min(SAMPLE_PER_SURFACE, len(df))
            df = df.sample(n=n, random_state=RANDOM_SEED).reset_index(drop=True)

        print(f'{surface_name}: {before} rows -> {after_dedup} unique sequences -> {len(df)} final rows')
        processed.append(df)

    merged = pd.concat(processed, ignore_index=True)
    merged = merged.sort_values(['surface', 'Score'], ascending=[True, True]).reset_index(drop=True)

    merged.to_csv(OUTPUT_PATH, index=False)

    wide_path = OUTPUT_PATH.with_name(OUTPUT_PATH.stem + '_wide.csv')
    wide = merged.pivot_table(index='Sequence', columns='surface', values='Score', aggfunc='min')
    wide.to_csv(wide_path)

    descriptor_path = OUTPUT_PATH.with_name(OUTPUT_PATH.stem + '_surface_descriptors.csv')
    descriptor_df = pd.DataFrame.from_dict(
        SURFACE_FEATURES,
        orient='index',
        columns=SURFACE_FEATURE_COLUMNS,
    ).reset_index().rename(columns={'index': 'surface'})

    raw_descriptor_path = OUTPUT_PATH.with_name(OUTPUT_PATH.stem + '_surface_descriptors_raw.csv')
    raw_descriptor_df = pd.DataFrame.from_dict(
        RAW_SURFACE_VALUES,
        orient='index',
    ).reset_index().rename(columns={'index': 'surface'})

    descriptor_df.to_csv(descriptor_path, index=False)
    raw_descriptor_df.to_csv(raw_descriptor_path, index=False)

    print('\nSaved merged dataset to:', OUTPUT_PATH)
    print('Shape:', merged.shape)

    print('\nSurface descriptor columns:')
    print(SURFACE_FEATURE_COLUMNS)

    print('\nNormalized surface descriptors:')
    print(descriptor_df)

    print('\nRaw surface descriptor values:')
    print(raw_descriptor_df)

    print('\nSamples per surface:')
    print(merged.groupby('surface').size())

    print('\nScore summary by surface:')
    print(merged.groupby('surface')['Score'].agg(['min', 'median', 'max']).round(3))

    print('\nSaved wide table to:', wide_path)
    print('Saved normalized surface descriptor table to:', descriptor_path)
    print('Saved raw surface descriptor table to:', raw_descriptor_path)


if __name__ == '__main__':
    main()

    # Preview only first rows. This re-reads the output file, so keep it lightweight.
    df = pd.read_csv(OUTPUT_PATH, nrows=5)
    print('\nPreview:')
    print(df)
