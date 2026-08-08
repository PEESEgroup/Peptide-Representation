from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from figure5_common import DATA, REPORTS, ensure_dirs, write_json

MODELS = [
    ("G0", "Universal edit", ["edit"]),
    ("G1", "+ Surface", ["edit", "surface"]),
    ("G2", "+ Region", ["edit", "surface", "region"]),
    ("G3", "+ Motif", ["edit", "surface", "region", "motif_id"]),
    (
        "G4",
        "Full conditional grammar",
        ["edit", "surface", "region", "motif_id", "edit_surface", "edit_region", "motif_surface"],
    ),
]
ALPHAS = [0.1, 1.0, 10.0, 100.0]
SEED = 20260724


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["edit"] = out["from_aa"] + ">" + out["to_aa"]
    out["edit_surface"] = out["edit"] + "|" + out["surface"]
    out["edit_region"] = out["edit"] + "|" + out["region"]
    out["motif_surface"] = out["motif_id"] + "|" + out["surface"]
    return out


def make_pipe(columns: list[str], alpha: float) -> Pipeline:
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    return Pipeline(
        [
            ("encode", ColumnTransformer([("cat", enc, columns)], remainder="drop")),
            ("ridge", Ridge(alpha=alpha, solver="lsqr")),
        ]
    )


def seq_weights(ids: pd.Series) -> np.ndarray:
    counts = ids.value_counts()
    return (1.0 / ids.map(counts)).to_numpy() * len(ids)


def choose_alpha(train: pd.DataFrame, columns: list[str]) -> float:
    groups = train["sequence_id"].to_numpy()
    y = train["delta_score"].to_numpy()
    inner = GroupKFold(n_splits=3)
    scores = {a: [] for a in ALPHAS}
    for tr, va in inner.split(train, y, groups):
        for alpha in ALPHAS:
            pipe = make_pipe(columns, alpha)
            pipe.fit(
                train.iloc[tr],
                y[tr],
                ridge__sample_weight=seq_weights(train.iloc[tr]["sequence_id"]),
            )
            pred = pipe.predict(train.iloc[va])
            scores[alpha].append(mean_squared_error(y[va], pred))
    return min(ALPHAS, key=lambda a: float(np.mean(scores[a])))


def cluster_bootstrap(oof: pd.DataFrame, n_boot: int = 1000) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    seqs = oof["sequence_id"].unique()
    rows = []
    by_seq = {s: oof.index[oof["sequence_id"] == s].to_numpy() for s in seqs}
    for b in range(n_boot):
        sampled = rng.choice(seqs, size=len(seqs), replace=True)
        idx = np.concatenate([by_seq[s] for s in sampled])
        d = oof.loc[idx]
        for code, grp in d.groupby("model_code", sort=False):
            y = grp["observed"].to_numpy()
            p = grp["predicted"].to_numpy()
            rows.append(
                {
                    "bootstrap": b,
                    "model_code": code,
                    "r2": r2_score(y, p),
                    "rmse": mean_squared_error(y, p) ** 0.5,
                    "spearman": spearmanr(y, p).statistic,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    ensure_dirs()
    raw = pd.read_parquet(DATA / "counterfactual_effects_raw.parquet")
    data = add_features(
        raw.loc[raw["source_dataset"] == "six_surface_heldout_counterfactual"].reset_index(drop=True)
    )
    groups = data["sequence_id"].to_numpy()
    y = data["delta_score"].to_numpy()
    outer = GroupKFold(n_splits=5)
    oof_rows = []
    fold_rows = []
    selected_alphas: dict[str, list[float]] = {code: [] for code, _, _ in MODELS}
    for fold, (tr, te) in enumerate(outer.split(data, y, groups), start=1):
        train = data.iloc[tr]
        test = data.iloc[te]
        for code, label, columns in MODELS:
            alpha = choose_alpha(train, columns)
            selected_alphas[code].append(alpha)
            pipe = make_pipe(columns, alpha)
            pipe.fit(
                train,
                train["delta_score"].to_numpy(),
                ridge__sample_weight=seq_weights(train["sequence_id"]),
            )
            pred = pipe.predict(test)
            obs = test["delta_score"].to_numpy()
            fold_rows.append(
                {
                    "fold": fold,
                    "model_code": code,
                    "model": label,
                    "alpha": alpha,
                    "n_test_sequences": test["sequence_id"].nunique(),
                    "r2": r2_score(obs, pred),
                    "rmse": mean_squared_error(obs, pred) ** 0.5,
                    "spearman": spearmanr(obs, pred).statistic,
                }
            )
            oof_rows.append(
                pd.DataFrame(
                    {
                        "sequence_id": test["sequence_id"].to_numpy(),
                        "model_code": code,
                        "model": label,
                        "observed": obs,
                        "predicted": pred,
                    }
                )
            )
    folds = pd.DataFrame(fold_rows)
    oof = pd.concat(oof_rows, ignore_index=True)
    boot = cluster_bootstrap(oof)
    metrics = []
    for code, label, _ in MODELS:
        d = oof[oof["model_code"] == code]
        b = boot[boot["model_code"] == code]
        row = {
            "model_code": code,
            "model": label,
            "n_sequences": d["sequence_id"].nunique(),
            "r2": r2_score(d["observed"], d["predicted"]),
            "rmse": mean_squared_error(d["observed"], d["predicted"]) ** 0.5,
            "spearman": spearmanr(d["observed"], d["predicted"]).statistic,
        }
        for metric in ["r2", "rmse", "spearman"]:
            row[f"{metric}_ci_low"] = b[metric].quantile(0.025)
            row[f"{metric}_ci_high"] = b[metric].quantile(0.975)
        metrics.append(row)
    metrics = pd.DataFrame(metrics)
    metrics["incremental_delta_r2"] = metrics["r2"].diff()
    gains = metrics[
        ["model_code", "model", "r2", "r2_ci_low", "r2_ci_high", "incremental_delta_r2"]
    ].copy()

    final_models = {}
    coefficient_rows = []
    for code, label, columns in MODELS:
        alpha = float(np.median(selected_alphas[code]))
        pipe = make_pipe(columns, alpha)
        pipe.fit(data, y, ridge__sample_weight=seq_weights(data["sequence_id"]))
        final_models[code] = {"pipeline": pipe, "columns": columns, "alpha": alpha}
        names = pipe.named_steps["encode"].get_feature_names_out()
        coef = pipe.named_steps["ridge"].coef_
        order = np.argsort(np.abs(coef))[::-1][:250]
        coefficient_rows.extend(
            {
                "model_code": code,
                "model": label,
                "feature": names[i],
                "coefficient": coef[i],
                "alpha": alpha,
            }
            for i in order
        )
    metrics.to_csv(DATA / "fig5b_grammar_cv_metrics.csv", index=False)
    gains.to_csv(DATA / "fig5b_grammar_incremental_gain.csv", index=False)
    pd.DataFrame(coefficient_rows).to_csv(DATA / "fig5b_grammar_coefficients.csv", index=False)
    folds.to_csv(DATA / "fig5b_grammar_fold_metrics.csv", index=False)
    oof.to_parquet(DATA / "fig5b_grammar_oof_predictions.parquet", index=False)
    boot.to_parquet(DATA / "fig5b_grammar_bootstrap.parquet", index=False)
    with (DATA / "fig5b_grammar_models.pkl").open("wb") as handle:
        pickle.dump(final_models, handle)
    report = {
        "source": "six_surface_heldout_counterfactual",
        "training_sequences": int(data["sequence_id"].nunique()),
        "rows": int(len(data)),
        "outer_cv": "5-fold GroupKFold by sequence_id",
        "inner_cv": "3-fold GroupKFold by sequence_id",
        "regularization": "ridge; alpha selected inside each outer fold",
        "bootstrap": "1000 sequence-cluster replicates on out-of-fold predictions",
        "sequence_balanced_weights": True,
        "g4_minus_g1_r2": float(
            metrics.loc[metrics.model_code == "G4", "r2"].iloc[0]
            - metrics.loc[metrics.model_code == "G1", "r2"].iloc[0]
        ),
        "g4_minus_g0_r2": float(
            metrics.loc[metrics.model_code == "G4", "r2"].iloc[0]
            - metrics.loc[metrics.model_code == "G0", "r2"].iloc[0]
        ),
    }
    write_json(REPORTS / "fig5b_report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
