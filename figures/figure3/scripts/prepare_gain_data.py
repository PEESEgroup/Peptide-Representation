from __future__ import annotations

import pandas as pd

from figure3_common import F3, SURFACES, ci, paired_poisson_bootstrap, rmse


N_BOOT = 500


def point_metrics(df: pd.DataFrame) -> dict[str, float]:
    y = df["Score"].to_numpy()
    return {
        key: rmse(y, df[f"pred_{key}"].to_numpy())
        for key in ("baseline", "experts", "pretrained")
    }


def main() -> None:
    data = F3 / "data"
    standard = pd.read_parquet(data / "matched_standard_predictions.parquet")
    loso = pd.read_parquet(data / "matched_loso_predictions.parquet")
    low = pd.read_csv(data / "training_surface_counts.csv")
    low_surfaces = low.loc[low["low_resource_selected"], "surface"].tolist()

    # Panel c: matched knowledge-vs-capacity comparison by surface/regime.
    rows = []
    boots = []
    for regime, frame, surfaces in [
        ("sequence-disjoint", standard, SURFACES),
        ("strict LOSO", loso, ["PE", "PET", "PVC", "PMMA"]),
    ]:
        surface_col = "surface"
        for idx, surface in enumerate(surfaces):
            sub = frame.loc[frame[surface_col] == surface].copy()
            m = point_metrics(sub)
            boot = paired_poisson_bootstrap(
                sub,
                {"pretraining_gain": ("pred_experts", "pred_pretrained")},
                n_boot=N_BOOT,
                seed=20260800 + idx + (100 if regime == "strict LOSO" else 0),
            )
            boot["regime"] = regime
            boot["surface"] = surface
            boots.append(boot)
            lo, hi = ci(boot["delta_rmse"])
            rows.append(
                {
                    "regime": regime,
                    "surface": surface,
                    "rmse_random_experts": m["experts"],
                    "rmse_pretrained_experts": m["pretrained"],
                    "delta_rmse_pretraining": m["experts"] - m["pretrained"],
                    "ci_low": lo,
                    "ci_high": hi,
                    "test_n": len(sub),
                    "seed": 42,
                    "fewshot_fraction": "",
                    "fewshot_n": "",
                    "available_design": "matched random-capacity versus auxiliary-pretrained experts",
                }
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(data / "fig3c_learning_curve_runs.csv", index=False)
    summary.to_csv(data / "fig3c_learning_curve_summary.csv", index=False)
    summary.to_csv(data / "fig3c_pretraining_gain.csv", index=False)
    pd.concat(boots, ignore_index=True).to_parquet(data / "fig3c_bootstrap.parquet", index=False)

    # Panel d: three evidence-supported regimes.
    regimes = [
        ("Sequence-disjoint", standard),
        (
            "Low-resource surfaces",
            standard.loc[standard["surface"].isin(low_surfaces)].copy(),
        ),
        ("Strict LOSO", loso),
    ]
    contrasts = {
        "Expert capacity": ("pred_baseline", "pred_experts"),
        "Additional pretraining": ("pred_experts", "pred_pretrained"),
        "Total expert + pretraining": ("pred_baseline", "pred_pretrained"),
    }
    d_rows = []
    d_boots = []
    for idx, (regime, frame) in enumerate(regimes):
        m = point_metrics(frame)
        boot = paired_poisson_bootstrap(
            frame, contrasts, n_boot=N_BOOT, seed=20260900 + idx
        )
        boot["regime"] = regime
        d_boots.append(boot)
        point = {
            "Expert capacity": m["baseline"] - m["experts"],
            "Additional pretraining": m["experts"] - m["pretrained"],
            "Total expert + pretraining": m["baseline"] - m["pretrained"],
        }
        for contrast in contrasts:
            vals = boot.loc[boot["contrast"] == contrast, "delta_rmse"]
            lo, hi = ci(vals)
            d_rows.append(
                {
                    "regime": regime,
                    "contrast": contrast,
                    "delta_rmse": point[contrast],
                    "ci_low": lo,
                    "ci_high": hi,
                    "test_n": len(frame),
                    "unique_sequences": frame["Sequence"].nunique(),
                    "seed": 42,
                    "low_resource_definition": (
                        f"lowest training-count quartile by rank: {','.join(low_surfaces)}"
                        if regime == "Low-resource surfaces"
                        else ""
                    ),
                }
            )
    pd.DataFrame(d_rows).to_csv(data / "fig3d_gain_decomposition.csv", index=False)
    pd.concat(d_boots, ignore_index=True).to_csv(data / "fig3d_bootstrap.csv", index=False)


if __name__ == "__main__":
    main()
