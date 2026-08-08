from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def simple_table(frame: pd.DataFrame) -> str:
    return "```\n" + frame.to_string() + "\n```"


def main() -> None:
    decisions = pd.read_csv(HERE / "Supplementary_Fig14_per_decision_results.csv.gz")
    source = pd.read_csv(HERE / "Supplementary_Fig14_source_data.csv")
    qa = pd.read_csv(HERE / "Supplementary_Fig14_QA.csv")
    collapse = pd.read_csv(HERE / "Supplementary_Fig14_edit_collapse_audit.csv")
    provenance = json.loads(
        (HERE / "Supplementary_Fig14_provenance.json").read_text(encoding="utf-8")
    )
    project = HERE.parents[1]
    historical = pd.read_csv(
        project / "figure5_revision" / "data" / "fig5d_binding_outcomes.csv"
    )
    historical_summary = historical.groupby(["method_code", "method"]).agg(
        median_delta_y=("realized_delta_target", "median"),
        fraction_delta_y_positive=("realized_delta_target", lambda x: (x > 0).mean()),
        historical_margin_rate=("margin_improved", "mean"),
    )
    corrected = decisions.groupby(["method_code", "method"]).agg(
        median_delta_affinity=("delta_affinity", "median"),
        beneficial_rate=("beneficial_edit", "mean"),
        median_delta_margin=("delta_margin", "median"),
        margin_rate=("margin_improvement", "mean"),
        joint_rate=("joint_success", "mean"),
    )
    design = provenance["evaluation_design"]
    n_peptides = decisions["peptide_id"].nunique()
    n_decisions = int(decisions.groupby("method_code").size().iloc[0])

    caption = f"""**Supplementary Fig. 14 | Direction-harmonized held-out editing audit with matched-random controls.** **a,** Audit design for {n_peptides} external sequence-disjoint evaluation peptides assessed against PE, PP and PET. Each editing method produced {n_decisions} peptide–target decisions. Universal, surface-conditioned and conditional-grammar rules were fitted only to a disjoint training panel; edit selection did not use the evaluation peptide's realized counterfactual outcome. The displayed matched-random control was sampled with seed 42 at the same peptide, target surface, position, source residue and sequence region as the conditional-grammar edit, excluding the rule-selected replacement. **b,** Distributions of standardized target-affinity improvement, ΔA. Affinity was defined as A_s(x) = −[ŷ(x,s) − μ_s]/σ_s using surface-specific μ_s and σ_s stored in the frozen predictor checkpoint. Positive values therefore indicate a lower, more favourable raw interaction score after editing. Filled points and intervals denote surface-specific medians and 95% paired sequence-bootstrap intervals. **c,** Fractions of edits with ΔA > 0 for each target surface and as an equal-surface macro average. **d,** Median target-to-off-target margin change, ΔM, and the fraction with ΔM > 0. The primary margin used the other two members of the PE/PP/PET matched panel as off-targets. **e,** Paired advantages of each rule over a strict method-matched random replacement at the same peptide, target, position, source residue and region. Positive values favour the rule; intervals are 95% paired sequence-bootstrap intervals. **f,** Joint ΔA–ΔM outcomes for individual peptide–surface decisions. The upper-right quadrant represents simultaneous target-affinity and margin improvement; percentages report joint-success rates.

Raw score change was defined as Δy = ŷ(mutant) − ŷ(wild type), for which Δy < 0 is favourable. The direction-harmonized raw improvement was I_raw = −Δy. Target-affinity improvement was ΔA = A_target(mutant) − A_target(wild type). Margin improvement was ΔM = M(mutant) − M(wild type), where M(x,s*) = A_s*(x) − max_s≠s* A_s(x). Beneficial edits satisfied ΔA > 0, margin-improving edits satisfied ΔM > 0 and joint successes satisfied both conditions. Confidence intervals were calculated from 500 paired bootstrap replicates using peptide sequence as the resampling unit; all surfaces, methods and matched controls for a peptide shared the same bootstrap draw. Random-control sensitivity used 100 complete strict matched-random draws and was analysed separately from sequence-sampling uncertainty. The analysis uses a single frozen computational predictor and constitutes an internal model audit, not experimental or causal validation."""
    (HERE / "Supplementary_Fig14_caption.md").write_text(caption, encoding="utf-8")

    audit = f"""# Supplementary Fig. 14 audit

## Evaluation design

- Evaluation panel: **{design['evaluation_peptides']} external sequence-disjoint peptides** evaluated on PE, PP and PET.
- Grammar fitting panel: **{design['grammar_training_peptides']} peptides**.
- Exact-sequence overlap: **{design['sequence_overlap']}**.
- Decisions per displayed method: **{n_decisions}**.
- Historical rule selections were exactly reproduced from the saved grammar pipelines.
- The implementation selected the maximum predicted raw Δy. Because lower raw scores are more favourable, this historical direction favoured predicted score increases. Figure 14 preserves those selections and corrects their interpretation; it does not reselect edits after observing outcomes.

## Direction audit

Positive historical raw changes mean weaker predicted interaction. All formal Figure 14 quantities are direction-harmonized so that positive values indicate improvement.

Historical summaries:

{simple_table(historical_summary)}

Direction-corrected summaries:

{simple_table(corrected)}

## Normalization and margin

Surface-specific means and standard deviations were read from the frozen predictor checkpoint's training-derived `surface_target_stats`. The primary off-target set is the other two surfaces among PE, PP and PET. A six-surface diagnostic margin could not be reconstructed for the matched 64-peptide panel and was not imputed.

## Matched-random controls

The archived random control was not strict: it matched source residue and region but could change position and did not explicitly exclude the rule-selected replacement. It is excluded from the formal comparison. New controls match peptide, target surface, position, source residue and region, exclude the selected replacement and sample from the remaining 18 canonical alternatives. The displayed baseline is the locked seed-42 draw matched to the conditional-grammar edit. Paired rule advantages use rule-specific strict controls. Random-control sensitivity includes 100 complete matched draws and is kept separate from sequence-bootstrap uncertainty.

## Bootstrap

Five hundred paired bootstrap replicates resample the {n_peptides} unique peptides. All surfaces, methods and controls remain linked within a sampled peptide. Intervals represent peptide-sampling uncertainty, not model-seed uncertainty.

## Edit concentration

{simple_table(collapse)}

## Quality control

{int(qa['passed'].sum())} of {len(qa)} automated checks passed. The result is an internal frozen-model audit, not experimental or causal validation.
"""
    (HERE / "Supplementary_Fig14_audit.md").write_text(audit, encoding="utf-8")
    print(HERE / "Supplementary_Fig14_caption.md")
    print(HERE / "Supplementary_Fig14_audit.md")


if __name__ == "__main__":
    main()
