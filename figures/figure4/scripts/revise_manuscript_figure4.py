from __future__ import annotations

import sys
from copy import copy
from pathlib import Path
from docx import Document
from docx.oxml.ns import qn

SECTION_OLD = "Model-guided generation proposes multi-property peptide binders"
SECTION_NEW = "Multi-objective generation enriches high-affinity and selective peptide candidates"

BODY = [
    (
        "Having established a surface-aware predictor, we next asked whether its score landscape could guide peptide generation under competing affinity and selectivity objectives. We compared four configuration-verified GFlowNet strategies for PET: affinity-only generation, response-profile generation, calibrated response-profile generation and CARGO-Flow. At a matched budget of 5,032 valid, unique sequences per method, their median target-affinity z-scores (-0.984 to -0.976), off-target margins (-0.606 to -0.583) and sequence-constraint pass rates (97.6-98.4%) were similar. We therefore evaluated enrichment in the rare joint upper tail rather than relying on central tendency. Thirty-four CARGO-Flow sequences simultaneously exceeded a target-affinity z-score of 1 and an off-target margin of 1, compared with four for the strongest comparator, corresponding to an 8.5-fold enrichment (Fig. 4a). At the more stringent joint threshold of 1.5, CARGO-Flow retained 23 candidates, whereas the three comparison methods produced only one in total."
    ),
    (
        "The CARGO-Flow advantage persisted across candidate-evaluation budgets. Using the same hypervolume reference point of (-3, -3), CARGO-Flow achieved a full-budget affinity-specificity hypervolume of 30.48, compared with 23.51 for response-profile generation, 22.12 for calibrated response-profile generation and 21.58 for affinity-only generation (Fig. 4b). The 1.41-fold increase over affinity-only generation indicates that CARGO-Flow expanded the model-predicted region in which PET affinity and cross-material selectivity were jointly favourable, rather than shifting only one objective."
    ),
    (
        "We next compared the quality and diversity of fixed-depth candidate shortlists (Fig. 4c). For each sequence, balanced utility was defined as the smaller of its target-affinity z-score and off-target margin, thereby penalizing candidates that performed well on only one objective. Among the top 100 sequences, the median balanced utility was 1.403 for CARGO-Flow and 0.318 for the best comparator, a 4.4-fold difference. This quality gain was accompanied by a measurable diversity trade-off: the mean pairwise normalized edit distance of the CARGO-Flow top 100 was 0.803 (95% sequence-bootstrap interval, 0.772-0.828), compared with 0.876-0.878 for the three comparison methods. Thus, CARGO-Flow concentrated sampling around a higher-quality region of the predicted landscape while retaining substantial, but reduced, sequence variation."
    ),
    (
        "A deterministic, rule-based selection procedure identified eight CARGO-Flow sequences spanning distinct predicted response profiles across the six material surfaces (Fig. 4d). Five candidates combined PET target-affinity z-scores of 1.73-2.00 with off-target margins of 2.00-3.11, whereas three additional candidates broadened the represented response patterns. Their nearest-training-sequence identities ranged from 28.6% to 42.9%, indicating that the panel was not composed of minor variants of known training peptides. These sequences provide computationally prioritized hypotheses for downstream physical and experimental evaluation. However, generation and Figure 4 evaluation used the same frozen surface-aware scorer, and only one verified generation seed was available. The observed enrichment therefore demonstrates optimization of the model-defined multi-property landscape, not independent or experimental validation of peptide binding."
    ),
]

CAPTION_PARTS = [
    ("Fig. 4 | CARGO-Flow enriches the predicted affinity-specificity tail. ", True),
    ("a, Joint high-value yield. ", True),
    ("Yield of candidates simultaneously exceeding fixed PET target-affinity and off-target-margin z-score thresholds. All four methods were evaluated at an equal budget of 5,032 valid, unique sequences. Shading denotes 95% candidate-bootstrap intervals. At a threshold of 1 for both objectives, CARGO-Flow yielded 34 candidates, compared with at most four for any comparator. ", False),
    ("b, Budget-dependent affinity-specificity coverage. ", True),
    ("Hypervolume as a function of candidate-evaluation budget, calculated using the common reference point (-3, -3). Lines show median candidate-subsampling estimates and shading shows 95% intervals; full-budget values are deterministic. ", False),
    ("c, Shortlist quality and sequence diversity. ", True),
    ("Left, median balanced utility, defined as the smaller of target-affinity z-score and off-target margin, among fixed top-K shortlists. Right, mean pairwise normalized Levenshtein distance among the top 100 sequences; error bars denote 95% sequence-bootstrap intervals. ", False),
    ("d, Predicted cross-material response profiles. ", True),
    ("Predicted affinities across six surfaces for eight rule-selected CARGO-Flow candidates; black outlines identify the PET target cells. All outcomes were generated by the same frozen surface-aware scorer used during generation. Because only one verified generation seed was available, resampling intervals quantify candidate-set sampling variability rather than between-run uncertainty. No multiple-comparison hypothesis test was performed.", False),
]


def copy_run_format(src, dst):
    if src is None:
        return
    if src._element.rPr is not None:
        if dst._element.rPr is not None:
            dst._element.remove(dst._element.rPr)
        dst._element.insert(0, copy(src._element.rPr))


def clear_paragraph(paragraph):
    element = paragraph._element
    for child in list(element):
        if child.tag != qn("w:pPr"):
            element.remove(child)


def main(src_path: str, dst_path: str) -> None:
    src = Path(src_path)
    dst = Path(dst_path)
    doc = Document(src)
    paragraphs = doc.paragraphs
    heading_idx = next(i for i, p in enumerate(paragraphs) if p.text.strip() == SECTION_OLD)
    caption_idx = next(
        i for i in range(heading_idx + 1, min(len(paragraphs), heading_idx + 6))
        if paragraphs[i].text.strip().startswith("Figure 4.")
    )
    body_indices = [
        i for i in range(caption_idx + 1, len(paragraphs))
        if paragraphs[i].text.strip()
    ][:4]
    if len(body_indices) != 4:
        raise RuntimeError(f"Expected four Figure 4 result paragraphs, found {body_indices}")
    next_heading = next(
        i for i in range(body_indices[-1] + 1, len(paragraphs))
        if paragraphs[i].style.name.startswith("Heading")
    )
    if next_heading <= body_indices[-1]:
        raise RuntimeError("Could not verify section boundary")

    paragraphs[heading_idx].text = SECTION_NEW

    caption = paragraphs[caption_idx]
    template_run = caption.runs[0] if caption.runs else None
    clear_paragraph(caption)
    for text, bold in CAPTION_PARTS:
        run = caption.add_run(text)
        copy_run_format(template_run, run)
        run.bold = bold

    for idx, text in zip(body_indices, BODY):
        p = paragraphs[idx]
        template_run = p.runs[0] if p.runs else None
        clear_paragraph(p)
        run = p.add_run(text)
        copy_run_format(template_run, run)

    dst.parent.mkdir(parents=True, exist_ok=True)
    doc.save(dst)
    print(f"Saved: {dst}")
    print(f"Heading paragraph: {heading_idx}; caption: {caption_idx}; body: {body_indices}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])