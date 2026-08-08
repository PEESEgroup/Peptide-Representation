from pathlib import Path

root = Path(__file__).resolve().parents[1]
caption = root / "final" / "Figure2_caption.md"
text = caption.read_text(encoding="utf-8")
needle = "Error bars are paired sequence-cluster percentile 95% confidence intervals from 1,000 bootstrap replicates."
replacement = (
    needle
    + " The horizontal axis is discontinuous between 0.12 and 1.25; no point or confidence interval occupies the omitted interval."
)
if replacement not in text:
    text = text.replace(needle, replacement)
caption.write_text(text, encoding="utf-8")
