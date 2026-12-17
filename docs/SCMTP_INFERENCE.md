# Inference routes

Use the [current model instructions](../models/README.md) for checkpoint digests, feature construction, output columns and runnable commands.

- For the primary model and ref. 41 use `python models/score_frozen.py --help`.
- For the historical exploratory search use `python models/infer_scmtp_candidates.py --help`. This route uses a different encoder, feature mapping and output transform.
- For the two-procedure comparison see the [matched held-out evaluation](../generation/cargo_flow/README_Train42_CARGO_Flow.md).

Join predictions on sequence and polymer. Sorting, raw normalised outputs, calibrated scores and polymer-specific source units differ between procedures.
