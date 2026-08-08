# Supplementary Fig. 5 architecture audit

## Audited totals

- Downstream inference-time parameters: **1,342,631**
- Downstream trainable parameters: **1,342,631**
- Downstream frozen parameters: **0**
- Cache-only primary encoder and adapter: **10,077,504**
- Mutually exclusive instantiated total: **11,420,135**
- Primary task-adapted encoder: **9,870,784**
- Residual sequence adapter: **206,720**

The selected downstream checkpoint contains 109 state-dict
tensors. All downstream parameters have `requires_grad=True`; the sequence-covariate
and surface encoders are transferred initializations but are subsequently optimized.
The task-adapted sequence encoder and residual adapter are used only to construct the
cached 320-dimensional global representation and are not instantiated in downstream
inference.

## Forward audit

A deterministic dummy batch with B=2 and L=12 passed through the loaded checkpoint.
The output was `[B]`, all three SC-MTP attention tensors were `[B,4,L]`, and the
cached-global residual gate was `[B,160]`. Hook records: `{"seq_feature_encoder": {"input": [[2, 27]], "output": [2, 96]}, "surface_encoder": {"input": [[2], [2], [2, 5], [2, 6]], "output": [2, 96]}, "motif_bank": {"input": [[2, 12], [2, 12], [2, 320], [2, 96]], "output": [[2, 12, 96], [2, 12], "NoneType"]}, "base_pooler": {"input": [[2, 12, 96], [2, 12], [2, 96]], "output": [[2, 160], [2, 4, 12]]}, "low_tail_pooler": {"input": [[2, 12, 96], [2, 12], [2, 96]], "output": [[2, 160], [2, 4, 12]]}, "high_tail_pooler": {"input": [[2, 12, 96], [2, 12], [2, 96]], "output": [[2, 160], [2, 4, 12]]}, "global_residual": {"input": [[2, 160], [2, 320], [2, 96]], "output": [[2, 160], [2, 160]]}, "seq_proj": {"input": [[2, 256]], "output": [2, 192]}, "surface_proj": {"input": [[2, 96]], "output": [2, 192]}, "shared": {"input": [[2, 1088]], "output": [2, 192]}, "global_head": {"input": [[2, 192]], "output": [2, 1]}, "surface_residual_head": {"input": [[2, 192]], "output": [2, 6]}, "tail_gate": {"input": [[2, 289]], "output": [2, 2]}, "low_tail_head": {"input": [[2, 160]], "output": [2, 1]}, "high_tail_head": {"input": [[2, 160]], "output": [2, 1]}}`.

## Components absent from the selected model

- auxiliary ESM-2 residue branch
- 13-expert bank/dense router
- bridge transfer module
- N/C-terminal summaries or gates
- observation-level uncertainty/variance head

Accordingly, the figure does not reproduce the historical auxiliary/expert architecture.
The four queries are learned evidence channels, not predefined amino-acid motifs. The
low/high branches correct score-distribution tails and are not peptide termini.

## Quality-control assertions

- Parameter categories sum to the downstream model: PASS
- Cache encoder/adapter counted once and excluded from inference-time total: PASS
- State dict loads strictly: PASS
- Tensor dimensions verified by forward execution: PASS
- Auxiliary and primary encoders not merged: PASS
- Score-tail and terminal components distinguished: PASS
- Unimplemented uncertainty head omitted: PASS

## Export and rendering quality control

- Independent parameter-table reconciliation: PASS.
- Repeated encoder/expert parameter detection: PASS; the cache generator and downstream model are mutually exclusive accounting scopes.
- Dummy-forward tensor-shape audit: PASS.
- PDF reopened successfully as one 180 × 210 mm page and independently rendered with Poppler: PASS.
- PDF embedded subset fonts: Arial and Arial Bold.
- SVG parsed successfully with 169 editable `<text>` elements and independently rendered with Sharp: PASS.
- 600-dpi PNG: 4,251 × 4,960 pixels at 599.9988 dpi, white background: PASS.
- Final PDF and SVG render inspection found no clipped labels, overlaps, or panel-boundary violations: PASS.
- Panels b/c and d/e share identical top and bottom coordinates; Panels a/b use only straight or right-angled connectors: PASS.
- Two consecutive rebuilds produced the same PNG SHA256 (`52B8E6EBC7998893521476785363DDB67FB774D138DB4AA23856A641DA3905F0`): PASS.

