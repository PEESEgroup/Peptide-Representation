"""Resume-aware mutant generation entry point.

No new mutants are generated in the audited Figure 5 build because strict
historical checkpoint parity failed. The completed Figure 2 Parquet files are
the only allowed counterfactual sources.
"""

from __future__ import annotations

import json

from figure5_common import FIG2A_EFFECTS, FIG2D_EFFECTS, REPORTS, ensure_dirs


def main() -> None:
    ensure_dirs()
    status = {
        "mode": "reuse_existing",
        "new_mutants_generated": 0,
        "sources": [str(FIG2A_EFFECTS.resolve()), str(FIG2D_EFFECTS.resolve())],
        "resume_supported": True,
        "reason": "Strict Train32 historical prediction parity did not meet 1e-5.",
    }
    if not all(path.exists() for path in [FIG2A_EFFECTS, FIG2D_EFFECTS]):
        raise FileNotFoundError(
            "Required completed counterfactual Parquet file is missing; new inference is prohibited."
        )
    (REPORTS / "mutant_generation_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
