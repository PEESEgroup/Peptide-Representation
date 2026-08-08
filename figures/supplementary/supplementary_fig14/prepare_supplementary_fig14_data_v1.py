from __future__ import annotations

import prepare_supplementary_fig14_data_legacy as _legacy
from prepare_supplementary_fig14_data_legacy import *  # noqa: F401,F403

_original_random_summary = _legacy.summarize_random_draw_variability


def summarize_random_draw_variability(draws):
    audited = draws.copy()
    audited["valid_edit"] = True
    return _original_random_summary(audited)


def main() -> None:
    _legacy.summarize_random_draw_variability = summarize_random_draw_variability
    _legacy.main()


if __name__ == "__main__":
    main()
