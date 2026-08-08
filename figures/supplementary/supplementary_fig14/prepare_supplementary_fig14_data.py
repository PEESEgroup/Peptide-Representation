from __future__ import annotations

import prepare_supplementary_fig14_data_v2 as _v2
from prepare_supplementary_fig14_data_v2 import *  # noqa: F401,F403
from finalize_supplementary_fig14_qa import main as finalize_qa
from finalize_supplementary_fig14_reports import main as finalize_reports


def main() -> None:
    _v2.main()
    finalize_qa()
    finalize_reports()


if __name__ == "__main__":
    main()
