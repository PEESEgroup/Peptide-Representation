from __future__ import annotations

import pandas as pd

import prepare_supplementary_fig14_data_v1 as _v1
from prepare_supplementary_fig14_data_v1 import *  # noqa: F401,F403


def _markdown_fallback(self, *args, **kwargs):
    return "```\n" + self.to_string(index=kwargs.get("index", True)) + "\n```"


def main() -> None:
    pd.DataFrame.to_markdown = _markdown_fallback
    _v1.main()


if __name__ == "__main__":
    main()
