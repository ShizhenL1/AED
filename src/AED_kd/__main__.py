"""Unified AED-KD training entry point.

The exact full-vocabulary objective is the default.  Passing
``--lambda_entropy_mode topk`` selects the teacher-defined top-K objective.
"""

from __future__ import annotations

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--lambda_entropy_mode", choices=("topk", "full"), default=None)
    selected, _ = parser.parse_known_args()
    mode = selected.lambda_entropy_mode or "full"

    # The underlying Hugging Face parser has its own default. Make the public
    # AED-KD default explicit before delegating to the selected implementation.
    if selected.lambda_entropy_mode is None:
        sys.argv.extend(("--lambda_entropy_mode", mode))

    if mode == "topk":
        from .train_topk import main as train_main
    else:
        from .train_full_vocab import main as train_main

    train_main()


if __name__ == "__main__":
    main()
