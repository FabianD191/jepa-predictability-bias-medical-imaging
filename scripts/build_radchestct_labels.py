#!/usr/bin/env python3
"""Build one low-inode RAD-ChestCT evaluation-label artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ctjepa.evaluation.radchestct_labels import build_label_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            build_label_table(args.source_root, args.output),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
