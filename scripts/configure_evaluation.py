"""Create the manuscript evaluation descriptor from a local checkpoint."""

import argparse
from pathlib import Path

from ctjepa.evaluation.descriptor import EvaluationRun


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/tap-jepa-full.pt")
    )
    parser.add_argument(
        "--plan", type=Path, default=Path("data/sampling-metadata.parquet")
    )
    parser.add_argument("--stage4-root", type=Path, default=Path("data/model-cache"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/evaluation/descriptors/manuscript.run.json"),
    )
    args = parser.parse_args()
    run = EvaluationRun.from_checkpoint(
        args.checkpoint,
        state_key="student",
        name="manuscript",
        plan=args.plan,
        stage4_root=args.stage4_root,
        artifact_root="data/evaluation",
        result_root="results/evaluation",
        asset_root="results/figures",
        token_dtype="float32",
    )
    run.save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
