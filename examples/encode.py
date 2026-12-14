"""Run with a local checkpoint and a source NIfTI CT in HU."""

import argparse
from pathlib import Path

from ctjepa.inference import CTEncoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("nifti", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    result = CTEncoder(args.checkpoint, args.device).encode_nifti(args.nifti)
    print(f"{len(result.tokens)} retained CT tokens, width {result.tokens.shape[1]}")
    result.save(Path("outputs/encoding.npz"))


if __name__ == "__main__":
    main()
