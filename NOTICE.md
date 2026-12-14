# V-JEPA 2 reference notice

The partial three-axis RoPE dimension allocation in `src/ctjepa/models/rope.py` was
matched to Meta's V-JEPA 2 implementation:

- repository: `https://github.com/facebookresearch/vjepa2`
- inspected commit: `204698b45b3712590f06245fbfba32d3be539812`
- source: `src/models/utils/modules.py`
- license: MIT, Copyright (c) Meta Platforms, Inc. and affiliates

The local implementation is not copied verbatim. It retains the upstream
allocation `2 * ((head_dim // 3) // 2)` for each axis, corrects the upstream
documented frequency-pair expansion bug (which upstream keeps for pretrained
checkpoint compatibility), and replaces the text-scale base-10000 ladder with
the physical 2–40 patch-period ladder required by this project's design.
