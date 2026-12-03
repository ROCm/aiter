# Vendored FlyDSL fp8 32x32-block MoE layer

The four kernel files (`fp8_b32.py`, `gemm1.py`, `gemm2.py`, `utils.py`) are
copied from ROCm/FlyDSL PR #1532, head
`6205b9df9c7ba86d09679032531658b4dcc6b8cb`, directory
`kernels/moe/moe_2stage_a16wmix/`. Only imports, black formatting at aiter's
line width, one stream-current guard in the launcher and a block_m-dependent
model-dim gate (line-neutral) differ; the kernel math is unchanged and the
Apache-2.0 headers are kept. The four files were 2,955 lines as vendored
(2,723 in the source tree: +226 imports/formatting, +6 the guard).

`decode_fp8_b32.py` is aiter's own, with no source-tree counterpart: the
decode kernels `fp8_b32.py` launches at `block_m` 16 and `inter_dim <= 256`
for small batches (`DECODE_MAX_TOKENS`, `DECODE_MAX_ROUTES_PER_EXPERT`). That
dispatch (+65 lines in `fp8_b32.py`) is the only other difference from the
source; keep both when re-syncing.

Re-sync when #1532 merges (take the files from FlyDSL main) or when an open PR
changes the aiter mirror this copy is based on (aiter #7153, #8297, #4848,
#5450). Diff the four files against the source tree; `__init__.py` is
aiter-only.
