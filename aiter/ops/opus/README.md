# OPUS GEMM and BMM Python interfaces

OPUS exposes strict exact-kid functions for logical 2D GEMM and batch-first 3D
BMM, plus the retained shape-driven `gemm_a16w16_opus` compatibility entry.
The exact functions never select a kernel from the shape; the compatibility
entry resolves an A16W16 kid before entering the same exact path.

## Public API

```python
import torch

from aiter.ops.opus import gemm_a16w16_opus, opus_bmm, opus_gemm

opus_gemm(  # XQ [M,K], WQ [N,K], Y [M,N]
    XQ,
    WQ,
    Y,
    *,
    kid,
    layout="plain",
    x_scale=None,
    w_scale=None,
    bias=None,
    split_k=0,
    workspace=None,
)

opus_bmm(  # XQ [B,M,K], WQ [B,N,K], Y [B,M,N]
    XQ,
    WQ,
    Y,
    *,
    kid,
    layout="plain",
    x_scale=None,
    w_scale=None,
    bias=None,
    split_k=0,
    workspace=None,
)

# Retained A16W16 shape-driven API. An explicit kernelId wins; otherwise this
# performs OPUS-only tuned lookup followed by the per-architecture heuristic.
result = gemm_a16w16_opus(A, B, bias=None, dtype=torch.bfloat16)
```

For `opus_gemm` and `opus_bmm`, `kid` is mandatory. `Y` is caller-owned and is
returned unchanged after the launch. The selected exact function determines
the logical rank, while the resolved family must support that operation;
dtype does not determine it.
Among A8 families, no-scale, blockscale and blockscale-bpreshuffle are
GEMM-only, while MXFP8 is BMM-only. The disjoint architecture id bands and the
merged `kernels_list` form the canonical registry. Both entries call
`kernels_list.get(kid)`; they do not introduce or renumber ids. The returned
instance tag plus the dtype/layout arguments determine the private family
adapter, rather than a second selector or a numeric-range guess.

## Dispatch model

```text
caller-resolved final kid
  -> opus_gemm (strict 2D) or opus_bmm (strict batch-first 3D)
  -> existing kernels_list.get(kid)
  -> instance arch/tag metadata
  -> family-local dtype/layout/scale checks
  -> A16W16 or A8W8 family adapter
  -> shared immutable A16 launch plan or A8 family planner
  -> family executor
  -> unchanged exact-kid C++ family table
```

The public operation split does not duplicate kernels, workspace allocation,
or raw bindings. A logical GEMM becomes a batch-one view at the family
boundary. A logical BMM keeps its batch-first public layout; the MXScale
adapter alone converts activation/output tensors to the raw kernel's existing
M-major views with `transpose(0, 1)`, which does not copy storage. The physical
3D raw ABI used by a non-MX A8 GEMM is not exposed as public BMM.

There is no tuned-CSV lookup, architecture heuristic, redirect, or framework
fallback inside either exact public path. The two shape-driven A16 callers
remain intentionally different:

```text
aiter.gemm_a16w16
  -> global multi-backend tuned row -> selected backend
  -> no valid row -> skinny (eligible gfx90a/gfx942/gfx950)
                  -> gfx1250 Triton
                  -> otherwise PyTorch

gemm_a16w16_opus
  -> explicit kernelId -> legacy requested-to-actual resolution
  -> otherwise OPUS-only tuned row -> the same compatibility resolution
  -> missing/invalid OPUS row -> per-arch OPUS heuristic
                               -> validate -> local exact A16 GEMM/BMM launcher
```

The shared OPUS candidate helpers are isolated in `policy.py`.
`tuned_gemm.py` validates tuned candidates and keeps its normal framework
fallback. The OPUS-only compatibility entry warns once and uses its heuristic
for a stale tuned row, but rejects an invalid explicit id. It applies legacy
gfx942 requested-to-actual resolution before calling the local exact launcher;
the strict `opus_gemm`/`opus_bmm` APIs never redirect.

There is currently no high-level A16W16 BF16 BMM wrapper. In particular,
`aiter/ops/batched_gemm_op_bf16.py` contains the existing CK entry points but
does not define `batched_gemm_bf16_OPUS` or a tuned CK/OPUS dispatcher. A16W16
BMM therefore starts at exact-kid `opus_bmm`: its caller owns `Y`, resolves the
final `kid`/`split_k`, and may provide a Torch workspace. The public router
calls `_launch_a16w16_bmm`, which preserves the batch dimension and forwards
to the same `_execute_a16w16` planner/executor used by A16W16 GEMM.

## Current families

| Registry family | Current route | Public operation and dtype rules |
|---|---|---|
| `a16w16` | gfx942, gfx950, gfx1250 | GEMM or BMM; BF16 `XQ/WQ`, normally BF16 or FP32 `Y`, plain WQ, optional bias/split-K/Torch workspace; gfx942 BF16-workspace exact kids require BF16 `Y` |
| `a8w8` | gfx950 kid 2 | GEMM only; FP8 `XQ/WQ`, FP32 `Y`, plain WQ, no scales |
| `a8w8_blockscale` | gfx950 kid 1 | GEMM only; FP8 `XQ/WQ`, FP32 `Y`, plain WQ, two FP32 scales |
| `a8w8_blockscale_bpreshuffle` | gfx942 kid 11000; gfx950 MXFP8 kids (pre-built CO and JIT) | GEMM only; FP8 `XQ/WQ`, BF16 `Y`, pre-shuffled WQ; two FP32 scales on gfx942, one-byte E8M0 1x128 / 128x128 scales on gfx950 |
| `a8w8_mxscale_bmm` | gfx950 global kids 8000--8653 (45 registered ids) | BMM only; batch-first FP8 inputs, E8M0 scales, BF16 or FP32 output, optional split-K Torch workspace |
| `a4w4` (`layout="plain"`) | gfx950 CU256 kids 100--130 (pre-compiled) and 500--504 (JIT) | GEMM or BMM; row-major FP4x2 `XQ/WQ`, row-major 1x32 E8M0 scales, BF16 `Y`, plain WQ, split-K on kids 500--504 (`batch * M <= 65535` when splitting); `gemm_afp4wfp4_opus` is one more backend next to Triton `gemm_afp4wfp4`, not a replacement: same operands (`x, w, x_scales, w_scales, dtype, y`), BF16 output only, no `config` / `skip_reduce` / `backend`; it picks the kid by heuristic (`kernelId` / `splitK` override). Opt-in: no aiter op routes to it. Enabled on a 256-CU device only (`A4W4_PLAIN_CUS`; the heuristic is calibrated on CU256 only), so every plain call on another CU count (a 128-CU chip, a compute partition) raises |
| `a4w4` (`layout="bpreshuffle"`) | gfx950 CU128 / CU256 kids 0--25 (pre-compiled) and 410--416 (JIT) | GEMM or BMM; the operands of `aiter.gemm_a4w4(..., bpreshuffle=True)`: row-major FP4x2 `XQ`, `shuffle_weight(16, 16)` `WQ`, `e8m0_shuffle` 1x32 E8M0 scales, BF16 `Y`; `N % 16 == 0`, `K % 256 == 0`; split-K on kids 21--25 and 410--416 (`batch * M <= 65535` when splitting). `aiter.gemm_a4w4` routes tuned-CSV rows whose `kernelName` is an OPUS instance name to it. Same (CU, kid) namespace as the plain kids; each launch entry only runs the kids of its layout |

Empty family tables on another architecture are valid capability states. A
kid registered for another architecture is rejected before family launch.

## Examples

### A16W16 GEMM and BMM

```python
import torch
from aiter.ops.opus import opus_bmm, opus_gemm

XQ = torch.randn((64, 512), device="cuda", dtype=torch.bfloat16)
WQ = torch.randn((64, 512), device="cuda", dtype=torch.bfloat16)
Y = torch.empty((64, 64), device="cuda", dtype=torch.bfloat16)

# The caller/tuner has already chosen gfx950 kid 200 and split_k 2.
opus_gemm(XQ, WQ, Y, kid=200, split_k=2)

XQ_b = torch.randn((8, 64, 512), device="cuda", dtype=torch.bfloat16)
WQ_b = torch.randn((8, 64, 512), device="cuda", dtype=torch.bfloat16)
Y_b = torch.empty((8, 64, 64), device="cuda", dtype=torch.bfloat16)
opus_bmm(XQ_b, WQ_b, Y_b, kid=200, split_k=2)
```

`opus_gemm` requires 2D tensors; `opus_bmm` requires batch-first 3D tensors.
Inputs are K-contiguous and `Y` is N-contiguous. gfx1250 two-stage workspace
kernels require BMM batch one; pre-built CO kernels support batched inputs.
Exact instances can impose additional tile, output
dtype, bias, or K-loop constraints. The BMM example is a direct exact-API call;
there is no current `batched_gemm_bf16_OPUS` high-level wrapper.

A16 bias follows the `F.linear` output-feature convention: `[N]` broadcasts
across batch and `[batch,N]` supplies a separate bias for each batch.

### gfx950 A8W8 without scales

```python
from aiter.ops.opus import opus_gemm

Y = torch.empty((M, N), device=XQ.device, dtype=torch.float32)
opus_gemm(XQ, WQ, Y, kid=2)
```

The general `aiter.gemm_a8w8` API remains the scaled CK/Triton operation and
requires both `x_scale` and `w_scale`; omitting scales does not select OPUS.

### gfx950 A8W8 blockscale

```python
from aiter.ops.opus import opus_gemm

opus_gemm(
    XQ,
    WQ,
    Y,
    kid=1,
    x_scale=x_scale,
    w_scale=w_scale,
)
```

The group contract is 1x128x128. GEMM scales are contiguous FP32
`[M,K/128]` and `[N/128,K/128]` tensors. This family does not accept
`opus_bmm`. The general `aiter.gemm_a8w8_blockscale` dispatcher remains a
BF16/FP16 CK/CKTile/ASM/Triton API; FP32 output is available only through the
explicit OPUS exact-kid call above.

### gfx950 MXFP8 BMM

```python
Y = torch.empty((G, M, N), device=XQ.device, dtype=torch.bfloat16)
opus_bmm(
    XQ,                    # [G,M,K], batch-first and K-contiguous
    WQ,                    # [G,N,K], batch-first and K-contiguous
    Y,
    kid=8311,              # exact global id; family-local id 311
    layout="mxscale_bmm",
    x_scale=x_scale,       # [G,M,K/128], one-byte E8M0
    w_scale=w_scale,       # [G,N/128,K/128], one-byte E8M0
    split_k=1,
)
```

The 45 MXFP8 BMM kernels use global ids `8000 + family_local_kid`; the
family-local ids remain recognizable while sharing the canonical
`kernels_list` without colliding with existing GEMM ids. The public layout
name is strictly `mxscale_bmm`. Internally, the family adapter passes zero-copy
`[M,G,*]` transpose views to the unchanged raw kernel ABI.
The high-level tuned caller remains
`aiter.batched_gemm_a8w8_mxscale`. Its cold-path tuned-row, padded-M,
local-to-global-id and heuristic selection live in `policy.py` beside the A16
caller policy.
The caller caches the final id/split pair per shape: split-one enters the
checked raw launcher directly, while workspace launches call `opus_bmm`.

### gfx942 blockscale bpreshuffle

```python
from aiter.ops.shuffle import shuffle_weight

WQ_shuffled = shuffle_weight(WQ, layout=(16, 16))
opus_gemm(
    XQ,
    WQ_shuffled,
    Y,
    kid=11000,
    layout="bpreshuffle",
    x_scale=x_scale,
    w_scale=w_scale,
)
```

`layout="bpreshuffle"` is a declaration of WQ content, not something Tensor
shape or strides can prove. Kid 11000 requires batch one, exact 128-wide N/K
tiles, BF16 output, and its registered scale storage contracts. The high-level
`gemm_a8w8_blockscale_bpreshuffle` dispatcher enters this OPUS route only when
the tuned row has `libtype=opus`; CK, CKTile, ASM and Triton rows remain on
their respective backends.

On gfx950 the family holds the MXFP8 kids that a tuned
`gemm_a8w8_blockscale_bpreshuffle` row with `libtype=opus` names. What a kid
runs and what it declines are separate:

| Input | OPUS kid | Public GEMM |
|---|---|---|
| Any M >= 1, including an M off the tile, off the 16-row scale vector or odd | runs | the row's kid |
| BF16 `Y` past 2 GiB (each tile takes a 64-bit `Y` base) | runs | the row's kid |
| N off the kid's `B_N`, or K off `split_k * B_K` | launcher error | FlyDSL BMM |
| K past the kid's `max_k`, or M past its `max_m` (direct_b and staged_b: 1024) | launcher error | FlyDSL BMM |
| A (`M * K` bytes) or B (`N * K` bytes) past `INT32_MAX` | launcher error | FlyDSL BMM |
| Split-K kid whose FP32 workspace (`4 * split_k * M * N` bytes) passes `UINT32_MAX` | launch error | FlyDSL BMM |

`a8w8_mxscale_bpreshuffle_supports_shape` is that contract; the dispatcher
declines the row when it is false. A public GEMM result on a declined row is
the fallback's and is not OPUS coverage of that input: validate a kid by
naming it to `opus_gemm`, or by checking that the public call reached it.
`op_tests/test_opus_co_integration.py` does the first for the M tail and a `Y`
past 2 GiB, and asserts the fallback and its result on each declined bound.

### gfx950 BF16 grouped GEMMs

The DeepGEMM-interface grouped GEMMs of a MoE grouped linear (fwd, dgrad,
wgrad) are separate entry points, not `opus_gemm` kids:

```python
from aiter.ops.opus import (
    k_grouped_bf16_gemm_tn_contiguous,
    m_grouped_bf16_gemm_nn_contiguous,
    m_grouped_bf16_gemm_nt_contiguous,
    m_grouped_bf16_gemm_nt_masked,
)

# fwd: a [M, K], b [G, N, K], d [M, N]
m_grouped_bf16_gemm_nt_contiguous(a, b, d, grouped_layout)
# fwd on packed rows: M is the sum of the experts' token counts
m_grouped_bf16_gemm_nt_contiguous(a_packed, b, d_packed, packed_layout)
# wgrad: a [R, M], b [R, N], d [G, M, N] (fp32 or bf16), group_rows [G]
k_grouped_bf16_gemm_tn_contiguous(a, b, d, group_rows)
# wgrad on packed rows: R is the sum of the experts' token counts
k_grouped_bf16_gemm_tn_contiguous(a_packed, b_packed, d, group_rows, pad=False)
```

Shapes and dtypes are in the docstring of `gemm_op_a16w16_grouped.py`.

All groups in one call of these DeepGEMM-style interfaces share the logical
output width `N`. NT and NN accept different valid row counts `M_g` for each
expert. In TN each expert has its own reduction length and produces an
`[M, N]` matrix.

A distinct `(M_g, N_g)` for each expert goes through the per-group views,
lists with one 2-D view per group (the shapes come from the views, nothing is
read back from the device):

```python
from aiter.ops.opus import (
    grouped_bf16_gemm_nn,
    grouped_bf16_gemm_nt,
    grouped_bf16_gemm_tn,
)

# d[g] = a[g] @ b[g].T: a[g] [M_g, K], b[g] [N_g, K], d[g] [M_g, N_g]
grouped_bf16_gemm_nt(a_views, b_views, d_views)
# d[g] = a[g] @ b[g]: b[g] [K, N_g]
grouped_bf16_gemm_nn(a_views, b_views, d_views)
# d[g] = a[g].T @ b[g]: a[g] [R_g, M_g], b[g] [R_g, N_g], d[g] [M_g, N_g]
grouped_bf16_gemm_tn(a_views, b_views, d_views)
```

The per-group views always run one dense GEMM per group. Groups of one `N` in
one packed tensor run on the native kernels through the shared-width
interfaces above.

#### Native path and backup

Every entry point computes every valid request. The native OPUS kernels take:

- a gfx950 device with the grouped images built;
- M-grouped: any `K >= 1` (the kernel cuts its last K tile of 64 at `K`);
  `a` and `b` are read as stored, with any row pitch and any element-aligned
  base, `b` K-contiguous `[G, N, K]` or N-contiguous `[G, K, N]`; rows of
  `a` / `d` contiguous; a 16-byte aligned base of `d`. With an odd number of
  contiguous elements per row (`K`, or `N` of an NN weight) the kernel's last
  load reads one element after the operand: an operand that ends on a page
  boundary at the end of its device allocation runs on the backup;
- K-grouped: row-major `a` / `b` / `d` of any widths and row pitches. With an
  odd width the kernel's last load reads one element after the last row: as
  above, an `a` / `b` that ends on a page boundary at the end of its device
  allocation runs on the backup;
- shapes inside the kernels' 32-bit byte offsets and plan / grid limits.

A valid request outside that is selected before any launch, from host facts
only (shapes, strides, base pointers, the end of the device allocation, the
device and the launcher's checked bounds: the launcher returns a status instead of
launching), and runs one dense GEMM per group. The backup reads the layout on
the host and raises `ValueError` for an invalid one. Invalid requests (dtypes,
shapes that do not match, outputs that overlap) raise on either path; a device
trap is never used to pick the backup. The one layout-dependent bound, an
unsplit K-grouped group past the 32-bit offsets, can only occur when `R`
itself is past that bound: only then is the layout read back to choose.

`aiter.ops.opus.gemm_op_a16w16_grouped.last_dispatch` holds the `(path, reason)`
of the last call: `("opus", None)` or `("per_group", "device" | "shape" |
"layout" | "bounds")`.

#### `grouped_layout` contract

The kernels read `grouped_layout` on the GPU; by default nothing is read back
to the host, so the host cannot validate its contents:

- M-grouped contiguous (`int32 [M]`) gives each row's group ID, `-1` for a
  row of no group. IDs must be `< G` and each group occupies one consecutive
  run of rows. A run starts at any row and `M` is arbitrary, so packed rows
  and rows padded with `-1` (for example every group to 128 rows) go through
  the same call. A `-1` row is neither read nor written.
- K-grouped (`int32 [G]`, the rows of each group): group `g` takes the rows
  after the previous groups, each rounded up to 128 rows, and ends by row `R`
  (the last group needs no padding). The counts are the same for padded and
  for packed rows, so packed rows need `pad=False`: group `g` then starts
  right after group `g - 1`. Without a split (bf16 `d`, or
  `seg_len=0`) a group has at most
  `INT_MAX / (2 * max(row pitch of a, b)) - 64` rows.

On the native path a layout outside the contract never computes wrong rows
silently: the plan kernel traps and **the process fails**. The failure does not name the row or
the group, and because launches are asynchronous it can surface at a later
launch or synchronization rather than at the offending call.

#### Debugging a layout failure

The symptom is one of:

- the runtime aborts with `HSA_STATUS_ERROR_EXCEPTION`;
- a later launch raises a HIP `launch failure`.

Rerun the same call with `check_layout=True`:

```python
m_grouped_bf16_gemm_nt_contiguous(a, b, d, grouped_layout, check_layout=True)
```

It verifies `grouped_layout` on the host before any launch and raises a
`ValueError` that names the offending row or group. The check reads the layout
back (one device-to-host synchronization per call: it waits for the GPU work
queued before it), so it is off by default; enable it while debugging, or
permanently where the layout comes from untrusted code. It is skipped under
FakeTensor / meta tracing. The masked entry point takes no layout and has no
such check.

### gfx950 FP8 blockscale grouped GEMMs

The DeepGEMM-interface grouped GEMMs of a MoE grouped linear (fwd, dgrad,
wgrad) are separate entry points, not `opus_gemm` kids:

```python
from aiter.ops.opus import (
    k_grouped_fp8_blockscale_gemm_tn_contiguous,
    m_grouped_fp8_blockscale_gemm_nn_contiguous,
    m_grouped_fp8_blockscale_gemm_nt_contiguous,
    m_grouped_fp8_blockscale_gemm_nt_masked,
)

# fwd: a [M, K], a_scale [M, KB], b [G, N, K], b_scale [G, NB, KB], d [M, N]
m_grouped_fp8_blockscale_gemm_nt_contiguous(a, a_scale, b, b_scale, d, grouped_layout)
```

`KB = ceil(K / 128)` and `NB = ceil(N / 128)`: one E8M0 scale per 128
elements, and the last, partial block of a dimension has its own scale.
Shapes, dtypes and scale storage are in the docstring of
`gemm_op_a8w8_blockscale_grouped.py`.

All groups in one call of these DeepGEMM-style interfaces share `N` (K-grouped:
`M` and `N`). M-grouped NT, NN and masked GEMMs accept different valid row
counts `M_g`. K-grouped TN accepts different reduction lengths `K_g`, with
every result shaped `[M, N]`. Shared `N`, the `K` of the M-grouped GEMMs,
masked `max_m`, and the `M` of a TN output can be odd. The input, scale and
output tensors can use tight row pitches in their required storage orders.

A distinct `(M_g, N_g)` for each group goes through the per-group views,
sequences with one 2-D view per group (the shapes come from the views, nothing
is read back from the device):

```python
from aiter.ops.opus import (
    grouped_fp8_blockscale_gemm_nn,
    grouped_fp8_blockscale_gemm_nt,
    grouped_fp8_blockscale_gemm_tn,
)

# d[g] = (a[g] * a_scale[g]) @ (b[g] * b_scale[g]).T, bf16 d[g] [M_g, N_g]:
# a[g] [M_g, K_g], a_scale[g] [M_g, KB_g], b[g] [N_g, K_g], b_scale[g] [NB_g, KB_g]
grouped_fp8_blockscale_gemm_nt(a, a_scale, b, b_scale, d)
# d[g] = (a[g] * a_scale[g]) @ (b[g] * b_scale[g]): b[g] [K_g, N_g], b_scale[g] [KB_g, NB_g]
grouped_fp8_blockscale_gemm_nn(a, a_scale, b, b_scale, d)
# d[g] = (c[g] +) (a[g] * a_scale[g]).T @ (b[g] * b_scale[g]), fp32 or bf16 d[g] [M_g, N_g]:
# a[g] [R_g, M_g], b[g] [R_g, N_g], a_scale[g] / b_scale[g] [ceil(R_g / 128), M_g / N_g]
grouped_fp8_blockscale_gemm_tn(a, a_scale, b, b_scale, d, c=None)
```

The per-group views always run one dense GEMM per group (the backup below).
Groups of one `N` in one packed tensor run on the OPUS kernels through the
shared-width interfaces above.

#### Native path and backup

Every entry point computes every valid request. The OPUS kernels take:

- a gfx950 device with the grouped images built, and `a` / `b` in its e4m3
  encoding (`float8_e4m3fn`);
- M-grouped: any `K` of at least one column; the rows of `a` / `d` contiguous,
  at any row pitch; `b` K-contiguous `[G, N, K]` or N-contiguous `[G, K, N]`
  with `b_scale` stored the same way; `a_scale` M-contiguous (storage
  `[KB, M]`, e.g. per_1x128 quant with `transpose_scale`); a scale dimension
  of one block has no storage order, so `a_scale` `[M, 1]` (`K = 128`) is
  taken however it is strided; at most 4096 groups (contiguous);
- K-grouped: `a`, `b`, the scales and the matrices of `d` row-major, of any
  widths and row pitches; `c` with the strides of `d`, or `d` itself;
- a contiguous layout tensor, and shapes inside the kernels' 32-bit byte
  offsets and plan / grid limits.

The kernels read nothing past a tensor: the loads of `a`, `b`, `c` and the
scales are bounded by the tensor (what lies past it reads as 0) and the layout
is indexed inside its length. Odd widths and a tensor that ends its device
allocation are taken like any other. A `K` off the 128 grid ends in a K tile
of `K % 128` columns with its own scale block: before that tile is read, the
kernel cuts its copies of `a` and of a K-contiguous `b` at `K`, so that what
follows column `K` in a row (the row pitch, the next row) enters no product.
The K tiles before it run as for a whole `K`, and the cut takes about 1 % of a
tile's time. What such a `K` costs is its storage: rows that do not start on
64-byte boundaries, as those of any tight pitch off that grid, are copied more
slowly. Measured on gfx950 (32 groups of 512 rows, `N = 4096`): `K = 6144`
runs at 2045 TFLOPS, `K = 6200` stored tight at 1612, and `K = 6200` with the
rows of `a` and `b` 6272 bytes apart at 2048.

A valid request outside that (`K = 0`, another scale or operand layout, a CPU
tensor or another GPU, the other e4m3 encoding, a bound) is
selected before any launch, from host facts only (shapes, strides, dtypes, the
device and the launcher's checked bounds: the launcher returns a status instead
of launching), and runs one dense GEMM per group in torch. The backup keeps
what the kernels compute: the operands are dequantized with their E8M0 block
scales (the byte `e` scales by `2^(e - 127)`, 255 is NaN) and accumulated in
float64, the result is rounded to the dtype of `d`, an fp32 `d` adds `c`
(which may be `d`: in-place `+=`), a group without rows gives `c[g]` or 0, and
the rows of no group are neither read nor written. It reads the layout on the
host and raises `ValueError` for an invalid one. It is the path of what the
kernels do not take, not a fast one: measured on a gfx950 GPU at the shapes of the
test's sweep (32 groups of 64 - 2048 rows, a 4096 x 6144 weight), a call takes
11 - 61 ms where the kernels take 0.2 - 2.2 ms.

Invalid requests (dtypes, shapes that do not match, a `d` whose elements
overlap, tensors on two devices) raise `ValueError` on either path, before
anything is written; a device trap is never used to pick the backup. The one
layout-dependent bound, an unsplit K-grouped group past the 32-bit offsets,
can only occur when `R` itself is past that bound: only then is the layout
read back to choose.

`backend=` pins the path of a shared-width call: `None` (default) chooses as
above, `"per_group"` forces the backup, and `"opus"` forces the kernels and
raises `RuntimeError` for a request they do not take.
`aiter.ops.opus.gemm_op_a8w8_blockscale_grouped.last_dispatch` holds the
`(path, reason)` of the last call: `("opus", None)` or `("per_group", "forced"
| "device" | "shape" | "layout" | "bounds")`. An entry point logs a warning
the first time it leaves the kernels for a reason.

#### `grouped_layout` contract

The kernels read `grouped_layout` on the GPU; by default nothing is read back
to the host, so the host cannot validate its contents:

- M-grouped contiguous (`int32 [M]`) gives each row's group ID. IDs are `< G`
  and each group occupies one consecutive run starting at any row. Both
  packed groups and groups separated by padding (`-1`, or any negative ID) are
  accepted. Padding rows are neither read nor written.
- Masked (`masked_m`, `int32 [G]`) gives the rows of each group; a count below
  0 is read as 0 and one above `max_m` as `max_m`.
- K-grouped (`int32 [G]`) stores each group's valid token count `K_g` (a
  negative count is read as 0). With `pad=True` (default), round each group's
  operand rows up to 128 and use `R / 128` scale rows. With `pad=False`,
  consecutive groups use `K_g` operand rows each, with no gaps. In both modes
  the scales of each group occupy `ceil(K_g / 128)` consecutive rows in each
  scale tensor. Without a split (bf16 `d` or `seg_len=0`), the kernels take
  groups of at most `INT_MAX / max(row pitch of a, b) - 128` rows; a longer
  one runs on the backup.

On the OPUS path a layout outside the contract never computes wrong rows
silently: the plan kernel traps and **the process fails**. The failure does
not name the row or the group, and because launches are asynchronous it can
surface at a later launch or synchronization rather than at the offending
call. The backup has the layout on the host and raises a `ValueError` instead.

#### Debugging a layout failure

The symptom is one of:

- the runtime aborts with `HSA_STATUS_ERROR_EXCEPTION`;
- a later launch raises a HIP `launch failure`.

Rerun the same call with `check_layout=True`:

```python
m_grouped_fp8_blockscale_gemm_nt_contiguous(
    a, a_scale, b, b_scale, d, grouped_layout, check_layout=True
)
```

It verifies `grouped_layout` on the host before any launch and raises a
`ValueError` that names the offending row or group. The check reads the layout
back (one device-to-host synchronization per call: it waits for the GPU work
queued before it, then spends 20 - 150 us on the host), so it is off by
default; enable it while debugging, or permanently where the layout comes from
untrusted code. It is skipped under FakeTensor / meta tracing. The masked entry
point takes no layout and has no such check.

## Tuning compatibility

The exact public APIs execute a caller-selected kid. A16 production tuning
continues through `csrc/gemm_a16w16/gemm_a16w16_tune.py`; plain A8W8 and
MXFP8 BMM use `csrc/opus_gemm/opus_gemm_a8w8_tune.py` and
`csrc/opus_gemm/opus_bmm_mxscale_tune.py`, respectively.

The CK-owned blockscale tuner remains unchanged. Its legacy
`opus_gemm_a8w8_blockscale_bpreshuffle_tune(...)` import is retained in
`gemm_op_a8w8.py` and calls the bpreshuffle family launcher directly.

### Plain A8W8 GEMM

`csrc/opus_gemm/opus_gemm_a8w8_tune.py` tunes the gfx950 no-scale and ordinary
blockscale GEMMs. It accepts the existing GEMM tuner options; CSV `scaleAB`
selects the scale mode, so there is no `--family` option.

```bash
# Run from the repository root.
export PYTHONPATH="$PWD"
export ROCR_VISIBLE_DEVICES=0
export HIP_VISIBLE_DEVICES=0

cat > /tmp/opus_a8w8_shapes.csv <<'CSV'
M,N,K,dtype,outdtype,bias,scaleAB,bpreshuffle
64,4096,4096,fp8,fp32,False,False,False
128,4096,4096,fp8,fp32,False,False,False
64,4096,4096,fp8,fp32,False,True,False
128,4096,4096,fp8,fp32,False,True,False
CSV

python3 csrc/opus_gemm/opus_gemm_a8w8_tune.py \
  --input_file /tmp/opus_a8w8_shapes.csv \
  --tuned_file /tmp/opus_a8w8_tuned.csv \
  --libtype opus --mp 1

python3 csrc/opus_gemm/opus_gemm_a8w8_tune.py \
  --run_config /tmp/opus_a8w8_tuned.csv --libtype opus --mp 1
```

`-i/--untune_file` and `-o/--tune_file` are equivalent aliases. Missing
`dtype`, `outdtype`, and `scaleAB` columns default to FP8, FP32, and `False`.
`scaleAB=True` uses FP32 scales with the registered 1x128x128 group contract.
Both modes require contiguous inputs/output, no bias or preshuffle, and
`splitK=0`. Candidates come from the canonical registry and are checked against
an independent FP32 dequantize-and-matmul reference. The default `--errRatio 0`
rejects any element outside `rtol=atol=1e-2`.

The output key includes `gfx,cu_num,M,N,K,dtype,outdtype,scaleAB`, so both
scale modes can coexist for the same shape. `--all` retunes the input rows;
`--profile_file` records all candidates. `--run_config` executes the saved
`kernelId` through `opus_gemm` with preallocated FP32 output; without a path it
reads `--tuned_file`. Callers own this CSV lookup. For M padding, allocate and
zero-pad XQ, pad `x_scale` rows with finite scales (for example 1), call the
saved kid with padded output, then slice back to the original M.

## A16 Torch workspace

Workspace ownership is call-scoped and remains in Torch:

```text
validate exact kid and split_k
  -> derive immutable workspace plan from the exact instance
  -> reuse caller workspace or torch.empty for this call
  -> _launch_a16w16_backend
```

There is no process-global Tensor, pointer registry, HIP allocator, or prewarm
API. The bounded public-contract and A16 launch-plan caches store only registry
metadata, integers, dtypes, option-presence flags and shapes; they never retain
Tensor objects, data pointers, devices, streams or workspaces.

Let `padded_M=ceil_div(M,B_M)*B_M` and
`padded_N=ceil_div(N,B_N)*B_N`:

| Architecture/family | Workspace shape | Instance storage |
|---|---|---|
| gfx950 two-stage | `[workspace_capacity_split_k,batch,padded_M,padded_N]` | FP32 |
| gfx942 two-stage | `[workspace_capacity_split_k,batch,padded_M,padded_N]` | exact BF16/FP32 dtype |
| gfx1250 two-stage | `[workspace_capacity_split_k,padded_M,padded_N]` | FP32 |
| gfx1250 pre-built CO direct | none | none |
| gfx1250 fused | not publicly registered | factory/emitter/source retained for repair |

For gfx942, `abi_split_k` records the converged value passed to the launcher.
`workspace_capacity_split_k` uses the same value, so automatic allocation
reserves one workspace slice per launched split.

An explicit workspace must be on the XQ device, contiguous, 16-byte aligned,
of the exact instance dtype, and large enough for the final split. Larger
caller-provided workspaces are also accepted. A direct kid requires
`workspace=None`.

gfx1250 two-stage kids require `M <= 65535`, including `split_k=0/1`, because
their separate reducer places one logical row in each `grid.y` block. The
tuner excludes larger M, policy rejects stale split-K rows, and exact launch
checks the limit before either kernel runs. Larger M can use a compatible
tuned CO kid; the gfx1250 heuristic only selects two-stage kids and requests
tuning when this limit is exceeded.

gfx1250 clusterlaunch exact kids round the physical launch grid up to complete
clusters; tile-less workgroups exit inside the pipeline. This does not change
the logical workspace shape above. The experimental fused family is disabled,
so no fused kid in `[27000,30000)` can be resolved through the public registry.
The `[21000,27000)` band belongs to pre-built CO kids, which are direct and
therefore never request a workspace.

gfx942 BF16-workspace kids `10210`, `10213`, and `10216` are exact ids. Their
registered exact-N contract is `{64,128,256,384,512,1024,2048}`. A different N
or an FP32 `Y` is rejected by the strict `opus_gemm`/`opus_bmm` exact APIs; they
never redirect. To preserve the former shape-driven API, `gemm_a16w16_opus`
maps `10210` to `10200` and `10213` to `10203` for a non-exact N. Kid `10216`
has no FP32-workspace sibling and remains rejected.

## MXFP8 BMM Torch workspace

MXFP8 BMM follows the same ownership rule: Python either uses the caller's
contiguous FP32 Tensor or creates a call-scoped `torch.empty`; C++ receives a
direct pointer and never retains it. Two-stage split-K uses
`split_k * G * padded_M * padded_N` FP32 elements. The fused family stores its
partials and aligned tile counters in one FP32 Tensor. `split_k == 1` and
families that do not consume workspace reject a supplied Tensor.

`launch_plan.py` owns the shared immutable workspace specification plus the
family-specific A16W16 and A8W8 plans. Its `A8W8MxscaleBMMPlan` records the
resolved exact kid, the split-K value passed to the ABI and an optional
`WorkspaceSpec`. `gemm_op_a8w8.py` only adapts logical layouts, materializes
that workspace and invokes `_launch_a8w8_backend`.

For gfx950 kid 8326, only the `split_k > 1`, `D_OUT=void` workspace
specialization sets `PRELOAD_SF_LDS=false` to avoid the ROCm 7.2.4 compiler
failure. Its direct BF16/FP32 `split_k == 1` specializations keep
`PRELOAD_SF_LDS=true`.

## A8 pybind backend

All three non-MX A8 GEMM adapters and the MXFP8 BMM executor enter one
low-level facade:

```text
validated family + resolved kid + physical Tensor views
  -> _launch_a8w8_backend
       -> no-scale pybind raw launcher
       -> plain blockscale pybind raw launcher
       -> blockscale-bpreshuffle pybind raw launcher
       -> MXFP8 BMM pybind raw launcher
```

## Graphs and streams

Automatic `torch.empty` during graph capture uses the graph-private pool.

A CO image is opened and registered on the first call to its launcher. That
first load must happen before graph capture; warm-up followed by capture/replay
is supported, while first-ever loading inside capture is not. `import aiter`
sets `OPUS_GEN_CO_DIR` to the packaged `csrc/opus_gemm/gen_co` directory, and an
explicit environment value overrides it for testing locally rebuilt images.

## Build-time subset compile

Tuned CSVs, the last successful compiled-kids sidecar, and additional tuner
candidates passed through `--extra_kids` are build inputs only. Their valid
non-BMM OPUS ids are unioned with:

- `DEFAULT_COMPILED_KIDS_BY_ARCH`, the exact-id compile floor containing every
  A16 caller-side heuristic result;
- mandatory A8 ids (`gfx950: {1,2}`, `gfx942: {11000}`).

This controls which launchers enter a subset `.so`.  The high-level A16 caller
may read a tuned row at runtime, but the public/C++ path receives only its
resolved id. Calling a known non-BMM registry kid that was omitted from a
subset build produces an uncompiled-id error. A gfx950 build emits all 45
MXFP8 BMM routes as one deduplicated family so every registered BMM id remains
exact-routable. A gfx1250 build keeps all 219 available CO host launchers in its
default compile floor; their device code remains in the packaged `.co` files.
The sidecar records all emitted ids, including the deduplicated BMM family.
An explicit `--extra_kids` request that is unknown, outside the target
architectures, or excluded by `--kernel_tag` fails codegen before the sidecar
is updated.

The canonical sidecar is `{bd_dir}/compiled_kids_opus.json`, outside the
per-module build directory so it survives `clear_build`. Tuners synchronously
build candidates before spawning workers. They pass requests through
`--extra_kids` without expanding the canonical sidecar in advance. JIT uses
`blob.staging` for generated working files, installs the binary, then publishes
the generated sidecar and a receipt binding its contents to that binary.
Runtime exact dispatch does not read this sidecar.

A tuner skips rebuilding only when the sidecar and its receipt match the
required kids and installed binary. Missing or stale metadata triggers a
rebuild. An explicit `AITER_REBUILD` request runs once in the parent even on
a cache hit; successful preparation sets `AITER_REBUILD=0` for workers. A
failed compile restores the original environment and preserves the previous
successful metadata. See [transactional JIT cache](../../../docs/jit_cache.md)
for recovery and storage requirements.

## Migration

For new exact-id integrations, allocate `Y`, resolve the final id in the
caller, use `opus_gemm` for logical 2D calls, and use `opus_bmm` for
batch-first 3D calls. The retained `gemm_a16w16_opus` entry preserves the
former A16W16 shape-driven behavior: explicit id, then OPUS-only tuned lookup,
then the migrated per-architecture heuristic. Do not infer the operation from
dtype or expose the physical 3D raw ABI of a GEMM-only A8 family as public
BMM. The A8 family module exports only its legacy tuner compatibility name.

## Validation

Run the retained OPUS numerical tests on matching target GPUs rather than
treating architecture skips as coverage:

```bash
pytest -q op_tests/test_opus_a16w16_gemm.py
PYTHONPATH=. python3 op_tests/test_opus_a8w8_bmm.py \
  -g 2 -s 16,1024,4096 -d bf16
```

In particular, gfx942 and gfx1250 validation must run on matching hardware; a
skip on another architecture is not a pass for that target.

## Source map

| Path | Role |
|---|---|
| `__init__.py` | thin public `opus_gemm`/`opus_bmm` delegates and lazy `gemm_a16w16_opus` compatibility entry |
| `dispatch.py` | public contract validation and strict exact-kid family routing |
| `_arch.py` | per-explicit-device architecture/CU scalar cache |
| `policy.py` | A16 tuned/heuristic candidate selection plus MXFP8 tuned CSV discovery, padded-M lookup, local-to-global kid normalization and heuristic fallback |
| `launch_plan.py` | shared `WorkspaceSpec`, A16 exact-kid/split-K planning, and A8 family contract/MXFP8 BMM planning |
| `gemm_op_a16w16_grouped.py` | gfx950 BF16 grouped GEMM entry points (M-grouped NT / NN / masked, K-grouped TN), host layout checks and their raw launch bindings |
| `gemm_op_a8w8.py` | three non-MX A8 GEMM adapters, the legacy bpreshuffle tuner compatibility entry, MXFP8 BMM workspace materialization, and the unified `_launch_a8w8_backend` over four pybind raw bindings |
| `csrc/opus_gemm/opus_gemm_a8w8_tune.py` | plain A8W8 no-scale/blockscale tuner and saved-kid CSV replay |
| `gemm_op_a8w8_blockscale_grouped.py` | gfx950 FP8 blockscale grouped GEMM entry points (M-grouped NT / NN / masked, K-grouped TN, per-group views), the dispatch between the OPUS kernels and the per-group torch backup, host layout checks and the raw launch bindings |
| `moe_stage1_a8w4.py` | A8W4 MoE stage-1 runtime binding and launcher |
| `moe_stage2_a8w4.py` | A8W4 MoE stage-2 runtime bindings and launchers |
| `../gemm_op_a8w8.py` | general scaled CK/CKTile/ASM/Triton A8 dispatchers plus the tuned-row OPUS bpreshuffle route |
| `../batched_gemm_op_bf16.py` | existing high-level CK BF16 BMM path; it is not an OPUS A16W16 BMM wrapper |
| `../batched_gemm_op_a8w8.py` | MXFP8 high-level caller, scalar launch cache, output allocation and split-one/workspace execution choice |
| `../../../csrc/opus_gemm/` | canonical registry, C++ family launchers, codegen, traits and pipelines |
