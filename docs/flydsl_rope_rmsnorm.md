# gfx1250 RoPE and RMSNorm paths

Standard non-T5 BF16 RMSNorm uses FlyDSL by default on the gfx1250 family for 2-D
inputs with 1..4096 rows and widths 64, 512, 1024, 4096 or 8192. Input rows may
be pitched; the inner axis and weight must be contiguous. Other common shapes
use HIP. T5 keeps main's model-sensitive HIP route for eligible common shapes;
fp32 and generic shapes retain opus dispatch.

The `standard_rmsnorm` AOT factory keys the device, width, row stride, thread
count and rows per block. Its replayed entry varies the input and output rows;
launches use the input device's raw stream. A first cache miss still builds
an entry; AOT is not a claim of zero cold-start cost.

Inverse RoPE defaults to FlyDSL only for BF16, row scales, group size 32,
head width 512, rotary width 64, and `(rows, heads)` of `(65, 64)` or `(300, 64)`.
All operands must be contiguous. Other shapes keep native dispatch.
The bounded experimental path additionally accepts heads 8, 16, 32 or 64 and
up to 512 rows. An Inf amax invalidates the whole quantization group without
changing its neighbor.

## Temporary controls

Both controls are read once at import; restart the process after changing one.
They accept `1/true/yes/on`, ignoring case and surrounding spaces, to enable.
`0/false/no/off` disable.

| Control | Default | Purpose and removal condition |
|---|---|---|
| `AITER_FLYDSL_STANDARD_RMSNORM` | enabled | Temporary rollback to HIP for the supported subset. Remove after gfx1250 downstream correctness, graph replay and host-inclusive performance coverage is part of CI. |
| `AITER_FLYDSL_INVERSE_ROPE_MXFP8` | unset: shape-derived automatic selection | `0` disables FlyDSL; `1` forces only the bounded experimental range above. Remove the override after that range has correctness, special-value, graph and same-GPU performance coverage; expand the default only for retained shapes. |

## Backend helper scope

`try_cached_rope` and `dual_norm` are backend helpers used by the existing op
tests. They currently have no production callers and do not add dispatch to
the existing public fused ops. Their separate contracts permit direct backend
comparison without changing those ops' scale/layout and mutation contracts.
Production integration must happen through those public dispatchers in a
follow-up change after their caller contracts are established.

Cached interleaved RoPE accepts contiguous BF16 rows, including packed rotary
tails and odd head widths, and leaves invalid-position rows unchanged. Pitched
rows return `False` without modifying storage. Dual RMSNorm accepts the tested
query/key width pairs `(512, 256)`, `(1280, 512)` and `(1536, 1024)`, up to 4096
rows, including pitched projections. Unsupported architectures return `False`
or `None`, respectively; tests assert these gates on gfx942/gfx950.

The runtime gates include `gfx1250-strict`. Runtime results on gfx1250 do not
constitute validation on that distinct hardware revision.
