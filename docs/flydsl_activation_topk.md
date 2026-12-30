# FlyDSL activation and TopK dispatch

On gfx1250, contiguous BF16 `[gate | up]` inputs use FlyDSL SiLU-mul by
default when the output shape matches, each output row contains whole
128-bit vectors, and the clamp limit is nonnegative. A zero limit skips
clamping, including for NaN inputs. The activation is multiplied by `up`
after the reciprocal multiplication, following the dense HIP source order.
Unsupported inputs retain the existing backend.

The paths are not bit-identical: compiled exponential/fast-math lowering can
put an FP32 product on opposite sides of a BF16 rounding midpoint. Tests bound
normal-output differences to one BF16 ulp and independently compare with an
FP32 torch reference. NaN/Inf classification must match exactly. HIP flushes
FP32 denormals while FlyDSL preserves them, so subnormal outputs use the FP32
normal threshold as their absolute tolerance.

`AITER_FLYDSL_SILU_MUL` defaults to enabled. It is a temporary rollback switch
for the default backend change; `0`, `false`, `no`, or `off` disable the new
route. Remove it after gfx1250 special-input/device-cache regression checks
and the downstream MoE integration checks are part of the required CI.

The gfx1250 sqrtsoftplus router serves 384 experts/top-6. It defaults to
FlyDSL for 65..257 rows, with one wave32 per block below 256 rows and four
waves per block at 256..257. Larger calls keep the existing backend.
`AITER_V41_FLYDSL_TOPK` defaults to disabled and temporarily permits the
1..64-row FlyDSL path for comparisons. It does not extend the 257-row cap.
Remove this comparison switch when the small-row regressions are resolved
and the default shape selector has been validated. Boolean values are
case-insensitive; `1`, `true`, `yes`, and `on` enable either switch.

The gfx950 sqrtsoftplus router keeps its existing shape and placement paths.
Argmax and padded-decode changes preserve their output contracts; no
latency improvement is claimed for those paths without paired measurements.
