"""Wave32 FP32 sparse-MLA reductions for gfx1250 BF16 H64/D512.

For S4/S8, one allocation stores all NHSD512 numerators followed by NHSD2
peak/total pairs. Attention writers populate this layout directly. S16/S32
retain NHSD516. Model callers bound N to 128; all element and byte products
then fit signed i32. Unsupported layouts use the existing sparse merge.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.typing import T
from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_atom


def _wide_buffer(tensor, vector):
    checked = fx.rocdl.make_buffer_tensor(tensor, max_size=False)
    # Keep the descriptor's actual tensor bound while viewing an arbitrary
    # element offset as one vector-wide slice. No global 64-bit per-lane address.
    return fx.Tensor(fx.make_view(fx.get_iter(checked),
        fx.make_layout((0x1FFFFFF, vector), (1, 1))))


def _load(buffer, offset, vector):
    fragment = fx.make_rmem_tensor(vector, fx.Float32)
    fx.copy(buf_copy_atom(vector * 4, fx.Float32), fx.slice(buffer, (offset, None)), fragment)
    return fx.Vector(fragment.load())


@cache
def build_parallel(width, heads, splits, threads, groups, chains):
    assert width == 512 and heads % groups == 0 and 1 < splits <= 128
    per_head = threads // groups
    vector = width // per_head
    assert vector in (2, 4, 8, 16) and per_head % 32 == 0
    stride = width + 4

    @flyc.kernel(known_block_size=(threads, 1, 1))
    def sparse_mla_merge_parallel(partials: fx.Tensor, output: fx.Tensor):
        stats_buffer = _wide_buffer(partials, 2)
        values_buffer = _wide_buffer(partials, vector)
        output_buffer = _wide_buffer(output, vector)
        token = fx.block_idx.x
        thread = fx.thread_idx.x
        lane = thread % 32
        head = fx.block_idx.y * groups + thread // per_head
        column = (thread % per_head) * vector
        if fx.const_expr(splits <= 32):
            safe_split = (lane < splits).select(lane, fx.Int32(0))
            part_base = (token * heads + head) * splits * stride
            pair = _load(stats_buffer, part_base + safe_split * stride + width, 2)
            local_peak = (lane < splits).select(pair[0], fx.Float32(float("-inf")))
            local_total = (lane < splits).select(pair[1], fx.Float32(0.0))
            maximum = local_peak
            for offset in (16, 8, 4, 2, 1):
                maximum = fx.maxnumf(maximum, maximum.shuffle_xor(offset, 32))
            exponent = (local_peak - maximum) * fx.Float32(1.4426950408889634)
            weight = fx.Float32(fx.rocdl.exp2(T.f32, exponent.ir_value()))
            weight = (lane < splits).select(weight, fx.Float32(0.0))
            denominator = weight * local_total
            for offset in (16, 8, 4, 2, 1):
                denominator = denominator + denominator.shuffle_xor(offset, 32)
            inverse = fx.Float32(fx.rocdl.rcp(T.f32, denominator.ir_value()))
            weight = weight * inverse
        else:
            part_base = (token * heads + head) * splits * stride
            local_peaks = []
            local_totals = []
            for group in fx.range_constexpr((splits + 31) // 32):
                split = lane + group * 32
                safe_split = (split < splits).select(split, fx.Int32(0))
                pair = _load(stats_buffer, part_base + safe_split * stride + width, 2)
                local_peaks.append((split < splits).select(pair[0], fx.Float32(float("-inf"))))
                local_totals.append((split < splits).select(pair[1], fx.Float32(0.0)))
            maximum = _tree(local_peaks, maximum=True)
            for offset in (16, 8, 4, 2, 1):
                maximum = fx.maxnumf(maximum, maximum.shuffle_xor(offset, 32))
            weights = []
            denominators = []
            for group in fx.range_constexpr((splits + 31) // 32):
                exponent = (local_peaks[group] - maximum) * fx.Float32(1.4426950408889634)
                weight = fx.Float32(fx.rocdl.exp2(T.f32, exponent.ir_value()))
                weight = (lane + group * 32 < splits).select(weight, fx.Float32(0.0))
                weights.append(weight)
                denominators.append(weight * local_totals[group])
            denominator = _tree(denominators)
            for offset in (16, 8, 4, 2, 1):
                denominator = denominator + denominator.shuffle_xor(offset, 32)
            inverse = fx.Float32(fx.rocdl.rcp(T.f32, denominator.ir_value()))
            weights = [weight * inverse for weight in weights]
        values = [fx.Vector.filled(vector, 0.0, fx.Float32) for item in fx.range_constexpr(chains)]
        for split in fx.range_constexpr(splits):
            if fx.const_expr(splits <= 32):
                factor = fx.Float32(fx.gpu.shuffle_idx(weight, split, 32))
            else:
                factor = fx.Float32(fx.gpu.shuffle_idx(weights[split // 32], split % 32, 32))
            part = _load(values_buffer, part_base + split * stride + column, vector)
            values[split % chains] = fx.fma(part, fx.Vector.filled(vector, factor, fx.Float32), values[split % chains])
        value = _tree(values).to(fx.BFloat16)
        fragment = fx.make_rmem_tensor(vector, fx.BFloat16)
        fragment.store(value)
        target = (token * heads + head) * width + column
        fx.copy(buf_copy_atom(vector * 2, fx.BFloat16), fragment, fx.slice(output_buffer, (target, None)))

    @flyc.jit
    def launch(partials: fx.Tensor, output: fx.Tensor, tokens: fx.Int32, stream: fx.Stream):
        sparse_mla_merge_parallel(partials, output).launch(
            grid=(tokens, heads // groups, 1), block=(threads, 1, 1), stream=stream)

    return launch


def _tree(values, maximum=False):
    while len(values) > 1:
        pairs = len(values) // 2
        updated = [fx.maxnumf(values[2 * i], values[2 * i + 1]) if maximum
                   else values[2 * i] + values[2 * i + 1] for i in range(pairs)]
        if len(values) % 2:
            updated.append(values[-1])
        values = updated
    return values[0]




@cache
def build_aligned(width, heads, splits, groups=None, per_head=128):
    if groups is None:
        groups = 2 if splits == 4 else 1
    assert groups in (1, 2)
    assert width == 512 and heads % groups == 0 and splits in (4, 8)
    threads = per_head * groups
    vector = width // per_head
    copies = width // (per_head * vector)
    assert copies in (1, 2)
    small = (build_aligned(width, heads, splits, groups, per_head=256)
             if splits == 8 and groups == 2 and per_head == 128 else None)

    @flyc.kernel(known_block_size=(threads, 1, 1))
    def sparse_mla_merge_interleaved(partials: fx.Tensor, output: fx.Tensor, tokens: fx.Int32):
        token = fx.block_idx.x
        thread = fx.thread_idx.x
        lane = thread % 32
        head = fx.block_idx.y * groups + thread // per_head
        local = thread % per_head
        record = token * heads + head
        payload_base = record * splits * width
        stats_base = tokens * heads * splits * width + record * splits * 2
        values_buffer = _wide_buffer(partials, vector)
        output_buffer = _wide_buffer(output, vector)
        # SMEM loads return i32 words. Preserve the exact FP32 bit pattern.
        checked = fx.rocdl.make_buffer_tensor(partials, max_size=False)
        peaks = []
        totals = []
        for pair in fx.range_constexpr(splits // 2):
            address = fx.Int32(fx.rocdl.readfirstlane(T.i32, (stats_base + pair * 4).ir_value()))
            packed = fx.rocdl.s_buffer_load(fx.get_iter(checked), address, count=4).bitcast(fx.Float32)
            peaks.extend([packed[0], packed[2]])
            totals.extend([packed[1], packed[3]])
        maximum = _tree(peaks, maximum=True)
        # Native exp2/rcp omit fx.exp2 range-repair and full division sequences;
        # the independent reference and graph replay checks cover this domain.
        weights = [fx.Float32(fx.rocdl.exp2(T.f32,
                   ((peak - maximum) * 1.4426950408889634).ir_value()))
                   for peak in peaks]
        denominator = _tree([weights[split] * totals[split]
                             for split in fx.range_constexpr(splits)])
        inverse = fx.Float32(fx.rocdl.rcp(T.f32, denominator.ir_value()))
        factors = [weight * inverse for weight in weights]
        for copy in fx.range_constexpr(copies):
            column = local * vector + copy * per_head * vector
            parts = [_load(values_buffer, payload_base + split * width + column, vector)
                     for split in fx.range_constexpr(splits)]
            values = [fx.fma(parts[2 * i + 1], fx.Vector.filled(vector, factors[2 * i + 1], fx.Float32),
                             parts[2 * i] * factors[2 * i]) for i in fx.range_constexpr(splits // 2)]
            value = _tree(values).to(fx.BFloat16)
            fragment = fx.make_rmem_tensor(vector, fx.BFloat16)
            fragment.store(value)
            target = record * width + column
            fx.copy(buf_copy_atom(vector * 2, fx.BFloat16), fragment,
                    fx.slice(output_buffer, (target, None)))

    @flyc.jit
    def launch(partials: fx.Tensor, output: fx.Tensor, tokens: fx.Int32, stream: fx.Stream):
        if fx.const_expr(small is not None):
            # The real N8/S8/G2 graph uses two FP32 values per lane.
            # Larger calls keep their existing reduction geometry.
            if tokens == 8:
                small(partials, output, tokens, stream)
            else:
                sparse_mla_merge_interleaved(partials, output, tokens).launch(
                    grid=(tokens, heads // groups, 1), block=(threads, 1, 1), stream=stream)
        else:
            sparse_mla_merge_interleaved(partials, output, tokens).launch(
                grid=(tokens, heads // groups, 1), block=(threads, 1, 1), stream=stream)

    return launch



@cache
def build_sparse_mla_merge(width, heads, splits):
    assert width == 512 and heads == 64 and splits in (4, 8, 16, 32)
    if splits >= 16:
        default = build_parallel(width, heads, splits, 256, 1, 2)
        if splits != 16:
            return default
        small = build_parallel(width, heads, splits, 256, 1, 8)

        @flyc.jit
        def launch(partials: fx.Tensor, output: fx.Tensor, tokens: fx.Int32, stream: fx.Stream):
            if tokens == 8:
                small(partials, output, tokens, stream)
            else:
                default(partials, output, tokens, stream)

        return launch
    default = build_aligned(width, heads, splits)
    if splits != 8:
        return default
    # N16/S8 benefits from two values per lane and one head per workgroup.
    # Larger token counts retain their existing merge geometry.
    small = build_aligned(width, heads, splits, groups=1, per_head=256)

    @flyc.jit
    def launch(partials: fx.Tensor, output: fx.Tensor, tokens: fx.Int32, stream: fx.Stream):
        if tokens == 16:
            small(partials, output, tokens, stream)
        else:
            default(partials, output, tokens, stream)

    return launch
