"""Multi-stream BF16 mHC post and reduction on gfx1250."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor


@cache
def build_post(mode: str, device: int, width: int, streams: int, wide: bool = False, profile: int = -1):
    """Specialize for the output layout and keep compiled handles device-local."""
    vector_rne = mode == "post" and streams == 4 and width == 5120 and not wide
    model_post = mode == "post" and streams == 4 and width == 5120 and profile >= 0
    model_weighted = mode == "weighted" and streams == 4 and width == 5120
    # Preserve the low-latency small-row path. Larger model reductions use
    # 128-bit data accesses and one wave per 256-column tile.
    wide_weighted = model_weighted and wide
    reduce_vector_width = 8 if wide_weighted else 2
    reduce_threads = 32 if wide_weighted else 128
    reduce_tile_width = 256
    vector_width = 16 if wide else 8
    tile_width = vector_width * 32

    @flyc.kernel
    def mhc_post_vector(
        output: fx.Tensor, hidden: fx.Tensor, residual: fx.Tensor,
        post: fx.Tensor, combination: fx.Tensor,
    ):
        row = fx.block_idx.x
        column = fx.block_idx.y * tile_width + fx.thread_idx.x * vector_width
        vector_type = T.vec(vector_width, T.bf16)
        post_values = []
        combination_values = []
        if const_expr(vector_rne):
            # Read the token's coefficients before the output stores.
            for dest in range_constexpr(streams):
                post_values.append(post[row, dest])
            for source in range_constexpr(streams):
                source_values = []
                for dest in range_constexpr(streams):
                    source_values.append(combination[row, source, dest])
                combination_values.append(source_values)
        value = fx.add_offset(fx.get_iter(hidden), row * width + column).load(vector_type)
        inputs = []
        for source in range_constexpr(streams):
            offset = (row * streams + source) * width + column
            vector = fx.add_offset(fx.get_iter(residual), offset).load(vector_type)
            inputs.append(vector.to(fx.Float32))
        for dest in range_constexpr(streams):
            if const_expr(vector_rne):
                first = inputs[0] * combination_values[0][dest]
                factor = fx.Vector.filled(vector_width, post_values[dest], fx.Float32)
            else:
                first = inputs[0] * combination[row, 0, dest]
                factor = fx.Vector.filled(vector_width, post[row, dest], fx.Float32)
            mixed = fx.fma(value.to(fx.Float32), factor, first)
            for source in range_constexpr(1, streams):
                if const_expr(vector_rne):
                    factor = fx.Vector.filled(vector_width, combination_values[source][dest], fx.Float32)
                else:
                    factor = fx.Vector.filled(vector_width, combination[row, source, dest], fx.Float32)
                mixed = fx.fma(inputs[source], factor, mixed)
            offset = (row * streams + dest) * width + column
            target = fx.add_offset(fx.get_iter(output), offset)
            if const_expr(wide):
                target.store(mixed.to(fx.BFloat16))
            elif const_expr(vector_rne):
                bits = mixed.bitcast(fx.Int32)
                even = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
                target.store(even.bitcast(fx.Float32).to(fx.BFloat16))
            else:
                rounded = []
                for item in range_constexpr(8):
                    bits = mixed[item].bitcast(fx.Int32)
                    even = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
                    rounded.append(even.bitcast(fx.Float32).to(fx.BFloat16))
                target.store(fx.Vector.from_elements(rounded, fx.BFloat16))

    @flyc.kernel
    def mhc_post_flydsl(
        output: fx.Tensor,
        hidden: fx.Tensor,
        residual: fx.Tensor,
        post: fx.Tensor,
        combination: fx.Tensor,
        pre: fx.Tensor,
    ):
        if const_expr(wide_weighted):
            row = fx.block_idx.x
            column = fx.block_idx.y * 256 + fx.thread_idx.x * 8
            vector_type = T.vec(8, T.bf16)
            value = fx.add_offset(fx.get_iter(hidden), row * width + column).load(vector_type).to(fx.Float32)
            inputs = []
            post_values = []
            combination_values = []
            for source in range_constexpr(streams):
                inputs.append(fx.add_offset(fx.get_iter(residual), (row * streams + source) * width + column).load(vector_type).to(fx.Float32))
                combination_values.append([combination[row, source, dest] for dest in range_constexpr(streams)])
                post_values.append(post[row, source])
            total = fx.Vector.filled(8, 0.0, fx.Float32)
            for dest in range_constexpr(streams):
                first = inputs[0] * combination_values[0][dest]
                factor = fx.Vector.filled(8, post_values[dest], fx.Float32)
                mixed = fx.fma(value, factor, first)
                for source in range_constexpr(1, streams):
                    factor = fx.Vector.filled(8, combination_values[source][dest], fx.Float32)
                    mixed = fx.fma(inputs[source], factor, mixed)
                # Native reduction consumes the BF16-rounded post before a
                # separate FP32 multiply/add. Do not fuse that final reduction.
                total = total + mixed.to(fx.BFloat16).to(fx.Float32) * pre[row, dest]
            fx.add_offset(fx.get_iter(output), row * width + column).store(total.to(fx.BFloat16))
        else:
            row = fx.block_idx.x
            column = fx.block_idx.y * 256 + fx.thread_idx.x
            value = hidden[row, column].to(fx.Float32)
            total = fx.Float32(0.0)
            for dest in range_constexpr(streams):
                first = residual[row, 0, column].to(fx.Float32)
                mixed = fx.fma(value, post[row, dest], first * combination[row, 0, dest])
                for source in range_constexpr(1, streams):
                    stream = residual[row, source, column].to(fx.Float32)
                    mixed = fx.fma(stream, combination[row, source, dest], mixed)
                bits = mixed.bitcast(fx.Int32)
                even = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
                rounded = even.bitcast(fx.Float32).to(fx.BFloat16)
                if const_expr(mode == "post"):
                    output[row, dest, column] = rounded
                elif const_expr(mode == "weighted"):
                    total = total + rounded.to(fx.Float32) * pre[row, dest]
                else:
                    total = total + rounded.to(fx.Float32)
            if const_expr(mode == "mean"):
                total = total * fx.Float32(1.0 / streams)
            if const_expr(mode != "post"):
                bits = total.bitcast(fx.Int32)
                even = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
                output[row, column] = even.bitcast(fx.Float32).to(fx.BFloat16)


    @flyc.kernel
    def mhc_post_model(
        output: fx.Tensor, hidden: fx.Tensor, residual: fx.Tensor,
        post: fx.Tensor, combination: fx.Tensor,
        vector_width: fx.Constexpr[int], block_columns: fx.Constexpr[int],
        chunks: fx.Constexpr[int], integer_rne: fx.Constexpr[bool],
    ):
        row = fx.block_idx.x
        base_column = fx.block_idx.y * block_columns * chunks + fx.thread_idx.x * vector_width
        vector_type = T.vec(vector_width, T.bf16)
        post_values = []
        combination_values = []
        for dest in range_constexpr(streams):
            post_values.append(post[row, dest])
        for source in range_constexpr(streams):
            source_values = []
            for dest in range_constexpr(streams):
                source_values.append(combination[row, source, dest])
            combination_values.append(source_values)
        # Unroll independent C tiles while reusing the token's coefficients.
        for chunk in range_constexpr(chunks):
            column = base_column + chunk * block_columns
            value = fx.add_offset(fx.get_iter(hidden), row * width + column).load(vector_type).to(fx.Float32)
            inputs = []
            for source in range_constexpr(streams):
                offset = (row * streams + source) * width + column
                inputs.append(fx.add_offset(fx.get_iter(residual), offset).load(vector_type).to(fx.Float32))
            for dest in range_constexpr(streams):
                # Match the existing FlyDSL/HIP post result before BF16 rounding.
                first = inputs[0] * combination_values[0][dest]
                factor = fx.Vector.filled(vector_width, post_values[dest], fx.Float32)
                mixed = fx.fma(value, factor, first)
                for source in range_constexpr(1, streams):
                    factor = fx.Vector.filled(vector_width, combination_values[source][dest], fx.Float32)
                    mixed = fx.fma(inputs[source], factor, mixed)
                target = fx.add_offset(fx.get_iter(output), (row * streams + dest) * width + column)
                if const_expr(integer_rne):
                    bits = mixed.bitcast(fx.Int32)
                    even = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
                    target.store(even.bitcast(fx.Float32).to(fx.BFloat16))
                else:
                    target.store(mixed.to(fx.BFloat16))


    @flyc.kernel
    def mhc_post_buffer(
        output: fx.Tensor, hidden: fx.Tensor, residual: fx.Tensor,
        post: fx.Tensor, combination: fx.Tensor,
        vector_width: fx.Constexpr[int], block_columns: fx.Constexpr[int],
        chunks: fx.Constexpr[int], integer_rne: fx.Constexpr[bool],
    ):
        row = fx.block_idx.x
        base_column = fx.block_idx.y * block_columns * chunks + fx.thread_idx.x * vector_width
        hidden_buffer = ptr_buf_tensor(hidden, fx.BFloat16, unit_elems=vector_width)
        residual_buffer = ptr_buf_tensor(residual, fx.BFloat16, unit_elems=vector_width)
        output_buffer = ptr_buf_tensor(output, fx.BFloat16, unit_elems=vector_width)
        post_values = []
        combination_values = []
        for dest in range_constexpr(streams):
            post_values.append(post[row, dest])
        for source in range_constexpr(streams):
            source_values = []
            for dest in range_constexpr(streams):
                source_values.append(combination[row, source, dest])
            combination_values.append(source_values)
        # CDNA5 ISA 4.1.1: TH=1 is NT for both loads and stores.
        # The captured buffer-prefill working set benefits from streaming.
        for chunk in range_constexpr(chunks):
            column = base_column + chunk * block_columns
            value = buf_copy_load(hidden_buffer, (row * width + column) // vector_width, fx.BFloat16, vector_width, cache_modifier=1).to(fx.Float32)
            inputs = []
            for source in range_constexpr(streams):
                offset = (row * streams + source) * width + column
                inputs.append(buf_copy_load(residual_buffer, offset // vector_width, fx.BFloat16, vector_width, cache_modifier=1).to(fx.Float32))
            for dest in range_constexpr(streams):
                # Match the existing FlyDSL/HIP post result before BF16 rounding.
                first = inputs[0] * combination_values[0][dest]
                factor = fx.Vector.filled(vector_width, post_values[dest], fx.Float32)
                mixed = fx.fma(value, factor, first)
                for source in range_constexpr(1, streams):
                    factor = fx.Vector.filled(vector_width, combination_values[source][dest], fx.Float32)
                    mixed = fx.fma(inputs[source], factor, mixed)
                target = ((row * streams + dest) * width + column) // vector_width
                if const_expr(integer_rne):
                    bits = mixed.bitcast(fx.Int32)
                    even = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
                    buf_copy_store(output_buffer, target, even.bitcast(fx.Float32).to(fx.BFloat16), fx.BFloat16, vector_width, cache_modifier=1)
                else:
                    buf_copy_store(output_buffer, target, mixed.to(fx.BFloat16), fx.BFloat16, vector_width, cache_modifier=1)


    @flyc.kernel
    def mhc_post_reduce_vector(
        output: fx.Tensor, hidden: fx.Tensor, residual: fx.Tensor,
        post: fx.Tensor, combination: fx.Tensor, pre: fx.Tensor,
    ):
        row = fx.block_idx.x
        column = fx.block_idx.y * reduce_tile_width + fx.thread_idx.x * reduce_vector_width
        post_values = []
        pre_values = []
        combination_values = []
        for dest in range_constexpr(streams):
            post_values.append(post[row, dest])
            pre_values.append(pre[row, dest])
        for source in range_constexpr(streams):
            source_values = []
            for dest in range_constexpr(streams):
                source_values.append(combination[row, source, dest])
            combination_values.append(source_values)
        vector_type = T.vec(reduce_vector_width, T.bf16)
        value = fx.add_offset(fx.get_iter(hidden), row * width + column).load(vector_type).to(fx.Float32)
        inputs = []
        for source in range_constexpr(streams):
            offset = (row * streams + source) * width + column
            inputs.append(fx.add_offset(fx.get_iter(residual), offset).load(vector_type).to(fx.Float32))
        total = fx.Vector.filled(reduce_vector_width, 0.0, fx.Float32)
        for dest in range_constexpr(streams):
            first = inputs[0] * combination_values[0][dest]
            factor = fx.Vector.filled(reduce_vector_width, post_values[dest], fx.Float32)
            mixed = fx.fma(value, factor, first)
            for source in range_constexpr(1, streams):
                factor = fx.Vector.filled(reduce_vector_width, combination_values[source][dest], fx.Float32)
                mixed = fx.fma(inputs[source], factor, mixed)
            if const_expr(wide_weighted):
                rounded = mixed.to(fx.BFloat16).to(fx.Float32)
            else:
                bits = mixed.bitcast(fx.Int32)
                even = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
                rounded = even.bitcast(fx.Float32).to(fx.BFloat16).to(fx.Float32)
            # Preserve BF16 post rounding, then separate FP32 multiply and add.
            total = total + rounded * pre_values[dest]
        target = fx.add_offset(fx.get_iter(output), row * width + column)
        if const_expr(wide_weighted):
            target.store(total.to(fx.BFloat16))
        else:
            bits = total.bitcast(fx.Int32)
            even = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
            target.store(even.bitcast(fx.Float32).to(fx.BFloat16))


    @flyc.jit
    def launch(
        output: fx.Tensor,
        hidden: fx.Tensor,
        residual: fx.Tensor,
        post: fx.Tensor,
        combination: fx.Tensor,
        pre: fx.Tensor,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        if const_expr(model_post):
            if const_expr(profile == 0):
                # Enough independent C tiles for decode and launch-bound small prefills.
                mhc_post_model(output, hidden, residual, post, combination, 2, 256, 1, True).launch(
                    grid=(rows, 20, 1), block=(128, 1, 1), stream=stream)
            elif const_expr(profile == 1):
                mhc_post_model(output, hidden, residual, post, combination, 8, 1024, 1, False).launch(
                    grid=(rows, 5, 1), block=(128, 1, 1), stream=stream)
            elif const_expr(profile == 2):
                mhc_post_model(output, hidden, residual, post, combination, 8, 1024, 5, False).launch(
                    grid=(rows, 1, 1), block=(128, 1, 1), stream=stream)
            elif const_expr(profile == 3):
                mhc_post_buffer(output, hidden, residual, post, combination, 8, 1024, 1, False).launch(
                    grid=(rows, 5, 1), block=(128, 1, 1), stream=stream)
            elif const_expr(profile == 4):
                mhc_post_model(output, hidden, residual, post, combination, 8, 512, 1, False).launch(
                    grid=(rows, 10, 1), block=(64, 1, 1), stream=stream)
            elif const_expr(profile == 5):
                # Reuse coefficients across the full row on captured large prefills.
                mhc_post_model(output, hidden, residual, post, combination, 8, 1024, 5, True).launch(
                    grid=(rows, 1, 1), block=(128, 1, 1), stream=stream)
            else:
                mhc_post_vector(output, hidden, residual, post, combination).launch(
                    grid=(rows, width // tile_width, 1), block=(32, 1, 1), stream=stream)
        elif const_expr(model_weighted):
            if rows <= 128:
                mhc_post_reduce_vector(output, hidden, residual, post, combination, pre).launch(
                    grid=(rows, width // reduce_tile_width, 1), block=(reduce_threads, 1, 1), stream=stream)
            else:
                mhc_post_flydsl(output, hidden, residual, post, combination, pre).launch(
                    grid=(rows, width // 256, 1), block=(32 if wide_weighted else 256, 1, 1), stream=stream)
        else:
            if const_expr(mode == "post"):
                mhc_post_vector(output, hidden, residual, post, combination).launch(
                    grid=(rows, width // tile_width, 1), block=(32, 1, 1), stream=stream
                )
            else:
                mhc_post_flydsl(output, hidden, residual, post, combination, pre).launch(
                    grid=(rows, width // 256, 1), block=(256, 1, 1), stream=stream
                )

    return launch
