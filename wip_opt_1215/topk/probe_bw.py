"""Microbenchmark pure HBM streaming BW on MI455X: buffer_load_b128 vs TDM ring + cache hints."""
import re
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _stream_b128(ptr, out_ptr, stride0, L, VPT: gl.constexpr, CACHE: gl.constexpr, num_warps: gl.constexpr):
    W: gl.constexpr = num_warps
    ROWS: gl.constexpr = 32 * W
    CH: gl.constexpr = ROWS * VPT
    row = gl.program_id(0)
    rptr = ptr + row.to(gl.int64) * gl.multiple_of(stride0, 4)
    X2: gl.constexpr = gl.BlockedLayout([VPT // 4, 4], [32, 1], [W, 1], [1, 0])
    LX: gl.constexpr = gl.BlockedLayout([1, VPT], [32, 1], [W, 1], [1, 0])
    gv = gl.arange(0, CH // 4, layout=gl.SliceLayout(1, X2)) * 4
    vo = gv[:, None] + gl.arange(0, 4, layout=gl.SliceLayout(0, X2))[None, :]
    acc = gl.zeros([ROWS, VPT], gl.float32, LX)
    for c0 in range(0, L, CH):
        c0a = gl.multiple_of(c0, 4)
        if CACHE == "":
            x2 = gl.amd.gfx1250.buffer_load(rptr, c0a + vo, mask=(c0a + gv < L)[:, None], other=0.0)
        else:
            x2 = gl.amd.gfx1250.buffer_load(rptr, c0a + vo, mask=(c0a + gv < L)[:, None], other=0.0, cache=CACHE)
        acc += gl.convert_layout(gl.reshape(x2, [ROWS, VPT]), LX, assert_trivial=True)
    gl.store(out_ptr + row, gl.sum(acc))


@gluon.jit
def _stream_b128_coal(ptr, out_ptr, stride0, L, VPT: gl.constexpr, num_warps: gl.constexpr):
    """Coalesced across lanes: lane l loads [l*4..l*4+3], then [ROWS*4 + l*4..+3], ..."""
    W: gl.constexpr = num_warps
    ROWS: gl.constexpr = 32 * W
    CH: gl.constexpr = ROWS * VPT
    NG: gl.constexpr = VPT // 4
    row = gl.program_id(0)
    rptr = ptr + row.to(gl.int64) * gl.multiple_of(stride0, 4)
    # 2D layout [NG * ROWS, 4] where threads are along dim 0 with order [1, 0]:
    # thread t owns rows t, t+ROWS, t+2*ROWS... -> 100% coalesced across all 32 lanes!
    X2: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [W, 1], [1, 0])
    LX: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [W, 1], [1, 0])
    gv = gl.arange(0, ROWS, layout=gl.SliceLayout(1, X2)) * 4
    vo = gv[:, None] + gl.arange(0, 4, layout=gl.SliceLayout(0, X2))[None, :]
    acc = gl.zeros([ROWS, 4], gl.float32, LX)
    for c0 in range(0, L, CH):
        c0a = gl.multiple_of(c0, 4)
        for g in gl.static_range(NG):
            off = gl.multiple_of(c0a + g * ROWS * 4, 4)
            x2 = gl.amd.gfx1250.buffer_load(rptr, off + vo, mask=(off + gv < L)[:, None], other=0.0)
            acc += x2
    gl.store(out_ptr + row, gl.sum(acc))


if __name__ == "__main__":
    dev = "cuda"
    flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
    x = torch.randn((6892, 93504), device=dev)[:, :93500]
    o = torch.empty(6892, device=dev)

    c1 = _stream_b128[(6892,)](x, o, x.stride(0), 93500, VPT=8, CACHE="", num_warps=8)
    c2 = _stream_b128_coal[(6892,)](x, o, x.stride(0), 93500, VPT=8, num_warps=8)
    torch.cuda.synchronize()
    for nm, c in [("blocked", c1), ("coalesced", c2)]:
        asm = c.asm["amdgcn"]
        print(f"ISA {nm:10s}: b128={len(re.findall(r'buffer_load_b128', asm))} b32={len(re.findall(r'buffer_load_b32', asm))}")

    for nm, fn_gen in [
        ("blocked_vpt8_w8_wpe8", lambda: _stream_b128[(6892,)](x, o, x.stride(0), 93500, VPT=8, CACHE="", num_warps=8, waves_per_eu=8)),
        ("coal_vpt8_w8_wpe8", lambda: _stream_b128_coal[(6892,)](x, o, x.stride(0), 93500, VPT=8, num_warps=8, waves_per_eu=8)),
        ("coal_vpt16_w8_wpe8", lambda: _stream_b128_coal[(6892,)](x, o, x.stride(0), 93500, VPT=16, num_warps=8, waves_per_eu=8)),
        ("coal_vpt8_w4_wpe8", lambda: _stream_b128_coal[(6892,)](x, o, x.stride(0), 93500, VPT=8, num_warps=4, waves_per_eu=8)),
        ("coal_vpt16_w4_wpe8", lambda: _stream_b128_coal[(6892,)](x, o, x.stride(0), 93500, VPT=16, num_warps=4, waves_per_eu=8)),
        ("coal_vpt8_w8_wpe4", lambda: _stream_b128_coal[(6892,)](x, o, x.stride(0), 93500, VPT=8, num_warps=8, waves_per_eu=4)),
        ("coal_vpt16_w8_wpe4", lambda: _stream_b128_coal[(6892,)](x, o, x.stride(0), 93500, VPT=16, num_warps=8, waves_per_eu=4)),
    ]:
        for _ in range(3): fn_gen()
        torch.cuda.synchronize()
        ts = []
        for _ in range(8):
            flush.fill_(1)
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record(); fn_gen(); e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1e3)
        ts.sort()
        bw = 6892 * 93500 * 4 / (ts[4] * 1e-6) / 1e12
        print(f"  {nm:22s}: med={ts[4]:6.1f} us  BW={bw:5.2f} TB/s ({100*bw/17:4.1f}% of 17TB/s)", flush=True)
