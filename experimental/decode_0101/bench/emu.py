"""Small gfx1250 emulator for the latent up kernels: one workgroup at a time, from the final machine code (isa/*.s). CPU only.

What it proves: the order of the sums, rounding, addresses of every load and store, LDS and register hazards against the waits
and barriers in the code. WMMA = C + 32 exact products with one rounding, a fixed function: equal bits mean equal operand order.
What it can not prove: the real rounding inside WMMA (same instruction in all arms), the multicast hardware, and time.
Any instruction that is not in the table stops the run.
"""
import re, json, struct, functools, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
U32, U64, I32, F32 = np.uint32, np.uint64, np.int32, np.float32
M32, M64 = 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF
LANE = np.arange(32)
ROW, HALF = LANE & 15, LANE >> 4
def s32(x): return (x & M32) - ((x & 0x80000000) << 1)
def s64(x): return (x & M64) - ((x & (1 << 63)) << 1)
def f2i(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def i2f(x): return struct.unpack("<f", struct.pack("<I", x & M32))[0]
class Fault(Exception): pass
# k index of (register, half word, lane) of an operand, and the column of (register, lane) of the result
R = np.arange(8)
KIDX = ((HALF[None, None] * 16 + (R // 4 * 32 + R % 4 * 4)[:, None, None] + np.arange(2)[None, :, None] * 2) // 2)
CIDX = HALF[None] * 8 + R[:, None]
def bf(op):
    """16 x 32 floats from 8 registers."""
    h = np.stack([op << 16, op & 0xFFFF0000], 1).astype(U32)
    m = np.empty((16, 32), U32); m[np.broadcast_to(ROW, (8, 2, 32)), KIDX] = h
    return m.view(F32).astype(np.float64)
def wmma(a, b, c):
    x = bf(b) @ bf(a).T  # lanes of the result go with src1, registers with src0
    m = np.zeros((16, 16), F32)
    if c is not None: m[np.broadcast_to(ROW, (8, 32)), CIDX] = c.view(F32)
    return (m + x).astype(F32)[np.broadcast_to(ROW, (8, 32)), CIDX].view(U32)
def tobf(x):
    """FP32 to BF16, nearest, ties to even."""
    x = x.astype(U64); return (((x + 0x7FFF + ((x >> 16) & 1).astype(U64)) >> np.uint64(16)) & np.uint64(0xFFFF)).astype(U32)
class Mem:
    def __init__(self): self.buf = []
    def add(self, base, arr, name): self.buf.append((base, arr, name))
    def find(self, a, n):
        for base, arr, name in self.buf:
            if base <= a and a + n <= base + arr.size: return arr, a - base
        raise Fault(f"address {a:#x}+{n} outside all buffers")
def parse(path):
    """[(pc, op, operands, extra)] and pc -> index."""
    out = []
    for l in Path(path).read_text().splitlines():
        m = re.match(r"^\t([a-z]\w*)\s*(.*?)\s*//\s*([0-9A-F]{12}):((?: [0-9A-F]{8})+)", l)
        if not m or m[1] in ("s_code_end",): continue
        pc = int(m[3], 16); n = len(m[4].split()); txt = m[2]
        out.append((pc, n * 4, m[1], txt))
    return out, {p[0]: i for i, p in enumerate(out)}
def split(txt):
    """operands and the trailing modifiers."""
    txt = re.sub(r"v\d+ /\*(v\d+)\*/", r"\1", txt); txt = re.sub(r"v\[[\d:]+\] /\*(v\[[\d:]+\])\*/", r"\1", txt)
    if "/*" in txt: raise Fault("comment left in " + txt)
    parts, mods = [], []
    for p in re.split(r",\s*(?![^\[]*\])", txt):
        t = p.split(); 
        if not t: continue
        parts.append(t[0]); mods += t[1:]
    return parts, mods
class Group:
    """One workgroup: LDS, waves and the hazard books."""
    def __init__(self, code, index, mem, waves, lds, sgprs, wg, cs, pcs):
        self.code, self.index, self.mem, self.nw, self.size = code, index, mem, waves, lds
        self.lds = np.zeros(lds // 4, U32); g = lds // 16 + 1
        self.wby = np.full(g, -1, np.int16); self.wsig = np.zeros(g, np.int32)          # last writer and its signal count
        self.rsig = np.full((waves, g), -1, np.int32)                                   # last read of each wave, signal count at completion
        self.fly = np.zeros(g, np.int16); self.rfly = np.zeros((waves, g), np.int16)    # loads in flight to, and reads in flight from, a granule
        self.wave = [Wave(self, i, sgprs, wg, cs, pcs) for i in range(waves)]
        self.tdm, self.dropped = [], 0
    def run(self):
        live = list(self.wave)
        while live:
            n = 0
            for w in list(live):
                n += w.go()
                if w.done: live.remove(w)
            if not n: raise Fault("deadlock")
        for w in self.wave:
            if w.sig != self.wave[0].sig: raise Fault("barrier counts differ")
class Wave:
    def __init__(self, g, i, sgprs, wg, cs, pcs):
        self.g, self.i, self.v = g, i, np.full((1024, 32), 0xDEADBEEF, U32)
        self.s = [0xBAD0BAD0] * 128; self.s[:len(sgprs)] = sgprs
        self.t = [0xBAD0BAD0] * 16; self.t[9] = wg // cs; self.t[6] = (wg % cs) | 0xABC0000 | (cs - 1) << 12; self.t[8] = i << 25
        self.v[0] = LANE + 32 * i; self.vcc = self.scc = 0; self.ex = M32; self.pc = 0; self.done = False; self.sig = self.acq = 0
        self.ds, self.ld, self.td = [], [], []; self.busy = np.zeros(1024, bool); self.pcs = pcs
    # operands
    def rs(self, o, n=1):
        m = self.parse(o, n)
        k, a = m
        if k == "s": x = 0; 
        if k == "s":
            for j in range(n): x |= self.s[a + j] << (32 * j)
            return x
        if k == "t": return self.t[a]
        if k == "i": return a & (M64 if n == 2 else M32)
        if k == "f": return f2i(a)
        if k == "vcc": return self.vcc
        if k == "ex": return self.ex
        if k == "scc": return self.scc
        raise Fault(f"scalar operand {o}")
    @staticmethod
    @functools.lru_cache(None)
    def parse(o, n):
        m = re.fullmatch(r"([sv])(\d+)", o)
        if m: return m[1], int(m[2])
        m = re.fullmatch(r"([sv])\[(\d+):(\d+)\]", o)
        if m: return m[1], int(m[2])
        m = re.fullmatch(r"ttmp(\d+)", o)
        if m: return "t", int(m[1])
        if o in ("vcc_lo", "vcc"): return "vcc", 0
        if o in ("exec_lo",): return "ex", 0
        if o in ("null", "off"): return "null", 0
        if re.fullmatch(r"-?(0x[0-9a-f]+|\d+)", o): return "i", int(o, 0)
        if re.fullmatch(r"-?\d+\.\d+", o): return "f", float(o)
        raise Fault(f"operand {o}")
    def ws(self, o, x, n=1):
        k, a = self.parse(o, n)
        if k == "s":
            for j in range(n): self.s[a + j] = (x >> (32 * j)) & M32
        elif k == "vcc": self.vcc = x & M32
        elif k == "ex": self.ex = x & M32
        elif k != "null": raise Fault(f"scalar result {o}")
    def rv(self, o):
        k, a = self.parse(o, 1)
        if k == "v":
            if self.busy[a]: raise Fault(f"read of v{a} before its load was waited for")
            return self.v[a]
        return np.full(32, self.rs(o), U32)
    def vr(self, o, n):
        k, a = self.parse(o, n)
        if k != "v": raise Fault(o)
        return a
    def wv(self, o, x):
        a = self.vr(o, 1)
        if self.busy[a]: raise Fault(f"write of v{a} with a load in flight")
        x = np.broadcast_to(x, 32).astype(U32)
        self.v[a] = x if self.ex == M32 else np.where(self.mask(), x, self.v[a])
    def mask(self): return ((self.ex >> LANE) & 1).astype(bool)
    def bits(self, o): return ((self.rs(o) >> LANE) & 1).astype(bool)
    def regs(self, a, n):
        if self.busy[a:a + n].any(): raise Fault(f"v[{a}:{a + n - 1}] used before its load was waited for")
        return self.v[a:a + n]
    # waits
    def drain(self, n):
        while len(self.ds) > n:
            kind, a, k, gran = self.ds.pop(0)
            if kind == "r":
                self.busy[a:a + k] = False; np.subtract.at(self.g.rfly[self.i], gran, 1); self.g.rsig[self.i][gran] = self.sig
            else: self.g.fly[gran] -= 1; self.g.wsig[gran] = self.sig
    def drain_ld(self, n):
        while len(self.ld) > n: a, k = self.ld.pop(0); self.busy[a:a + k] = False
    def drain_td(self, n):
        while len(self.td) > n:
            lo, hi, data = self.td.pop(0); g = self.g
            g.lds[lo // 4:hi // 4] = data; r = slice(lo // 16, (hi + 15) // 16); g.fly[r] -= 1; g.wby[r] = self.i; g.wsig[r] = self.sig
    def own(self, r, what, read):
        """A new use of LDS granules r: everything of other waves there must be finished and published by a barrier that we passed."""
        g = self.g
        if g.fly[r].any(): raise Fault(f"{what}: LDS load or store in flight at {np.flatnonzero(g.fly)[:3] * 16}")
        w, s = g.wby[r], g.wsig[r]
        if ((w >= 0) & (w != self.i) & (s >= self.acq)).any(): raise Fault(f"{what}: data of another wave without a barrier")
        if not read:
            if g.rfly[:, r].any(): raise Fault(f"{what}: a read of these bytes is still in flight")
            o = [j for j in range(g.nw) if j != self.i]
            if (g.rsig[o][:, r] >= self.acq).any(): raise Fault(f"{what}: another wave read this without a barrier since")
    def tensor(self, a, d):
        A = [self.s[a + j] for j in range(4)]; D = [self.s[d + j] for j in range(8)]
        if not A[0] & 1: raise Fault("tensor load with pred 0")
        if A[3] >> 30 != 2: raise Fault("descriptor type")
        addr = A[2] | (A[3] & 0x1FFFFFF) << 32; lds = A[1]; ds = 1 << (D[0] >> 16 & 3); mask = D[0] & 0xFFFF
        if D[0] >> 18 & 3: raise Fault("atomic barrier or iterate")
        t0 = D[1] >> 16 | (D[2] & 0xFFFF) << 16; t1 = D[2] >> 16 | (D[3] & 0xFFFF) << 16; c0 = D[3] >> 16; c1 = D[4] & 0xFFFF
        if D[4] >> 16: raise Fault("third tile dimension")
        stride = D[5] | (D[6] & 0xFFFF) << 32; nc, nr = min(c0, t0), min(c1, t1)
        tile = np.zeros((c1, c0 * ds), np.uint8)
        for r in range(nr):
            arr, o = self.g.mem.find(addr + r * stride * ds, nc * ds) if nc else (None, 0)
            if nc: tile[r, :nc * ds] = arr[o:o + nc * ds]
        flat = tile.reshape(-1)
        if D[0] >> 20 & 1:
            iv, am = 4 << ((D[0] >> 22 & 7) + 1), ((D[0] >> 25 & 127) + 1) * 4
            f = flat.reshape(-1, iv); out = np.zeros((f.shape[0], iv + am), np.uint8); out[:, :iv] = f; flat = out.reshape(-1)[:len(flat) + am * (f.shape[0] - 1)]
        if lds % 4 or len(flat) % 4 or lds + len(flat) > self.g.size: raise Fault(f"tensor load outside LDS: {lds}+{len(flat)} of {self.g.size}")
        lo, hi = lds, lds + len(flat); r = slice(lo // 16, (hi + 15) // 16)
        self.own(r, "tensor load", False); self.g.fly[r] += 1
        self.td.append((lo, hi, np.ascontiguousarray(flat).view(U32).copy())); self.g.tdm.append((mask, lds, addr, tuple(D), self.i))
        if len(self.td) > 11: raise Fault("more than 11 tensor loads open")
    def go(self):
        """Run to the next barrier that is not complete. Returns the number of instructions."""
        n = 0; code = self.g.code
        while True:
            pc, size, op, txt = code[self.pc]
            if op == "s_barrier_wait":
                k = self.rs(txt) & 0xFFFF
                if k == 0xFFFF:
                    if min(w.sig for w in self.g.wave) <= self.acq: return n
                    self.acq += 1
                elif k != 0xFFFD: raise Fault("barrier " + txt)
                self.pc += 1; n += 1; continue
            self.pc += 1; n += 1
            if op == "s_endpgm":
                if self.ds or self.td: raise Fault("end with LDS or tensor work in flight")
                self.done = True; return n
            try: 
                if " :: " in txt:
                    a, b = txt.split(" :: "); bop, b = b.split(None, 1); w = []
                    keep = self.wv; self.wv = lambda o, x: w.append((o, np.array(np.broadcast_to(x, 32))))
                    self.step(op.replace("v_dual_", "v_"), a, size, pc); self.step(bop.replace("v_dual_", "v_"), b, size, pc); self.wv = keep
                    for o, x in w: self.wv(o, x)
                else: self.step(op, txt, size, pc)
            except Fault as e: raise Fault(f"wave {self.i} pc {pc:#x} {op} {txt}: {e}") from None
    def step(self, op, txt, size, pc):
        fn = OPS.get(re.sub(r"_e(32|64)$", "", op))
        if fn is None: raise Fault("unknown instruction")
        o, mods = args(txt); fn(self, o, mods, pc + size)
@functools.lru_cache(None)
def args(txt): return split(txt)
OPS = {}
def op(*names):
    def d(f):
        for n in names: OPS[n] = f
        return f
    return d
@op("v_nop", "s_wait_xcnt", "s_wait_kmcnt", "s_clause", "s_sendmsg", "s_delay_alu", "global_prefetch_b8", "s_prefetch_inst", "s_set_vgpr_msb")
def _(w, o, m, n): pass
@op("s_setreg_imm32_b32")
def _(w, o, m, n):
    if "WAVE_MODE, 25, 1" not in " ".join(o) and "WAVE_MODE" not in str(o): raise Fault("mode change")
    w.g.mode = o
@op("s_barrier_signal")
def _(w, o, m, n):
    if o[0] == "-1": w.sig += 1
    elif o[0] != "-3": raise Fault("barrier")
@op("s_wait_dscnt")
def _(w, o, m, n): w.drain(int(o[0], 0))
@op("s_wait_loadcnt")
def _(w, o, m, n): w.drain_ld(int(o[0], 0))
@op("s_wait_loadcnt_dscnt")
def _(w, o, m, n):
    k = int(o[0], 0); w.drain(k & 63); w.drain_ld(k >> 8)
@op("s_wait_tensorcnt")
def _(w, o, m, n): w.drain_td(int(o[0], 0))
@op("tensor_load_to_lds")
def _(w, o, m, n): w.tensor(w.parse(o[0], 4)[1], w.parse(o[1], 8)[1])
@op("s_load_b64", "s_load_b128")
def _(w, o, m, n):
    k, a = w.parse(o[0], 4); cnt = int(re.search(r":(\d+)", o[0])[1]) - a + 1
    arr, off = w.g.mem.find(w.rs(o[1], 2) + int(o[2], 0), cnt * 4)
    for j, x in enumerate(arr[off:off + cnt * 4].view(U32)): w.s[a + j] = int(x)
# scalar ALU
def sop(name, f, n=1, src=None, scc=None):
    src = src or n
    @op(name)
    def _(w, o, m, _n):
        r = f(*(w.rs(x, src if j == 0 or name[-3:] == "u64" or "b64" in name and "sh" not in name else 1) for j, x in enumerate(o[1:])), *( [w.scc] if name in ("s_sub_co_ci_u32",) else []))
        if isinstance(r, tuple): r, w.scc = r[0], int(r[1])
        elif scc == "nz": w.scc = int((r & (M64 if n == 2 else M32)) != 0)
        w.ws(o[0], r & (M64 if n == 2 else M32), n)
ov = lambda r: (r, not -2**31 <= r < 2**31)
for nm, f in {"s_add_co_i32": lambda a, b: ov(s32(a) + s32(b)), "s_sub_co_i32": lambda a, b: ov(s32(a) - s32(b)), "s_mul_i32": lambda a, b: a * b,
              "s_mul_hi_u32": lambda a, b: a * b >> 32, "s_mov_b32": lambda a: a, "s_movk_i32": lambda a: a, "s_brev_b32": lambda a: int(f"{a:032b}"[::-1], 2),
              "s_min_i32": lambda a, b: (min(s32(a), s32(b)), s32(a) < s32(b)), "s_max_i32": lambda a, b: (max(s32(a), s32(b)), s32(a) > s32(b)),
              "s_max_u32": lambda a, b: (max(a, b), a > b), "s_sub_co_ci_u32": lambda a, b, c: (a - b - c, a < b + c),
              "s_cvt_f32_u32": lambda a: f2i(a), "s_cvt_u32_f32": lambda a: int(i2f(a)), "s_mul_f32": lambda a, b: f2i(i2f(a) * i2f(b))}.items(): sop(nm, f)
for nm, f in {"s_and_b32": lambda a, b: a & b, "s_or_b32": lambda a, b: a | b, "s_xor_b32": lambda a, b: a ^ b, "s_lshl_b32": lambda a, b: a << (b & 31), "s_lshr_b32": lambda a, b: a >> (b & 31),
              "s_ashr_i32": lambda a, b: s32(a) >> (b & 31), "s_not_b32": lambda a: ~a, "s_abs_i32": lambda a: abs(s32(a))}.items(): sop(nm, f, scc="nz")
for k in (1, 2, 3): sop(f"s_lshl{k}_add_u32", lambda a, b, k=k: ((a << k) + b, (a << k) + b > M32))
@op("s_bfe_u32")
def _(w, o, m, n):
    a, b = w.rs(o[1]), w.rs(o[2]); r = a >> (b & 31) & ((1 << (b >> 16 & 127)) - 1); w.scc = int(r != 0); w.ws(o[0], r)
for nm, f in {"s_add_nc_u64": lambda a, b: a + b, "s_mul_u64": lambda a, b: a * b, "s_mov_b64": lambda a: a}.items(): sop(nm, f, 2)
sop("s_or_b64", lambda a, b: a | b, 2, scc="nz")
sop("s_lshl_b64", lambda a, b: a << (b & 63), 2, scc="nz"); sop("s_lshr_b64", lambda a, b: a >> (b & 63), 2, scc="nz")
@op("s_addk_co_i32")
def _(w, o, m, n):
    k = w.rs(o[1]); k = k - 65536 if k & 0x8000 else k; r = s32(w.rs(o[0])) + s32(k); w.scc = int(ov(r)[1]); w.ws(o[0], r)
@op("s_mulk_i32")
def _(w, o, m, n): k = w.rs(o[1]) & 0xFFFF; w.ws(o[0], w.rs(o[0]) * (k - 65536 if k & 0x8000 else k))
@op("s_bitset1_b32")
def _(w, o, m, n): w.ws(o[0], w.rs(o[0]) | 1 << (w.rs(o[1]) & 31))
@op("s_bitcmp1_b32")
def _(w, o, m, n): w.scc = w.rs(o[0]) >> (w.rs(o[1]) & 31) & 1
@op("s_bitcmp0_b32")
def _(w, o, m, n): w.scc = 1 - (w.rs(o[0]) >> (w.rs(o[1]) & 31) & 1)
@op("s_cselect_b32")
def _(w, o, m, n): w.ws(o[0], w.rs(o[1] if w.scc else o[2]))
import operator as opr
CMP = dict(eq=opr.eq, lg=opr.ne, ne=opr.ne, gt=opr.gt, ge=opr.ge, lt=opr.lt, le=opr.le)
for c, f in CMP.items():
    for ty, conv in (("i32", s32), ("u32", lambda x: x), ("u64", None)):
        def g(w, o, m, n, f=f, conv=conv): w.scc = int(f(w.rs(o[0], 2), w.rs(o[1], 2)) if conv is None else f(conv(w.rs(o[0])), conv(w.rs(o[1]))))
        OPS[f"s_cmp_{c}_{ty}"] = g
        def h(w, o, m, n, f=f, ty=ty):
            t = I32 if ty == "i32" else U32; r = f(w.rv(o[1]).view(t), w.rv(o[2]).view(t)) & w.mask(); w.ws(o[0], int(sum(1 << int(i) for i in np.flatnonzero(r))))
        if ty != "u64": OPS[f"v_cmp_{c}_{ty}"] = h
def jump(name, cond):
    @op(name)
    def _(w, o, m, n):
        if cond(w): k = int(o[0], 0); w.pc = w.g.index[n + 4 * (k - 65536 if k & 0x8000 else k)]
jump("s_branch", lambda w: True); jump("s_cbranch_scc0", lambda w: not w.scc); jump("s_cbranch_scc1", lambda w: w.scc)
jump("s_cbranch_vccnz", lambda w: w.vcc); jump("s_cbranch_vccz", lambda w: not w.vcc); jump("s_cbranch_execz", lambda w: not w.ex)
@op("s_get_pc_i64")
def _(w, o, m, n): w.ws(o[0], n, 2)
@op("s_and_saveexec_b32")
def _(w, o, m, n): x = w.rs(o[1]); w.ws(o[0], w.ex); w.ex &= x; w.scc = int(w.ex != 0)
@op("v_s_rcp_f32")
def _(w, o, m, n): w.ws(o[0], f2i(float(F32(1) / F32(i2f(w.rs(o[1]))))))
@op("v_readfirstlane_b32")
def _(w, o, m, n): w.ws(o[0], int(w.rv(o[1])[int(np.flatnonzero(w.mask())[0]) if w.ex else 0]))
# vector ALU
def vop(name, f, t=U32):
    @op(name)
    def _(w, o, m, n):
        with np.errstate(all="ignore"): r = f(*(w.rv(x).view(t) for x in o[1:]))
        w.wv(o[0], np.asarray(r).view(U32) if np.asarray(r).dtype == t else np.asarray(r))
sh = lambda x: x & U32(31)
for nm, f in {"v_add_nc_u32": lambda a, b: a + b, "v_sub_nc_u32": lambda a, b: a - b, "v_subrev_nc_u32": lambda a, b: b - a, "v_and_b32": lambda a, b: a & b, "v_or_b32": lambda a, b: a | b,
              "v_mov_b32": lambda a: a, "v_lshlrev_b32": lambda a, b: b << sh(a), "v_lshrrev_b32": lambda a, b: b >> sh(a), "v_min_u32": np.minimum, "v_mul_lo_u32": lambda a, b: a * b,
              "v_mul_hi_u32": lambda a, b: (a.astype(U64) * b) >> np.uint64(32), "v_mul_u32_u24": lambda a, b: (a & U32(0xFFFFFF)) * (b & U32(0xFFFFFF)),
              "v_mad_u32_u24": lambda a, b, c: (a & U32(0xFFFFFF)) * (b & U32(0xFFFFFF)) + c, "v_mad_u32": lambda a, b, c: a * b + c, "v_add3_u32": lambda a, b, c: a + b + c,
              "v_and_or_b32": lambda a, b, c: a & b | c, "v_or3_b32": lambda a, b, c: a | b | c, "v_lshl_add_u32": lambda a, b, c: (a << sh(b)) + c, "v_add_lshl_u32": lambda a, b, c: (a + b) << sh(c),
              "v_lshl_or_b32": lambda a, b, c: a << sh(b) | c, "v_bfe_u32": lambda a, b, c: a >> sh(b) & ((U32(1) << sh(c)) - U32(1)), "v_cvt_f32_ubyte0": lambda a: (a & U32(255)).astype(F32).view(U32)}.items(): vop(nm, f)
vop("v_ashrrev_i32", lambda a, b: b >> (a & 31), I32); vop("v_med3_i32", lambda a, b, c: np.sort(np.stack([a, b, c]), 0)[1], I32)
vop("v_rcp_f32", lambda a: F32(1) / a, F32); vop("v_mul_f32", lambda a, b: a * b, F32); vop("v_trunc_f32", np.trunc, F32)
@op("v_cvt_u32_f32")
def _(w, o, m, n): w.wv(o[0], np.clip(w.rv(o[1]).view(F32).astype(np.float64), 0, M32).astype(U32))
@op("v_bitop2_b32")
def _(w, o, m, n):
    a, b = w.rv(o[1]), w.rv(o[2]); t = int(next(x for x in m if x.startswith("bitop3"))[7:], 0)
    f = {0x40: a & b, 0x54: a | b, 0x14: a ^ b}.get(t)
    if f is None: raise Fault(f"bitop {t:#x}")
    w.wv(o[0], f)
@op("v_cndmask_b32")
def _(w, o, m, n): w.wv(o[0], np.where(w.bits(o[3] if len(o) > 3 else "vcc_lo"), w.rv(o[2]), w.rv(o[1])))
@op("v_mov_b64")
def _(w, o, m, n):
    a = w.vr(o[0], 2); w.regs(a, 2)
    if w.ex != M32: raise Fault("exec")
    if w.parse(o[1], 2)[0] == "v": w.v[a:a + 2] = w.regs(w.vr(o[1], 2), 2).copy()
    else: x = w.rs(o[1], 2); w.v[a], w.v[a + 1] = x & M32, x >> 32
@op("v_lshl_add_u64")
def _(w, o, m, n):
    a = w.vr(o[1], 2); q = w.regs(a, 2).astype(U64); q = q[0] | q[1] << np.uint64(32); q = (q << np.uint64(w.rs(o[2]))) + np.uint64(w.rs(o[3], 2)); d = w.vr(o[0], 2); k = w.mask()
    w.v[d][k], w.v[d + 1][k] = (q & np.uint64(M32)).astype(U32)[k], (q >> np.uint64(32)).astype(U32)[k]
def half(w, x):
    r = w.rv(x[:-2]); return r >> U32(16) if x.endswith(".h") else r & U32(0xFFFF)
@op("v_mov_b16")
def _(w, o, m, n):
    d, x = w.rv(o[0][:-2]), half(w, o[1]); w.wv(o[0][:-2], d & U32(0xFFFF) | x << U32(16) if o[0].endswith(".h") else d & U32(0xFFFF0000) | x)
@op("v_pk_add_f32")
def _(w, o, m, n):
    if m: raise Fault("modifier")
    d, a, b = (w.vr(x, 2) for x in o); r = (w.regs(a, 2).view(F32) + w.regs(b, 2).view(F32)).view(U32); w.regs(d, 2); w.v[d:d + 2] = r if w.ex == M32 else np.where(w.mask(), r, w.v[d:d + 2])
@op("v_cvt_pk_bf16_f32")
def _(w, o, m, n):
    if m: raise Fault("modifier")
    w.wv(o[0], tobf(w.rv(o[1])) | tobf(w.rv(o[2])) << U32(16))
@op("v_wmma_f32_16x16x32_bf16")
def _(w, o, m, n):
    if m or w.ex != M32: raise Fault("modifier or exec")
    d, a, b = (w.vr(x, 8) for x in o[:3]); c = None if o[3] == "0" else w.regs(w.vr(o[3], 8), 8); r = wmma(w.regs(a, 8), w.regs(b, 8), c); w.regs(d, 8); w.v[d:d + 8] = r; w.g.nmma = getattr(w.g, "nmma", 0) + 1
def offset(m): return next((int(x[7:], 0) for x in m if x.startswith("offset:")), 0)
@op("ds_load_b128")
def _(w, o, m, n):
    ad = w.rv(o[1]).astype(np.int64) + offset(m); a = w.vr(o[0], 4); k = w.mask(); ad = ad[k]
    if (ad % 16).any() or ad.max(initial=0) + 16 > w.g.size: raise Fault("LDS address")
    gr = ad // 16; w.own(gr, "LDS read", True); w.regs(a, 4); w.v[a:a + 4, k] = w.g.lds[(ad // 4)[None] + np.arange(4)[:, None]]
    w.busy[a:a + 4] = True; np.add.at(w.g.rfly[w.i], gr, 1); w.ds.append(("r", a, 4, gr))
@op("ds_store_b128")
def _(w, o, m, n):
    ad = w.rv(o[0]).astype(np.int64) + offset(m); a = w.vr(o[1], 4); k = w.mask(); ad = ad[k]
    if (ad % 16).any() or ad.max(initial=0) + 16 > w.g.size or len(set(ad)) != len(ad): raise Fault("LDS address")
    gr = ad // 16; w.own(gr, "LDS write", False); w.g.lds[(ad // 4)[None] + np.arange(4)[:, None]] = w.regs(a, 4)[:, k]
    w.g.fly[gr] += 1; w.g.wby[gr] = w.i; w.ds.append(("w", a, 4, gr))
def buf(w, o, m, store, k):
    a = w.vr(o[0], k); r = w.parse(o[2], 4)[1]; S = w.s[r:r + 4]; base = (S[0] | S[1] << 32) & (1 << 57) - 1; num = (S[1] >> 25) | S[2] << 7 | (S[3] & 0x3F) << 39
    so = 0 if o[3] == "null" else w.rs(o[3]); va = w.rv(o[1]).astype(np.int64) + offset(m); 
    for l in np.flatnonzero(w.mask()):
        off = int(va[l]); ok = off + so + 4 * k <= num
        if ok: arr, p = w.g.mem.find(base + off + so, 4 * k); cell = arr[p:p + 4 * k].view(U32)
        if store:
            if ok:
                cell[:] = w.v[a:a + k, l]; w.g.written[p // 2 + np.arange(2 * k)] += 1
            else: w.g.dropped += 1
        else: w.v[a:a + k, l] = cell if ok else 0
    if store: w.regs(a, k)
    else: w.regs(a, k); w.busy[a:a + k] = True; w.ld.append((a, k))
@op("global_store_b64")
def _(w, o, m, n):
    if o[2] != "off" or m: raise Fault("modifier")
    q = w.regs(w.vr(o[0], 2), 2).astype(U64); q = q[0] | q[1] << np.uint64(32); d = w.regs(w.vr(o[1], 2), 2)
    for l in np.flatnonzero(w.mask()):
        arr, p = w.g.mem.find(int(q[l]) & (1 << 57) - 1, 8); arr[p:p + 8].view(U32)[:] = d[:, l]; w.g.written[p // 2 + np.arange(4)] += 1
for k in (2, 4):
    OPS[f"buffer_load_b{32 * k}"] = lambda w, o, m, n, k=k: buf(w, o, m, False, k); OPS[f"buffer_store_b{32 * k}"] = lambda w, o, m, n, k=k: buf(w, o, m, True, k)
# the bounds check of the buffer drops rows past the last one, the coverage check in bits.py counts every other value
# one kernel over a set of workgroups
X0, W0, Y0, A0 = 0x1_0000_0000, 0x20_0000_0000, 0x30_0000_0000, 0x40_0000_0000
def kernel(tag):
    code, index = parse(HERE / "isa" / (tag + ".s")); notes = json.loads((HERE / "isa" / (tag + ".json")).read_text())
    return code, index, notes["group_segment_fixed_size"] or 320 * 1024
def run(tag, waves, cs, wgs, m, x, w, y, lds=None, ngroup=None, gluon=None):
    """x [m, 3584], w [1792, 3584], y [m, 7168] as uint16 (changed in place), output columns 1792:3584. Returns books."""
    code, index, seg = kernel(tag); mem = Mem()
    for b, a, n in ((X0, x, "x"), (W0, w, "w"), (Y0, y, "y")): mem.add(b, a.reshape(-1).view(np.uint8), n)
    out = Y0 + 1792 * 2; written = np.zeros(y.size, np.int32); res = dict(tdm={}, dropped=0, wmma=0)
    if gluon:
        ka = np.frombuffer(struct.pack("<QQQ7i", X0, W0, out, *gluon) + b"\0" * 16, np.uint8).copy(); mem.add(A0, ka, "args"); sg = [A0 & M32, A0 >> 32]
    else:
        v = [0xBAD0, 0xBAD0] + [q for p in (X0, W0, out) for q in (p & M32, p >> 32)] + [m] + ([ngroup] if ngroup is not None else []); sg = v
    for g in wgs:
        G = Group(code, index, mem, waves, lds or seg, sg, g, cs, None); G.written = written
        try: G.run()
        except Fault as e: raise Fault(f"{tag} m={m} workgroup {g}: {e}") from None
        res["tdm"][g] = G.tdm; res["dropped"] += G.dropped; res["wmma"] += getattr(G, "nmma", 0)
    # a shared load must be issued by every workgroup of its mask with the same descriptor
    if cs > 1:
        for c in {g // cs for g in wgs}:
            mem_ = [res["tdm"].get(c * cs + i) for i in range(cs)]
            if None in mem_: continue
            for i, t in enumerate(mem_):
                for wv in range(waves):
                    mine = [e for e in t if e[4] == wv]
                    for q, e in enumerate(mine):
                        if not e[0]: continue
                        if not e[0] >> i & 1: raise Fault(f"{tag} workgroup {i} is not in its own mask {e[0]:#x}")
                        for j in range(cs):
                            if e[0] >> j & 1 and [f for f in mem_[j] if f[4] == wv][q][:4] != e[:4]: raise Fault(f"{tag} shared load {q} differs between {i} and {j}")
    res["written"] = written.reshape(y.shape); return res
