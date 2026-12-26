# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compile-time tiles and the ticket arithmetic shared by FlyDSL and CPU tests."""

from dataclasses import dataclass
from functools import cache

HIDDEN = 6144
INTER = 768  # width of a TP4 shard, before concatenating gate and up
EXPERTS = 128
TOPK = 4
TOKENS = (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 256)
MAX_TOKENS = max(TOKENS)
M = 16
SHARED_M = 32
ROWS = MAX_TOKENS * TOPK + EXPERTS * (M - 1)
ROUTED_TILES = ROWS // M
TILES = ROUTED_TILES + MAX_TOKENS // SHARED_M
WAVE = 32
WAVES = 4
THREADS = WAVES * WAVE
NUM_CU = 256
CTAS = 2 * NUM_CU
LEAD = 128  # M tiles, not tokens
STRIP = 8
ROUTER_GROUPS = EXPERTS // (WAVES * M)
ROUTER_TILES = MAX_TOKENS // M
ROUTER_PARTIALS = ROUTER_TILES * M * 4 * EXPERTS  # T<=128: eight splits; T256: four
MAX_STRIPES = 8

# Shared work finishes before its CTA builds the histogram. Only the M-tile
# map survives across GEMMs. The row epilogue borrows the arena after FC2.
ARENA_BYTES = 158 * 1024
MAP = ARENA_BYTES

# Offsets in i32s. One device-side epoch per call, even under graph replay.
EPOCH = 0  # aligned i64, also used to tag peer messages
ERROR = 2
BANK = 32
FILL = 0
PLACED = FILL + EXPERTS
ARRIVED = PLACED + EXPERTS + 32
READY = ARRIVED + TILES
PROJECTED = READY + 8 * TILES
GATED = PROJECTED + 32
ROW_READY = GATED + 32
DOWN = ROW_READY + MAX_TOKENS
DONE = DOWN + MAX_STRIPES * TILES
SYNC_GROUP = 32
SYNC_TOP = DONE + CTAS // SYNC_GROUP * 32
BANK_WORDS = SYNC_TOP + 32
CONTROL_WORDS = BANK + 2 * BANK_WORDS

# T8: two padded K1024 activation panels, independent of four K256 B tiles.
CHUNK_K = 1024
CHUNKS = HIDDEN // CHUNK_K
CHUNK_ROW = CHUNK_K // 2 + 16
CHUNK_SCALE_ROW = CHUNK_K // 128 + 1  # dwords
CHUNK_BYTES = (M * (CHUNK_ROW + 4 * CHUNK_SCALE_ROW) + 511) // 512 * 512


@dataclass(frozen=True)
class Tile:
    up: bool
    shared: bool
    n: int
    k: int
    depth: int
    owners: int
    hint: int
    mirror: bool = False
    chunked: bool = False
    split: int = 1

    @property
    def m(self):
        return SHARED_M if self.shared else M

    @property
    def columns(self):
        return (2 * INTER if self.up else HIDDEN) // self.n


@dataclass(frozen=True)
class Plan:
    up: Tile
    down: Tile
    shared_up: Tile
    shared_down: Tile
    slot_words: int
    hist_unroll: int
    ready: bool
    shared_pool: int
    delay: bool
    router_splits: int

    @property
    def lds_bytes(self):
        return MAP + 4 * ROUTED_TILES

    @property
    def stripe(self):
        # A sender consumes only complete FC2 tiles on both branches.
        return 768 if self.down.n == 768 else 1024

    @property
    def stripes(self):
        return HIDDEN // self.stripe


@cache
def plan(tokens: int, mirror: bool = False) -> Plan:
    """Select by the actual replicated row count, never the workspace capacity."""
    if tokens not in TOKENS:
        raise ValueError(
            f"unsupported gfx1250 TP4 decode size {tokens}; expected {TOKENS}"
        )
    tiny, short = tokens == 8, tokens <= 32
    hint = 0 if tiny else 6
    down_n = 768 if tokens in (16, 40, 48, 56) else 512 if short else 1024
    shared_n = 128 if tokens <= 16 else 256
    return Plan(
        up=Tile(
            True,
            False,
            256 if short else 512,
            256 if short else 128,
            4,
            4,
            hint,
            mirror=mirror and not tiny,
            chunked=tiny,
        ),
        down=Tile(
            False,
            False,
            down_n,
            128,
            2 if down_n == 1024 else 3,
            2,
            hint,
            mirror=mirror and down_n == 1024,
        ),
        shared_up=Tile(
            True,
            True,
            64 if tiny else 128,
            256,
            3,
            1 if tiny else 2,
            6,
            split=2 if tiny else 1,
        ),
        shared_down=Tile(False, True, shared_n, 256, 3 if shared_n == 128 else 2, 2, 6),
        slot_words=(tokens * TOPK + WAVE - 1) // WAVE if short else 0,
        hist_unroll=next(u for u in (1, 2, 4, 8) if u * THREADS >= tokens * TOPK),
        ready=tokens >= 32,
        shared_pool=96 if tokens == 256 else 128,
        delay=short or tokens > 64,
        router_splits=8 if tokens <= 128 else 4,
    )


def router_ctas(tokens, splits):
    return ((tokens + M - 1) // M) * splits * ROUTER_GROUPS


def router_tile(bid, splits):
    tile, part = bid // (splits * ROUTER_GROUPS), bid % (splits * ROUTER_GROUPS)
    return tile, part // ROUTER_GROUPS, part % ROUTER_GROUPS


def down_counter(mt, stripe):
    return DOWN + mt * MAX_STRIPES + stripe


def sender(send_cta, wave, tokens):
    """The first free CTA sends the first four tokens of stripe 0."""
    unit = send_cta * WAVES + wave
    return unit % tokens, unit // tokens


def row_owner(wid, stop, tokens, stripes):
    # Prefer CTAs that had no send in the final round.
    return (wid + CTAS - (stop + tokens * stripes // WAVES) % CTAS) % CTAS


def inbox_row(tp, parity, rank, token):
    """i32 offset of a BF16 row. Fixed strides also cover mixed-size replays."""
    return ((parity * tp + rank) * MAX_TOKENS + token) * (HIDDEN // 2)


def inbox_tag(tp, parity, token, rank, stripe):
    """One 64-bit tag per sending CTA (four tokens), adjacent across reader lanes."""
    payload = 2 * tp * MAX_TOKENS * (HIDDEN // 2)
    group = (parity * MAX_TOKENS + token) // WAVES
    slot = (group * tp + rank) * MAX_STRIPES + stripe
    return payload + slot * 2


def inbox_words(tp):
    return inbox_tag(tp, 1, MAX_TOKENS - 1, tp - 1, MAX_STRIPES - 1) + 2


def validate_tile(
    tile, k, tm, tn, tk, wm, wn, depth, owners, split, fp4, row_major, act, quant
):
    """Do not enable persistent split-K or the private ring on arbitrary tiles."""
    valid = any(
        tile in (p.up, p.down, p.shared_up, p.shared_down)
        for p in (plan(t, tile.mirror) for t in TOKENS)
    )
    expected_m = 2 if tile.shared else 1
    if not valid or (
        k,
        tm,
        tn,
        tk,
        wm,
        wn,
        depth,
        owners,
        split,
        fp4,
        row_major,
        act,
        quant,
    ) != (
        HIDDEN if tile.up else INTER,
        tile.m,
        tile.n,
        tile.k,
        expected_m,
        WAVES // expected_m // tile.split,
        tile.depth,
        tile.owners,
        tile.split,
        not tile.shared,
        tile.up,
        2 if tile.up else 0,
        tile.up,
    ):
        raise ValueError("unsupported persistent TP decode tile")


def select(cond, yes, no):
    return (yes if cond else no) if isinstance(cond, bool) else cond.select(yes, no)


def before_lane(word, wave, bit):
    return select(wave > word, -1, select(wave == word, bit - 1, 0))


def pack_tile(expert, count, end):
    """8-bit id, 11-bit live count and 12-bit exclusive end, below the sign bit."""
    return expert | (count << 8) | (end << 19)


def tile_mn(index, tiles, columns):
    """Spread the N owners of one M tile across CTAs, without padding a short strip."""
    full = index < (tiles // STRIP) * (STRIP * columns)
    m = select(
        full, index // (STRIP * columns) * STRIP + index % STRIP, index // columns
    )
    n = select(full, index // STRIP % columns, index % columns)
    return m, n


def routed_ticket(index, tiles, up_cols, stripe_cols):
    """Interleave completed strips of FC1 with the first FC2 stripe, after the lead.

    The return space is all gate/up jobs followed by all down jobs. Every down
    tile depends only on lower tickets, including for a skewed expert histogram.
    """
    first = LEAD * up_cols
    mixed = select(tiles > LEAD, tiles - LEAD, 0) // STRIP * STRIP
    end = first + mixed * (up_cols + stripe_cols)
    pos = select(index >= first, index - first, 0)
    strip = pos // (STRIP * (up_cols + stripe_cols))
    lane = pos % (STRIP * (up_cols + stripe_cols))
    pair = select(
        lane < STRIP * up_cols,
        first + strip * (STRIP * up_cols) + lane,
        tiles * up_cols + strip * (STRIP * stripe_cols) + lane - STRIP * up_cols,
    )
    tail = select(
        index < tiles * up_cols + mixed * stripe_cols,
        index - mixed * stripe_cols,
        index,
    )
    return select(index < first, index, select(index < end, pair, tail))


def rejoin_gap(tiles, up_cols, total, pool):
    """Let shared CTAs skip first-round down work, never a first-round producer."""
    up = tiles * up_cols
    spare = select(up < CTAS, CTAS - up, 0)
    gap = select(pool < spare, pool, spare)
    return select((tiles < LEAD + STRIP) & (total > CTAS - gap), gap, 0)


def chunk_wait(phase, last=False):
    """B/SB pairs still in flight beyond this tile, plus the next A/SA pair."""
    if not 0 <= phase < 4:
        raise ValueError("invalid K256 phase")
    return 2 * (3 - phase) if last else 6 + 2 * int(phase > 0)
