# SPDX-License-Identifier: MIT
"""Paired Stage1/Stage2 tuning for MegaMoEInternode.

Load ``aiter/configs/mega_moe_internode_tuned.csv``, or the file selected by
``AITER_CONFIG_MEGAMOE_INTERNODE``. One row configures both stages. Missing
shapes use built-in rules; a row also chooses the split path (``split_local``),
so Stage1 and Stage2 always follow the same row. There are no per-field
environment overrides.

The key follows the MegaMoE TP table naming: ``gfx, cu_num, model_dim,
inter_dim, experts, topk, tokens, quant, world_size``. The bundled rows assume
eight GPUs per node. Custom tables can override ``gpus_per_node``. Legacy rows
without ``quant`` use A4W4; without topology columns they use EP16 on two
eight-GPU nodes. A8W4 never selects an A4W4 row.
``tokens`` is the per-rank input capacity,
not tokens*topk. ``experts`` is the routed-expert count per EP rank. Internal
lookup functions still accept GEMM rows as ``token`` and divide by topk.

Tile columns use MxNxK. The loader expands them to the selector fields below.
* ``gemm1_mnk``: gemm1_tile_m x 256 x 256.
* ``gemm2_mnk``: gemm2_bm x gemm2_bn x gemm2_bk. M=0 keeps dynamic selection.
* ``shared_mnk``: shared_bm x shared_g2_bn x 256. For A8W8, 0x0x256
  inherits the routed M and GEMM2 N before capacity and LDS adjustments.
  Shared GEMM1 always uses N=256.

Legacy scalar columns are accepted in place of their corresponding tile.

Stage1 parameters:
* ``gemm1_tile_m``: GMM1 M-tile rows (32, 64, 96 or 128); ``G = gemm1_tile_m // 32``
  adjacent 32-row arena tiles form one group and control map allocation.
* ``split_local``: split local/remote-source groups and start local GMM1 early.
  Without a row the shape rule selects split at tokens>=1024. Each path derives its
  associated scheduling, sealing, and padding switches from this setting.
* ``fanout_ctas_per_dest``: Stage1 fanout-role CTA slots per destination GPU.
  Eight destinations reserve 8*N slots. T0 occupies destination 0's first slot
  for CCO/credits/sealing; rail posting slots also skip token copies. These
  CTAs can join GMM1 after their communication work. Unsplit accepts 2..31,
  defaulting to 16; split accepts 9..31 (at least ``FAN2_SHARDS_MIN`` remote
  fanout shards plus one), defaulting to 17. Missing or invalid values fall
  back without discarding other valid fields.
* ``gemm1_b_pf`` / ``gemm1_b_spread`` / ``gemm1_b_cm`` (optional, empty = default):
  GMM1 weight stream. B is loaded ``gemm1_b_pf`` K steps ahead (2, 3 or 4;
  default 2); ``gemm1_b_spread`` 1 issues a step's B refill spread over its MFMAs
  into fresh registers (default 0: after the slot's last MFMA); ``gemm1_b_cm`` is
  the B load cache modifier (0 cached, 1 SC0, 2 NT (default), 3 SC0|NT). Order and
  cache policy only: GMM1 outputs are bitwise the same for every setting.
* ``fanout_payload_rows`` (optional, empty or 0 = all): records a wave of the
  token-batch copy loads before the group-base resolution; it loads the next
  one after each record's stores (4 VGPRs per 64 payload dwords a record:
  a wide model_dim at gemm1_tile_m 128 otherwise loads 16 records at once and
  spills). Bitwise.
* ``gemm1_xcd_n`` (optional, 0/1, default 0): claim GMM1 jobs per XCD, each XCD
  owning a fixed stripe of the n-blocks of every ready group (W1 L2 reuse across
  an expert's groups). Only the job order changes; outputs are bitwise the same.

The dispatch overlap is not a parameter: on split rows the largest power of two
up to ``fanout_ctas_per_dest - 1`` of the shards per destination copy the
remote-source rows and the others join local GMM1 after their local fanout; with
two nodes the rail QPs post their token segments in chunks and fan2 copies each
chunk as it lands (Stage1 derives the chunk from the tokens per rank and the tile
group, see ``_compile_stage1``).

Stage2 parameters:
* ``gemm2_bm``: M tile. 0 selects the path-dependent default: 64 for xGMI,
  128 for SDMA, or 32 when remote-first fusion/tile-group alignment prevents
  the larger tile. SDMA rows retain 0 so a missing SDMA queue can safely fall
  back to the xGMI tile. An explicit tile above 32 may also be used without
  the Stage1 local/remote split; it must divide 32*tile_group.
* ``gemm2_bn``: GEMM2 N tile, 128 or 256; model_dim / gemm2_bn must be even
  (the 8-wave kernel1 runs n_block pairs).
* ``gemm2_bk``: GEMM2 K tile; 0 or empty selects 256 (one E8M0 word per K tile).
* ``gemm2_cu``: persistent grid; 0 uses the operator's worker_blocks.
* ``gemm2_bstages`` / ``gemm2_astages`` (optional, 0 = the M tile's default,
  select_gemm2_pipe_stages: 4 / 3, 2 / 2 at ``gemm2_bm`` 128): B register
  stages (2..6) and A LDS stages (2..4) of the pipelined GEMM2.
* ``gemm2_steal`` (optional, 0/1, default 0): a GEMM2 CTA whose n_block-pair
  column is out of tickets takes over the column with the most left
  (remote-first: only columns in their local half). Combines with G2_TAIL,
  PAD_SKIP and token_ready. Only who runs a unit changes; outputs are bitwise
  the same.
* ``return_chunk_tokens``: token granularity of rail chunks/readiness signals.
* ``intra_comm``: xgmi or sdma; SDMA requires the fused remote-first split path.

Derived, not tuned (no column, no environment variable): the operator computes
these from the row's layout and the shape and passes them to the kernel
builders as compile-time parameters (they appear in the kernel names):
PAD_SKIP (select_pad_skip, select_psk_bm32), G2_TAIL (select_gemm2_tail),
P1DYN (select_p1dyn), GEMM2 W2 non-temporal (select_gemm2_w2_nt), GEMM2 A look-ahead
(select_gemm2_a_look) and the chunked rail dispatch (stage1 DCT).

``us`` is informational and never affects selection. Measured rows record
full-forward GPU event latency for their quant, including quantization and communication,
for EPLB: warmup 10, 40 samples per rank, mean of all 16 per-rank minima.
No redundant configuration tag is stored: the parameter columns already
describe the chosen configuration.
"""

from __future__ import annotations

import csv
import logging
import os
import threading
from dataclasses import dataclass

logger = logging.getLogger(__name__)

_SHAPE_FIELDS = ("gfx", "cu_num", "model_dim", "inter_dim", "experts", "topk", "tokens")
# Other columns of a row: the rest of its key and the measured latency.
_KEY_EXTRA = ("quant", "world_size", "gpus_per_node", "us")


# Strings name selector fields. Integers are fixed kernel dimensions.
_TILE_COLUMNS = {
    "gemm1_mnk": ("gemm1_tile_m", 256, 256),
    "gemm2_mnk": ("gemm2_bm", "gemm2_bn", "gemm2_bk"),
    "shared_mnk": ("shared_bm", "shared_g2_bn", 256),
}


def _expand_tiles(raw: dict, tiles: dict, where: str) -> None:
    for column, dims in tiles.items():
        value = raw[column]
        parts = (value or "").strip().lower().split("x")
        if len(parts) != 3 or not all(part.isdecimal() for part in parts):
            raise ValueError(f"{where}: {column} expects MxNxK (got {value!r})")
        for axis, dim, part in zip("MNK", dims, parts):
            if isinstance(dim, str):
                raw[dim] = part
            elif int(part) != dim:
                raise ValueError(
                    f"{where}: {column} requires {axis}={dim} (got {value!r})"
                )


def _quant_key(quant: str, where: str) -> str:
    quant = str(quant).strip().lower()
    if quant not in ("a4w4", "a8w4"):
        raise ValueError(f"{where}: quant must be a4w4 or a8w4 (got {quant!r})")
    return quant


class _TuneTable:
    """One CSV tune table: ``$<env>`` or ``<default_name>`` next to this file, loaded
    once per path, rows validated at load time (so an error names the CSV row)."""

    def __init__(
        self,
        env: str,
        default_name: str,
        value_fields: tuple,
        validate,
        optional_fields: tuple = (),
    ):
        self.env, self.default_name = env, default_name
        self.value_fields, self.validate = value_fields, validate
        # (name, default): a table without the column (or with it empty) gets
        # the default; the value takes the default's type (int or str).
        self.optional_fields = tuple(optional_fields)
        self._lock = threading.Lock()
        self._cache: dict | None = None
        self._cache_path: str | None = None

    def path(self) -> str:
        override = os.environ.get(self.env)
        if override:
            return override
        from aiter.jit.core import AITER_ROOT_DIR

        return os.path.join(AITER_ROOT_DIR, "aiter", "configs", self.default_name)

    def _load(self, path: str) -> dict:
        table: dict = {}
        if not os.path.isfile(path):
            return table
        with open(path, newline="") as handle:
            reader = csv.DictReader(handle)
            fields = _SHAPE_FIELDS + self.value_fields
            header = set(reader.fieldnames or ())
            tiles = {k: dims for k, dims in _TILE_COLUMNS.items() if k in header}
            expanded = {
                d for dims in tiles.values() for d in dims if isinstance(d, str)
            }
            if header & expanded:
                raise ValueError(
                    f"{path}: tile columns conflict with {sorted(header & expanded)}"
                )
            missing = [f for f in fields if f not in header and f not in expanded]
            if missing:
                raise ValueError(f"{path}: tune table is missing columns {missing}")
            # A retired column would otherwise load and be silently ignored.
            known = {
                *fields,
                *(f for f, _ in self.optional_fields),
                *_KEY_EXTRA,
                *tiles,
            }
            unknown = [f for f in reader.fieldnames or () if f not in known]
            if unknown:
                raise ValueError(f"{path}: tune table has unknown columns {unknown}")
            for lineno, raw in enumerate(reader, start=2):
                if not raw.get("gfx") or raw["gfx"].lstrip().startswith("#"):
                    continue
                _expand_tiles(raw, tiles, f"{path}:{lineno}")
                key = tuple(
                    raw["gfx"].strip() if f == "gfx" else int(raw[f])
                    for f in _SHAPE_FIELDS
                ) + (
                    _quant_key(
                        (raw.get("quant") or "").strip() or "a4w4", f"{path}:{lineno}"
                    ),
                    int((raw.get("world_size") or "").strip() or 16),
                    int((raw.get("gpus_per_node") or "").strip() or 8),
                )
                if key[-2] <= 0 or key[-1] <= 0 or key[-2] % key[-1]:
                    raise ValueError(
                        f"{path}:{lineno}: world_size must divide into equal GPU nodes"
                    )
                row = {f: int(raw[f]) for f in self.value_fields}
                for f, default in self.optional_fields:
                    v = (raw.get(f) or "").strip()
                    row[f] = type(default)(v) if v else default
                self.validate(row, f"{path}:{lineno}")
                table[key] = row
        return table

    def lookup(
        self,
        *,
        gfx,
        cu_num,
        token,
        model_dim,
        inter_dim,
        expert,
        topk,
        quant="a4w4",
        world_size=16,
        gpus_per_node=8,
    ) -> dict | None:
        if (
            int(world_size) <= 0
            or int(gpus_per_node) <= 0
            or int(world_size) % int(gpus_per_node)
        ):
            raise ValueError("tune lookup: world_size must divide into equal GPU nodes")
        key = (
            str(gfx),
            int(cu_num),
            int(model_dim),
            int(inter_dim),
            int(expert),
            int(topk),
            int(token) // int(topk),
            _quant_key(quant, "tune lookup"),
            int(world_size),
            int(gpus_per_node),
        )
        path = self.path()
        with self._lock:
            if self._cache is None or self._cache_path != path:
                self._cache = self._load(path)
                self._cache_path = path
            row = self._cache.get(key)
            if row is not None:
                return row
            # Redundant experts only add physical replicas per rank, so a shape
            # without its own row takes the row of the same shape with the
            # nearest per-rank expert count (ties: the smaller count).
            near = [k for k in self._cache if k[:4] + k[5:] == key[:4] + key[5:]]
            if not near:
                return None
            best = min(near, key=lambda k: (abs(k[4] - key[4]), k[4]))
            logger.info(
                "tune lookup: no row for experts=%d, using the experts=%d row",
                key[4],
                best[4],
            )
            return self._cache[best]


def _chip() -> tuple[str, int]:
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

    return get_gfx_runtime(), get_cu_num()


# Stage1
_ARENA_BM = 32
GEMM1_TILE_MS = (32, 64, 96, 128)
_DEFAULT_GEMM1_TILE_MS = (32, 64, 128)
# Rows per expert up to which gemm1_tile_m=32 is used.
_G1_MAX_ROWS = 48
# Split from this many tokens per rank up (token / topk; see ``split_local`` above).
_SPLIT_MIN_TPR = 1024
# The split path's remote fanout shards per destination are the largest power of
# two up to fanout_ctas_per_dest - 1 (the CCO ticket takes the other shard):
# at least FAN2_SHARDS_MIN, 16 by default.
FAN2_SHARDS_MIN = 8
_FANOUT_CTAS_PER_DEST = {0: 16, 1: 17}
# T0 keeps its CCO role, so dest0 needs another shard; leave compute CTAs free.
FANOUT_CTAS_PER_DEST_MIN, FANOUT_CTAS_PER_DEST_MAX = 2, 31
# GMM1 weight stream and token-batch copy depth (see the docstring); the
# defaults are the original streams.
GEMM1_B_PFS = (2, 3, 4)
GEMM1_B_PF_DEFAULT = 2
GEMM1_B_CMS = (0, 1, 2, 3)
GEMM1_B_CM_DEFAULT = 2
FANOUT_PAYLOAD_ROWS_MAX = 16
_STAGE1_STREAM_DEFAULTS = {
    "gemm1_b_pf": GEMM1_B_PF_DEFAULT,
    "gemm1_b_spread": 0,
    "gemm1_b_cm": GEMM1_B_CM_DEFAULT,
    "fanout_payload_rows": 0,
}


def _validate_stage1(row: dict, where: str) -> None:
    # Reject out-of-domain values here rather than in the Stage1 factory, whose
    # error does not name the CSV row that produced them.
    if row["gemm1_tile_m"] not in GEMM1_TILE_MS:
        raise ValueError(
            f"{where}: gemm1_tile_m must be one of {GEMM1_TILE_MS} (got {row['gemm1_tile_m']})"
        )
    if row["split_local"] not in (0, 1):
        raise ValueError(
            f"{where}: split_local must be 0 or 1 (got {row['split_local']})"
        )
    for key, values in (
        ("gemm1_b_pf", GEMM1_B_PFS),
        ("gemm1_b_spread", (0, 1)),
        ("gemm1_b_cm", GEMM1_B_CMS),
    ):
        if row[key] not in values:
            raise ValueError(f"{where}: {key} must be one of {values} (got {row[key]})")
    if not 0 <= row["fanout_payload_rows"] <= FANOUT_PAYLOAD_ROWS_MAX:
        raise ValueError(
            f"{where}: fanout_payload_rows must be in [0, {FANOUT_PAYLOAD_ROWS_MAX}] "
            f"(got {row['fanout_payload_rows']})"
        )
    minimum = FAN2_SHARDS_MIN + 1 if row["split_local"] else FANOUT_CTAS_PER_DEST_MIN
    fs = row.get("fanout_ctas_per_dest")
    if fs is None or not minimum <= fs <= FANOUT_CTAS_PER_DEST_MAX:
        fs = default_fanout_ctas_per_dest(row["split_local"])
    row["fanout_ctas_per_dest"] = fs
    if row.get("gemm1_xcd_n", 0) not in (0, 1):
        raise ValueError(
            f"{where}: gemm1_xcd_n must be 0 or 1 (got {row['gemm1_xcd_n']})"
        )


def default_split_local(token: int, topk: int) -> int:
    """Split from ``_SPLIT_MIN_TPR`` tokens per rank up (see docstring).

    ``token`` is the GEMM row count (tokens per rank x top-k)."""
    return 1 if int(token) // max(1, int(topk)) >= _SPLIT_MIN_TPR else 0


def default_gemm1_tile_m(token: int, expert: int, split_local: int = 1) -> int:
    """Split path: 32 for few rows per expert, 128 otherwise (fitted).
    Unsplit path: the smallest gemm1_tile_m that holds the balanced rows.

    ``token / expert`` is the balanced rows-per-expert estimate (``token`` is the
    GEMM row count, ``expert`` the per-rank count).
    """
    rows = int(token) / max(1, int(expert))
    if not split_local:
        return next(
            (m for m in _DEFAULT_GEMM1_TILE_MS if m >= rows),
            max(_DEFAULT_GEMM1_TILE_MS),
        )
    return 32 if rows <= _G1_MAX_ROWS else 128


def default_fanout_ctas_per_dest(split_local: int) -> int:
    """Safe default shared by table validation and shape-rule fallback."""
    return _FANOUT_CTAS_PER_DEST[int(bool(split_local))]


def select_stage1_tile(**kwargs) -> dict:
    """Select the Stage1 tile alone for window sizing and diagnostics."""
    return select_stage1_with_tune(**kwargs)[0]


def select_stage1_with_tune(
    *,
    token: int,
    model_dim: int,
    inter_dim: int,
    expert: int,
    topk: int,
    quant: str = "a4w4",
    world_size: int = 16,
    gpus_per_node: int = 8,
) -> tuple[dict, dict | None]:
    """Return the Stage1 tile and the same tuning row for Stage2 (None on miss).

    Tile fields: ``{"gemm1_tile_m", "split_local", "fanout_ctas_per_dest", "gemm1_b_pf",
    "gemm1_b_spread", "gemm1_b_cm", "fanout_payload_rows", "gemm1_xcd_n", "source"}`` for this
    shape; ``source`` is ``table`` or ``default`` (the built-in rule).  The kernel
    name (``_tg{G}``, ``_fos{N}``, ``_slg``, ``_g1pf{N}`` ...) remains the ground truth for what ran.

    ``split_local`` comes from the table row when there is one; otherwise the tokens-per-rank rule
    (``default_split_local``) picks it and the built-in gemm1_tile_m and fanout follow.

    The split path needs at least ``FAN2_SHARDS_MIN`` remote fanout shards plus the
    CCO ticket, so its minimum fanout count is 9 (default 17); the unsplit minimum is 2.
    A missing or out-of-range table fanout uses the same path's default while
    preserving that row's tile and copy roles.
    """
    split = default_split_local(token, topk)
    tuned = None
    try:
        gfx, cu_num = _chip()
        tuned = lookup_tune(
            gfx=gfx,
            cu_num=cu_num,
            token=token,
            model_dim=model_dim,
            inter_dim=inter_dim,
            expert=expert,
            topk=topk,
            quant=quant,
            world_size=world_size,
            gpus_per_node=gpus_per_node,
        )
    except ValueError:
        # A malformed table is a configuration error, not a miss.
        raise
    except Exception:
        # Anything else (no device, no aiter root) falls back to the rule.
        logger.debug("Stage1 tune lookup failed; using built-in rules", exc_info=True)
        tuned = None
    if tuned is not None:
        out = {
            key: tuned[key]
            for key in (
                "gemm1_tile_m",
                "split_local",
                "fanout_ctas_per_dest",
                *_STAGE1_STREAM_DEFAULTS,
                "gemm1_xcd_n",
            )
        }
        source = "table"
    else:
        out = {
            "split_local": split,
            "gemm1_tile_m": default_gemm1_tile_m(token, expert, split),
            "fanout_ctas_per_dest": default_fanout_ctas_per_dest(split),
            **_STAGE1_STREAM_DEFAULTS,
            "gemm1_xcd_n": 0,
        }
        source = "default"
        _validate_stage1(out, "stage1 tile rule")
    out["source"] = source
    return out, tuned


# Fused stage2 CTA width.  8 waves (one CTA per CU, each CTA runs an n_block
# pair over a shared A tile), so model_dim / gemm2_bn must be even.
STAGE2_FUSED_WAVES = 8


def select_stage2_waves(n_blocks: int) -> int:
    """Waves per fused-stage2 CTA (see STAGE2_FUSED_WAVES)."""
    if int(n_blocks) % 2:
        raise ValueError(
            f"fused stage2 needs an even GEMM2 n_block count (model_dim / gemm2_bn = {n_blocks})"
        )
    return STAGE2_FUSED_WAVES


# Stage2
NUM_QP = 8
GEMM2_BNS = (128, 256)
GEMM2_BMS = (32, 64, 96, 128)
GEMM2_BKS = (256,)
DEFAULT_GEMM2_BK = 256
# Pipelined GEMM2 B register / A LDS stages; 0 = select_gemm2_pipe_stages.
GEMM2_BSTAGES = (2, 3, 4, 5, 6)
GEMM2_ASTAGES = (2, 3, 4)
# Default GEMM2 M tile of the fused stage2 per intra-node path: xGMI 64
# (128 stalls at large TPR), SDMA 128.
GEMM2_BM_XGMI, GEMM2_BM_SDMA = 64, 128
STAGE2_INTRA_COMMS = ("xgmi", "sdma")
DEFAULT_GEMM2_BN = 128
DEFAULT_GEMM2_CU = 0
GEMM2_CU_MAX = 2048
# From this max_tok_per_rank the fused stage2 ships its intra-node rows with
# the copy engines (SDMA) instead of xGMI stores from the GEMM2 epilogue.
STAGE2_SDMA_MIN_TPR = 2048
# SDMA chunk = tickets (32-row tiles) per engine-side wait.  The waits are all
# posted up front and serialised on the queue, so the chunk grows with the
# rows to keep ~STAGE2_SDMA_CHUNKS of them.  See select_sdma_chunk_tiles.
STAGE2_SDMA_CHUNKS = 16
STAGE2_SDMA_CHUNK_TILES_MIN = 128
# Send-buffer size in rows per max_tok_per_rank * topk; rows past it go out as
# xGMI stores.
# Bytes per peer that build up before the posted SDMA put is cut (the copy
# engines need multi-MB puts to reach full link bandwidth).
STAGE2_SDMA_PUT_BYTES = 4 << 20
STAGE2_SDMA_SEND_ROWS_PER_ROUTE = 2


def _validate_stage2(row: dict, where: str) -> None:
    # Reject out-of-domain values at load time rather than letting them reach
    # the Stage2 compile, whose error message says nothing about the CSV row.
    chunk = row["return_chunk_tokens"]
    if chunk < 4:
        raise ValueError(f"{where}: return_chunk_tokens must be >= 4 (got {chunk})")
    bn = row["gemm2_bn"]
    if bn not in GEMM2_BNS:
        raise ValueError(f"{where}: gemm2_bn must be one of {GEMM2_BNS} (got {bn})")
    cu = row["gemm2_cu"]
    if not 0 <= cu <= GEMM2_CU_MAX:
        raise ValueError(f"{where}: gemm2_cu must be in [0, {GEMM2_CU_MAX}] (got {cu})")
    bm = row["gemm2_bm"]
    if bm and bm not in GEMM2_BMS:
        raise ValueError(f"{where}: gemm2_bm must be one of {GEMM2_BMS} (got {bm})")
    bk = row["gemm2_bk"]
    if bk and bk not in GEMM2_BKS:
        raise ValueError(f"{where}: gemm2_bk must be one of {GEMM2_BKS} (got {bk})")
    for name, choices in (
        ("gemm2_bstages", GEMM2_BSTAGES),
        ("gemm2_astages", GEMM2_ASTAGES),
    ):
        if row[name] and row[name] not in choices:
            raise ValueError(
                f"{where}: {name} must be 0 or one of {choices} (got {row[name]})"
            )
    if row["gemm2_steal"] not in (0, 1):
        raise ValueError(
            f"{where}: gemm2_steal must be 0 or 1 (got {row['gemm2_steal']})"
        )
    comm = row["intra_comm"]
    if comm and comm not in STAGE2_INTRA_COMMS:
        raise ValueError(
            f"{where}: intra_comm must be one of {STAGE2_INTRA_COMMS} or empty (got {comm!r})"
        )


# a8w8 shared-expert GEMM2 n-blocks the tune table may pick (0 = gemm2_bn).
SHARED_G2_BNS = (0, 64, 128)
# a8w8 shared m-tile rows the tune table may pick (0 = the routed GEMM1 tile).
SHARED_BMS = (0, 32, 64, 96, 128)


def _validate_tune(row: dict, where: str) -> None:
    """Validate the paired Stage1 and Stage2 parameters in one CSV row."""
    _validate_stage1(row, where)
    _validate_stage2(row, where)
    if row.get("shared_mode", "") not in ("", "pre", "post", "split"):
        raise ValueError(
            f"{where}: shared_mode must be pre, post, split or empty "
            f"(got {row['shared_mode']!r})"
        )
    if row.get("shared_g2_bn", 0) not in SHARED_G2_BNS:
        raise ValueError(
            f"{where}: shared_g2_bn must be one of {SHARED_G2_BNS} "
            f"(got {row['shared_g2_bn']!r})"
        )
    if row.get("shared_bm", 0) not in SHARED_BMS:
        raise ValueError(
            f"{where}: shared_bm must be one of {SHARED_BMS} "
            f"(got {row['shared_bm']!r})"
        )


TUNE_TABLE = _TuneTable(
    "AITER_CONFIG_MEGAMOE_INTERNODE",
    "mega_moe_internode_tuned.csv",
    ("gemm1_tile_m", "split_local", "return_chunk_tokens", "gemm2_bn"),
    _validate_tune,
    # 0 / "" = the built-in rule
    optional_fields=(
        ("fanout_ctas_per_dest", 0),
        ("gemm2_cu", DEFAULT_GEMM2_CU),
        ("gemm2_bm", 0),
        ("gemm2_bk", 0),
        ("intra_comm", ""),
        *_STAGE1_STREAM_DEFAULTS.items(),
        ("gemm1_xcd_n", 0),
        ("gemm2_bstages", 0),
        ("gemm2_astages", 0),
        ("gemm2_steal", 0),
        ("gemm2_pair", 0),
        # fused shared experts: where the shared units run ("" = host rule)
        ("shared_mode", ""),
        # a8w8 shared GEMM2 n-block (0 = gemm2_bn): 64 doubles the units and
        # halves each one, for rows that leave CTAs idle in the shared GEMM2
        ("shared_g2_bn", 0),
        # a8w8 shared m-tile rows (0 = the routed GEMM1 tile, gemm1_tile_m);
        # taller tiles cut W1 re-reads and GEMM1 unit waves (shared_experts.shared_bm)
        ("shared_bm", 0),
    ),
)


def lookup_tune(
    *,
    gfx: str,
    cu_num: int,
    token: int,
    model_dim: int,
    inter_dim: int,
    expert: int,
    topk: int,
    quant: str = "a4w4",
    world_size: int = 16,
    gpus_per_node: int = 8,
) -> dict | None:
    """Return one paired configuration, or None when the shape/path has no row.

    ``token`` is the GEMM row count (tokens per rank times topk); the CSV uses
    per-rank ``tokens``. ``expert`` maps to the per-rank ``experts`` column;
    without an exact row, the same shape's nearest ``experts`` row is used.
    Stage1 and Stage2 share the row, including its split path.
    """
    row = TUNE_TABLE.lookup(
        gfx=gfx,
        cu_num=cu_num,
        token=token,
        model_dim=model_dim,
        inter_dim=inter_dim,
        expert=expert,
        topk=topk,
        quant=quant,
        world_size=world_size,
        gpus_per_node=gpus_per_node,
    )
    return row


def select_gemm2_bk(tuned: dict | None) -> tuple[int, str]:
    """GEMM2 K tile and its source: table > default."""
    bk = int((tuned or {}).get("gemm2_bk", 0))
    if not bk:
        return DEFAULT_GEMM2_BK, "default"
    if bk not in GEMM2_BKS:
        raise ValueError(f"gemm2_bk must be one of {GEMM2_BKS} (got {bk}, from table)")
    return bk, "table"


def select_gemm2_sched(tuned: dict | None) -> dict:
    """GEMM2 pipeline depths and claim knobs from the table row (0 = off / the
    kernel's default): ``gemm2_bstages``, ``gemm2_astages``, ``gemm2_steal``."""
    return {
        name: int((tuned or {}).get(name, 0))
        for name in ("gemm2_bstages", "gemm2_astages", "gemm2_steal")
    }


def select_gemm2_bn(tuned: dict | None) -> tuple[int, str]:
    """GEMM2 N tile and its source: table > default.

    ``tuned`` is the ``lookup_tune`` result (``None`` on a miss); the
    caller already has it, so this does not look the table up again.
    """
    if tuned:
        bn, source = int(tuned["gemm2_bn"]), "table"
    else:
        bn, source = DEFAULT_GEMM2_BN, "default"
    if bn not in GEMM2_BNS:
        raise ValueError(
            f"gemm2_bn must be one of {GEMM2_BNS} (got {bn}, from {source})"
        )
    return bn, source


def select_gemm2_bm(
    tuned: dict | None, *, gemm1_tile_m: int, remote_first: bool, sdma: bool
) -> tuple[int, str]:
    """GEMM2 M tile and its source: table > rule (fused stage2: GEMM2_BM_SDMA
    or GEMM2_BM_XGMI by the intra-node path, while the tile group holds it) > 32.

    The default larger tile is selected for fused remote-first stage2. An
    explicit larger tile also works on the unsplit path when it covers whole
    32-row tiles of one Stage1 M tile (``gemm1_tile_m % bm == 0``).
    """
    bm = int((tuned or {}).get("gemm2_bm", 0))
    if not bm:
        want = GEMM2_BM_SDMA if sdma else GEMM2_BM_XGMI
        if remote_first and int(gemm1_tile_m) % want == 0:
            return want, "default"
        return 32, "default"
    if bm == 32:
        return 32, "table"
    if bm not in GEMM2_BMS or int(gemm1_tile_m) % bm:
        raise ValueError(
            f"gemm2_bm {bm} must be one of {GEMM2_BMS} and divide gemm1_tile_m "
            f"(gemm1_tile_m {gemm1_tile_m})"
        )
    return bm, "table"


# G2_TAIL rule: on from this GEMM2 M tile up. It gains at BM96 and loses at
# BM32 / BM64 (a half unit costs more than half a BM32/64 unit: per-step W2
# latency).
GEMM2_TAIL_MIN_BM = 96


def select_gemm2_tail(
    *,
    gemm2_bm: int,
    gemm2_bn: int,
    sdma: bool,
    psk_bm32: bool,
    gemm2_steal: bool = False,
) -> bool:
    """G2_TAIL (stage2 ``g2_tail=``), from the layout.

    The last tail units of every GEMM2 column run as half units (one n_block
    over all 8 waves, bitwise the paired results) and a CTA whose column is
    done takes neighbour columns' tail halves. On with gemm2_bn 128, the xGMI
    path (no SDMA) and 96 <= gemm2_bm (a half unit pays off only from a 96-row
    body). With ``psk_bm32`` only together with ``gemm2_steal``: the steal
    loop resolves BM32 half units; a tag-aware tail loop without it is slower
    at small TPR. Without psk_bm32 the plain tail loops
    strip the PAD_SKIP tags and run padding units like the GBM body.
    """
    return (
        int(gemm2_bn) == 128
        and not sdma
        and (not psk_bm32 or bool(gemm2_steal))
        and int(gemm2_bm) >= GEMM2_TAIL_MIN_BM
    )


def select_pad_skip(*, gemm1_tile_m: int) -> bool:
    """PAD_SKIP for one operator, from the layout: Stage1 tags tile_src_of_dst
    (both paths) and the unsplit ready queue with real 32-row tile counts and
    Stage2 reads / strips the tags, so both kernels take this one decision
    (``pad_skip=``). Every launch decides per unit from its actual counts: a
    GEMM2 unit (and, unsplit, a GEMM1 tile group) without real rows is skipped.
    On whenever gemm1_tile_m > 32.
    """
    return int(gemm1_tile_m) > _ARENA_BM


def select_psk_bm32(*, gemm1_tile_m: int, split_local: bool) -> bool:
    """PAD_SKIP BM32 bodies (Stage1 / Stage2 ``psk_bm32=``): on the unsplit
    path with gemm1_tile_m 64 or 96 a tile group (GEMM2 unit) with only its first
    32-row tile real runs a BM32 body on it. Off at gemm1_tile_m 128 (the extra
    BM32 bodies spill: VGPR spills 1-6 -> 4-40) and on the split
    path: such a group runs the full gemm1_tile_m body on padded tiles.
    """
    return int(gemm1_tile_m) in (64, 96) and not split_local


def merge_small_source_tails_dct(mtpr: int) -> int:
    """DCT (chunked-dispatch chunk size) Stage1 picks for ``mtpr`` once
    ``split_chunked64`` forces its group size (``_GB_NB``) to 64 (host-gate
    context only: world_size/gpus_per_node 16/8, so ``RAIL_QPS`` is 4,
    ``dispatch_chunks`` 1). Mirrors the DCT_SEG / DCT halving loop in
    stage1.py so the host can check the structural requirement of
    ``merge_small_source_tails`` (``DCT == 128``) before compiling Stage1 --
    without duplicating or drifting from it, keep this in lockstep with any
    change to that loop. Returns 0 if ``split_chunked64`` would not trigger
    for this ``mtpr`` (DCT_SEG outside [128, 256])."""
    rail_qps, dct_min, dct_max = 4, 64, 256
    dct_seg = (int(mtpr) + rail_qps - 1) // rail_qps
    if not (128 <= dct_seg <= 256):
        return 0
    c = dct_max
    while c >= dct_min and (c > dct_seg // 2 or c % dct_min):
        c //= 2
    return c if c >= dct_min else 0


# Shared GEMM2 units are also claimed in Stage2's arrival wait up to this
# inter_dim: a unit (m-tile x inter x 2 g2_bn) has to finish within the gate's
# idle time. DSv4.1 (inter 2304) gains at TPR 512/1024 with
# comm_alg="internode_only"; K3 (inter 3072) is flat, and with a larger inter_dim
# the gate units run past the gate opening and delay the node reduce.
SHARED_GATE_MAX_INTER = 2304


def select_shared_gate(*, mode: str, inter: int, pre_units: bool) -> bool:
    """Whether the fused shared experts' GEMM2 units are also claimed in the
    Stage2 arrival wait (shared_experts ``gate``): "split" mode, no pre-site
    GEMM1 budget (its post claims start with GEMM1 units; not supported), and
    inter_dim up to ``SHARED_GATE_MAX_INTER``."""
    return mode == "split" and not pre_units and int(inter) <= SHARED_GATE_MAX_INTER


# Slice size (CTA steps per claim) of the dynamic part-1 reduce.
P1DYN_DEFAULT = 2


def select_remote_order(
    *,
    split_local: bool,
    world_size: int,
    gpus_per_node: int,
    buffered: bool,
    gemm1_tile_m: int,
    pad_skip: bool,
    g2_tail: bool,
    gemm2_steal: bool,
    w2_nt: bool,
) -> bool:
    """Remote order (Stage1 ``remote_order=`` row sort + Stage2 ``remote_order=``) on
    the unsplit two-node path: GEMM2 runs the PAD_SKIP units holding remote-source
    rows first, then part 1 (remote-plane reduce + rail) overlaps the local units,
    as split_local's remote-first order does. Needs the plain PAD_SKIP GEMM2 loop
    (PAD_SKIP map, no tail / steal; w2_nt rows take the hot-W2 column pool), else
    Stage2 drops it. DS v4.1 a8w4 EP16 with chunked dispatch (min-rank, half-local / random): TPR512 351.1 -> 347.6 / 383.1 -> 378.7,
    TPR1024 549.1 -> 505.5 / 620.6 -> 575.8.
    """
    return bool(
        not split_local
        and world_size == 2 * gpus_per_node
        and gpus_per_node == 8
        and not buffered
        and pad_skip
        and int(gemm1_tile_m) > 32
        and not g2_tail
        and not gemm2_steal
        and not w2_nt
    )


def select_remote_group(topk: int) -> bool:
    """Remote order's remote half: whole GEMM1 groups holding remote-source rows
    (True) or only the 32-row tiles that do. Tiles leave more local GEMM2 work to
    overlap part 1 (node reduce + rail) with, but take an expert's units in two
    passes. GEMM2 work per reduced token grows with topk: at 16 (K3) the groups
    already cover part 1, at 6 (DS v4.1) they do not. a8w4 EP16 TPR512,
    tiles / groups, min-rank eplb, half-local, rank-hot: K3 648/618/611 ->
    638/600/583, DS 341/328/352 -> 376/344/365. The count of local units left at
    run time does not separate the two (tried 2 and 3 per CTA)."""
    return int(topk) > 8


def select_dispatch_split(
    *, mtpr: int, split_local: bool, world_size: int, gpus_per_node: int
) -> tuple:
    """Chunked dispatch posts on the unsplit two-node path (Stage1 ``dispatch_split=``):
    ``(dct, nb, 1, 2)`` = chunks of ``dct = mtpr // 16`` tokens, fan2 batches of 32,
    each rail QP posting [0, 1) [1, 2) [2, end) chunks of its segment, so fan2 starts
    on the two small posts while the NIC still sends the rest. () = one post per QP.
    DS v4.1 a8w4 EP16 (min-rank, random / half-local):
    TPR512 395.3 -> 382.2 / 362.2 -> 348.7, TPR1024 707.7 -> 621.0 / 573.5 -> 549.7.
    TPR256 has 64 rows per QP: two 32-token posts, ``(32, 32, 1)``
    (255.6 -> 249.8 / 227.9 -> 229.0; K3 a8w4 within 1%). TPR64 / 128 within 2%
    (each QP has too few rows), so off below 256.
    """
    if split_local or (world_size, gpus_per_node) != (16, 8):
        return ()
    if mtpr == 256:
        return (32, 32, 1)
    if not 512 <= mtpr <= 1024:
        return ()
    return (int(mtpr) // 16, 32, 1, 2)


def select_p1dyn(*, split_local: bool, sdma: bool = False) -> int:
    """Dynamic part-1 reduce claim (Stage2 ``p1dyn=``): slice size K in CTA steps,
    0 = static per-CTA shares. Part 1 (remote-plane reduce + rail post between the
    remote and local GEMM2 halves) exists only on the split_local path; not with
    the SDMA stage2 (part 1 reads the copy-engine rows through inv; never
    measured). The claim is dynamic, so it is on wherever part 1 exists.
    """
    if not split_local or sdma:
        return 0
    return P1DYN_DEFAULT


def select_gemm2_w2_nt(
    *, mtpr: int, topk: int, local_experts: int, remote_first: bool, gemm2_bm: int
) -> bool:
    """GEMM2 W2 loads non-temporal (stage2 ``w2_nt=``), from the shape: an
    expert's balanced rows (per Stage1 plane with remote-first) mostly fit one
    GEMM2 m-block, so its W2 slice is read once. Measured both ways: rows
    this rule selects are slower without NT, the others slower with it.
    """
    rows_unit = (
        int(mtpr) * int(topk) / max(1, int(local_experts)) / (2 if remote_first else 1)
    )
    return 1.5 * rows_unit <= int(gemm2_bm)


# Default pipelined GEMM2 (B register stages, A LDS stages) per body M tile.
# BM128: 4 / 3 spills 56..78 VGPRs
# (scratch 108..249); 2 / 2 spills 7..28 and ran DS a8w4 -1..-5 %, K3 a4w4
# -3..+1 %, DS a4w4 -2..+3 % against the old serial BM128 GEMM2; 3 / 2 was
# between.
GEMM2_PIPE_STAGES = {128: (2, 2)}
GEMM2_PIPE_STAGES_DEFAULT = (4, 3)


def select_gemm2_pipe_stages(
    gemm2_bm: int, bstages: int = 0, astages: int = 0
) -> tuple[int, int]:
    """(B register stages, A LDS stages) of the pipelined GEMM2: the tune row's
    nonzero ``gemm2_bstages`` / ``gemm2_astages``, else the M tile's default."""
    b, a = GEMM2_PIPE_STAGES.get(int(gemm2_bm), GEMM2_PIPE_STAGES_DEFAULT)
    return int(bstages) or b, int(astages) or a


# GEMM2 A look-ahead from this body M tile up.
GEMM2_ALOOK_MIN_BM = 64


def select_gemm2_a_look(gemm2_bm: int) -> int:
    """GEMM2 K loop A-fragment look-ahead of one body M tile (gemm2_pipe
    ``a_look``): 2 from BM64 up (without it BM64/96 spill in the K loop), 0 at
    BM32 (flat)."""
    return 2 if int(gemm2_bm) >= GEMM2_ALOOK_MIN_BM else 0


def select_gemm2_grid(tuned: dict | None) -> tuple[int, str]:
    """GEMM2 (kernel1) persistent grid and its source: table > 0.

    0 keeps the operator's behaviour of launching ``worker_blocks`` CTAs.
    """
    if tuned:
        cu, source = int(tuned["gemm2_cu"]), "table"
    else:
        cu, source = DEFAULT_GEMM2_CU, "default"
    if not 0 <= cu <= GEMM2_CU_MAX:
        raise ValueError(
            f"gemm2_cu must be in [0, {GEMM2_CU_MAX}] (got {cu}, from {source})"
        )
    return cu, source


def select_stage2_sdma(
    max_tok_per_rank: int, tuned: dict | None = None
) -> tuple[bool, str]:
    """Whether the fused stage2 moves intra-node rows by SDMA, and the source:
    table ``intra_comm`` > rule (TPR >= STAGE2_SDMA_MIN_TPR).  Only the fused
    stage2 has the SDMA path; the caller also needs Stage1's local/remote split.

    The best path depends on the model, not just the TPR, so the tune table
    row takes precedence.
    """
    comm = str((tuned or {}).get("intra_comm", "") or "")
    if comm:
        return comm == "sdma", "table"
    return int(max_tok_per_rank) >= STAGE2_SDMA_MIN_TPR, "default"


def select_sdma_chunk_tiles(rows: int, tile_group_gs: int = 1) -> int:
    """Tickets per SDMA chunk for ``rows`` GEMM rows (mtpr * topk): about
    STAGE2_SDMA_CHUNKS chunks, a power of two >= STAGE2_SDMA_CHUNK_TILES_MIN
    (a multiple of the GEMM2 tile's 32-row tiles, ``tile_group_gs``)."""
    tiles = -(-int(rows) // 32)
    want = max(STAGE2_SDMA_CHUNK_TILES_MIN, -(-tiles // STAGE2_SDMA_CHUNKS))
    ct = 1 << (want - 1).bit_length()
    if ct % int(tile_group_gs):
        raise ValueError(
            f"sdma chunk {ct} tiles is not a multiple of the GEMM2 tile ({tile_group_gs})"
        )
    return ct


@dataclass(frozen=True)
class Stage2Plan:
    """Compile-time choices shared by the dispatch and combine kernels."""

    sdma: bool
    bm: int
    bn: int
    bk: int
    cu: int
    pad_skip: bool
    psk_bm32: bool
    g2_tail: bool
    w2_nt: bool
    remote_order: bool
    p1dyn: int
    chunk_tokens: int


def build_stage2_plan(
    tuned: dict | None,
    *,
    stage1: dict,
    mtpr: int,
    topk: int,
    local_experts: int,
    world_size: int,
    gpus_per_node: int,
    buffered: bool,
    allow_sdma: bool,
) -> Stage2Plan:
    """Derive a complete plan from one row, including after an SDMA queue miss."""
    remote_first = bool(stage1["split_local"])
    tile_m = int(stage1["gemm1_tile_m"])
    sdma = allow_sdma and remote_first and select_stage2_sdma(mtpr, tuned)[0]
    bm, _ = select_gemm2_bm(
        tuned, gemm1_tile_m=tile_m, remote_first=remote_first, sdma=sdma
    )
    bn, _ = select_gemm2_bn(tuned)
    bk, _ = select_gemm2_bk(tuned)
    cu, _ = select_gemm2_grid(tuned)
    steal = bool(select_gemm2_sched(tuned)["gemm2_steal"])
    # Stage1 writes the padding tags that Stage2 consumes.
    pad_skip = select_pad_skip(gemm1_tile_m=tile_m)
    psk_bm32 = pad_skip and select_psk_bm32(
        gemm1_tile_m=tile_m, split_local=remote_first
    )
    tail = select_gemm2_tail(
        gemm2_bm=bm, gemm2_bn=bn, sdma=sdma, psk_bm32=psk_bm32, gemm2_steal=steal
    )
    w2_nt = select_gemm2_w2_nt(
        mtpr=mtpr,
        topk=topk,
        local_experts=local_experts,
        remote_first=remote_first,
        gemm2_bm=bm,
    )
    remote_order = select_remote_order(
        split_local=remote_first,
        world_size=world_size,
        gpus_per_node=gpus_per_node,
        buffered=buffered,
        gemm1_tile_m=tile_m,
        pad_skip=pad_skip,
        g2_tail=tail,
        gemm2_steal=steal,
        w2_nt=w2_nt,
    )
    # K2 unrolls a ready store per chunk token. Cap the default at 512.
    chunk = (tuned or {}).get("return_chunk_tokens", max(4, min(512, mtpr // NUM_QP)))
    return Stage2Plan(
        sdma=sdma,
        bm=bm,
        bn=bn,
        bk=bk,
        cu=cu,
        pad_skip=pad_skip,
        psk_bm32=psk_bm32,
        g2_tail=tail,
        w2_nt=w2_nt,
        remote_order=remote_order,
        p1dyn=select_p1dyn(split_local=remote_first or remote_order, sdma=sdma),
        chunk_tokens=int(chunk),
    )
