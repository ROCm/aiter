# SPDX-License-Identifier: MIT
"""Stage2 arrival-plane byte offsets and private scratch word offsets."""

# The compact inverse map follows the SDMA row counter and signal.
SD_CTR_B, SD_SIG_B, SD_INV_B = 128, 136, 256
SD_CDONE_BYTES = 128
SDMA_PLAN_WORDS_MAX = 1024


def sdma_inverse_end(nodes: int, tokens: int, topk: int) -> int:
    return SD_INV_B + nodes * tokens * topk * 4


def sdma_counter_span(
    nodes: int, tokens: int, topk: int, chunks: int
) -> tuple[int, int]:
    """Half-open byte range polled by the copy engine in one arrival plane."""
    start = _ceil_div(sdma_inverse_end(nodes, tokens, topk), 256) * 256
    return start, start + chunks * SD_CDONE_BYTES


def tr_layout(max_tok: int, topk: int, *, atomic: bool) -> dict:
    """Token-ready rail words, byte offsets into a rank's plane_slot_arrived
    plane (per parity), packed at its end; inv and the SDMA chunk counters sit
    at its start.

    cnt[tok]  i32: the rail rank adds -E (rows of tok its node peers compute),
              every peer +1 per finished row; it reaches 0 exactly once.
    q[pos]    i64: non-SDMA ready queue, gen32 << 32 | tok.
              SDMA uses q[tok] as the full compute-ready generation.
              Fixed owners keep their consumed bitmap/cursor in CTA LDS.
    tail/head i32: enqueue / claim counters (separate lines).
    posted[8], rung[8] i32: per QP batches posted / covered by a doorbell.
    req[8]    i64: per QP last flush request.  bdone[b] i32: tokens reduced.
    prog[8]   i64: SDMA landed-row prefix per source rank (gen32 << 32 | end).
    """
    plane = 2 * int(max_tok) * int(topk) * 8
    out, off = {}, 0
    words = (
        ("cnt", max_tok * 4),
        ("q", max_tok * 8),
        ("tail", 4),
        ("head", 4),
        ("scan", 4),
        ("state", max_tok * 4),
        ("posted", 32),
        ("rung", 32),
        ("req", 64),
        ("bdone", (max_tok // 4 + 1) * 4),
        ("issued", (max_tok // 4 + 1) * 4),
        ("prog", 64),
    )
    if atomic:
        # Atomic rail flags: the last value added into each batch ready word.
        words += (("rshadow", (max_tok // 4 + 1) * 8),)
    for name, nbytes in words:
        off = (off + 127) // 128 * 128
        out[name] = off
        off += nbytes
    base = (plane - off) // 256 * 256
    if base < sdma_inverse_end(2, max_tok, topk):
        raise ValueError("token-ready words do not fit the arrival plane")
    out = {k: base + v for k, v in out.items()}
    out["base"] = base
    return out


def _ceil_div(a, b):
    return (a + b - 1) // b


def stage2_scratch_layout(source_nodes, max_tokens, chunk_tokens, num_qp=8):
    """Allocate disjoint i32 scratch spans from topology and chunk geometry."""
    nodes, tokens, chunk_size, qps = map(
        int, (source_nodes, max_tokens, chunk_tokens, num_qp)
    )
    if nodes < 2 or min(tokens, chunk_size, qps) <= 0:
        raise ValueError(
            "Stage2 scratch needs at least two nodes and positive geometry"
        )
    chunks = _ceil_div(tokens, chunk_size)
    peer_qps = (nodes - 1) * qps
    # One WQE counter and one i64 RAIL request per (peer, QP), followed
    # by independent scalar state. Requests must never alias SDMA's epoch.
    req = _ceil_div(peer_qps, 16) * 16
    sdma_epoch = req + 2 * peer_qps
    final = sdma_epoch + 1
    chunk = _ceil_div(final + 1, 64) * 64
    p3 = chunk + nodes * chunks
    # Atomic rail flags: the last absolute value added into each
    # return_group_ready word, i64 per (parity, peer, chunk).
    shadow = _ceil_div(p3 + chunks, 64) * 64
    return {
        "wqe": 0,
        "req": req,
        "sdma_epoch": sdma_epoch,
        "final": final,
        "chunk": chunk,
        "p3": p3,
        "shadow": shadow,
        "words": _ceil_div(shadow + 4 * (nodes - 1) * chunks, 64) * 64,
    }
