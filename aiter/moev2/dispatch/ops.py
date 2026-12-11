# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The MoE op chain: every plan covers it with segments, in order.

What each op reads and writes (`OUTPUTS`, `READS`) fixes every segment's boundaries:
the chain's dependencies decide what a segment hands on and what it reads, not the
segment. A segment cannot hide an output a later op needs, nor hand on one nobody reads.

Outputs and reads are `Buf` kinds (`buf.KINDS`). For a segment covering `first..last`
in a problem's chain (`span_errors` checks it), each output of its ops is one of three
things; this is where they are defined:

- primary output (`Segment.produces`): the output of `last`, exactly one. What the
  next segment of the plan starts from.
- side outputs (`Segment.side_outputs`): outputs of the ops before `last` that a later
  segment still needs. Exactly those an op after the span reads before any op after
  the span writes them again. Example: `sort.quant_a1` covers SORT..QUANT_A1; its
  primary output is the quantized activations ("tokens"), and the routing ("sorted")
  its SORT writes is a side output, since GEMM1 and GEMM2 read it.
- internal: every other output of the span, read only inside it; not declared.
  Example: `mxmoe.gemm1_unsorted` covers SORT..QUANT_INTER; the quantized
  activations its QUANT_A1 writes are read only by its own GEMM1, so they are
  internal, while its routing is a side output (GEMM2 reads it) and its
  intermediate the primary output.

And what it takes in:

- reads (`Segment.reads`): exactly the kinds an op of the span reads before an op of
  the span writes them, which come from an earlier segment or the call. Example:
  `mxmoe.gemm1_unsorted` reads only the call's hidden_states; its own SORT writes the
  routing GEMM1 reads.

A reader takes the newest `Buf` of its kind, primary or side output; a later producer
shadows an earlier one.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

import enum


class Op(enum.IntEnum):
    COMM_IN = 0  # EP dispatch or TP all-gather (only with a ParallelSpec)
    SORT = 1  # route tokens to experts: sorted ids, weights, expert ids, output buffer
    QUANT_A1 = 2  # activations into GEMM1's input format
    GEMM1 = 3  # gate/up projection
    ACT = 4  # activation (and gate * up)
    QUANT_INTER = 5  # intermediate into GEMM2's input format
    GEMM2 = 6  # down projection
    REDUCE = 7  # weighted sum over each token's experts, into the output
    COMM_OUT = 8  # EP combine, TP reduce-scatter/all-reduce (only with a ParallelSpec)
    TAIL = 9  # fused epilogue after the MoE (only when the problem has a tail)


_COMM = (Op.COMM_IN, Op.COMM_OUT)

# The `Buf` kind each op writes: one of the set.
OUTPUTS = {
    Op.COMM_IN: frozenset({"tokens"}),  # the received rows
    Op.SORT: frozenset({"sorted"}),
    Op.QUANT_A1: frozenset({"tokens"}),
    Op.GEMM1: frozenset({"inter"}),
    Op.ACT: frozenset({"inter"}),
    Op.QUANT_INTER: frozenset({"inter"}),
    # A row per route, or those rows written into the peers' slots.
    Op.GEMM2: frozenset({"routed_out", "p2p_scatter"}),
    Op.REDUCE: frozenset({"out"}),
    Op.COMM_OUT: frozenset({"out"}),
    Op.TAIL: frozenset({"out"}),
}

# The `Buf` kinds each op reads: one kind of each set. The routing tensors and
# hidden_states are the call's; SORT reads no `Buf`, QUANT_A1 and COMM_IN read
# hidden_states as "tokens" (`buf.CALL_INPUT`).
READS = {
    Op.COMM_IN: (frozenset({"tokens"}),),
    Op.SORT: (),
    Op.QUANT_A1: (frozenset({"tokens"}),),
    Op.GEMM1: (frozenset({"tokens"}), frozenset({"sorted"})),
    Op.ACT: (frozenset({"inter"}),),
    # The MXFP8 intermediate quantization writes in sorted order; its bypass
    # (AITER_MOE_A8W4_BYPASS_QUANT) hands on the activation scale.
    Op.QUANT_INTER: (
        frozenset({"inter"}),
        frozenset({"sorted"}),
        frozenset({"tokens"}),
    ),
    Op.GEMM2: (frozenset({"inter"}), frozenset({"sorted"})),
    Op.REDUCE: (frozenset({"routed_out", "p2p_scatter"}),),
    Op.COMM_OUT: (frozenset({"out"}),),
    Op.TAIL: (frozenset({"out"}),),
}


def chain(problem) -> tuple:
    """The ops a plan for `problem` must cover."""
    ops = tuple(
        op
        for op in Op
        if op is not Op.TAIL and (problem.parallel is not None or op not in _COMM)
    )
    return ops + (Op.TAIL,) if problem.tail is not None else ops


def span_errors(ops, covers, reads, produces, side_outputs) -> list:
    """How a segment's boundaries break the rules above, in the chain `ops`
    (`chain(problem)`): `covers` `(first, last)`, `reads` the kinds it reads, `produces`
    its primary output kind, `side_outputs` the kinds of its side outputs."""
    first, last = covers
    if first not in ops or last not in ops:
        return []
    i, j = ops.index(first), ops.index(last)
    span, after = ops[i : j + 1], ops[j + 1 :]
    errors = []
    if produces not in OUTPUTS[last]:
        errors.append(
            f"produces {produces}; {last.name} writes {'|'.join(sorted(OUTPUTS[last]))}"
        )
    needed, written = [], set()
    for op in span:
        needed += [g for g in READS[op] if not g & written and g not in needed]
        written |= OUTPUTS[op]
    for kind in sorted(set(reads)):
        if not any(kind in g for g in needed):
            errors.append(f"reads {kind}, which no op of the span reads from before it")
    for g in needed:
        n = len(g & set(reads))
        if n != 1:
            errors.append(
                f"reads {n} of {'|'.join(sorted(g))}; the span reads one from before it"
            )
    expected = set()
    for kind in set().union(*(OUTPUTS[op] for op in span[:-1])) - OUTPUTS[last]:
        rewritten = set()
        for op in after:
            if any(kind in g and not g & rewritten for g in READS[op]):
                expected.add(kind)
                break
            rewritten |= OUTPUTS[op]
    if set(side_outputs) != expected or len(side_outputs) != len(set(side_outputs)):
        errors.append(
            f"side outputs {sorted(side_outputs)}; the ops after it read "
            f"{sorted(expected)} from the span"
        )
    return errors
