# FlyDSL all-reduce kernels

This directory contains the FlyDSL all-reduce kernels for gfx942 and gfx950.
The kernels support bf16 payloads and world sizes (TP) of 2, 4 and 8 in one
node.

## Files

| File | Contents |
|---|---|
| `one_shot_allreduce.py` | The exact one-shot kernel, and its plain epilogue. |
| `one_shot_allreduce_rmsnorm.py` | The one-shot's residual-add + RMSNorm epilogue, its row geometry (`fused_*`) and the split-row exchange. |
| `one_shot_allreduce_sconv.py` | The short-convolution epilogue (Inkling-2) of the one-shot and the exact two-shot: decode, and MTP verify (requests of 8 rows, conv windows), on the fp32 sum or its bf16 rounding. |
| `two_shot_exact_allreduce.py` | The exact Lamport **two-shot** kernel: the one-shot's epilogues on a reduce-scatter + all-gather schedule. |
| `quick_allreduce_mesh.py` | The quantized two-shot **mesh** kernel. |
| `quick_allreduce_ring.py` | The quantized two-shot **ring** kernel. |
| `quick_allreduce_hier.py` | The quantized **hierarchical** kernel, for ranks that split into two groups (the CPU sockets of a PCIe host): a reduce-scatter in each group, an exchange between partner ranks, an all-gather in each group. Each local lap runs the mesh or the ring. |
| `quick_allreduce_epilogue.py` | The plain epilogue of the mesh and the ring, and the hooks every mesh or ring epilogue implements. |
| `quick_allreduce_rmsnorm.py` | The residual-add + RMSNorm epilogues of the mesh and the ring. |
| `quick_allreduce_codec.py` | The INT4, INT5, INT6 and FP16 wire codecs. The mesh and the ring use them. |
| `quick_allreduce_pull.py` | The exact bf16 **pull** kernels of the fused Gemma all-reduce + RMSNorm on graph-registered inputs. |
| `transport.py` | Tile geometry, the inbox cache policy, and the peer store and load primitives. All three kernels use them. |
| `quick_allreduce_lamport.py` | The Lamport handshake's receive (poll and spin), re-arm and post-push release, which the mesh, the ring and the hierarchical kernel share. Each kernel keeps its own buffer count and re-arm timing. |
| `quick_allreduce_fusions.py` | The parts every fused epilogue shares: the RMSNorm arithmetic, the row-to-workgroup geometry, the per-wave reductions and the `RowIO` HBM row access. |

The host classes are in `aiter/ops/flydsl/`:

| File | Contents |
|---|---|
| `one_shot_allreduce.py` | `OneShotAllReduce` and `OneShotAllReduceRMSNorm`, the host classes for the one-shot kernel. |
| `two_shot_exact_allreduce.py` | `TwoShotExactAllReduce`, the host class for the plain exact two-shot, and the two-shot's tuning ladder. |
| `allreduce_sconv.py` | `OneShotAllReduceSconv`, `TwoShotAllReduceSconv` and `AllReduceSconv`, the all-reduce fused with the short convolution, decode and MTP verify. |
| `quick_allreduce.py` | `FlyQuickAllReduce` and `FlyQuickAllReduceRMSNorm`, the host classes for the mesh and the ring (and, fused only, the pull). |
| `pull_allreduce_rmsnorm.py` | `PullAllReduceRMSNorm`, the engine behind `FlyQuickAllReduceRMSNorm(algorithm="pull")`. |
| `allreduce_policy.py` | The limits and the values each kernel can build, the policy records, and the tables: the payload-size boundaries between the three kernels and the tuning ladders, for the plain and the fused all-reduce. |
| `comm_collectives_host_shared.py` | IPC inbox setup, link and socket-group detection (`probe_peer_topology`) and other host helpers. |

The dispatchers are in `aiter/dist/device_communicators/`:

| File | Contents |
|---|---|
| `custom_all_reduce.py` | `CustomAllreduce`. It owns the exact one-shot, plain and fused. |
| `quick_all_reduce.py` | `QuickAllReduce`. It owns the quantized mesh and ring, plain and fused. |
| `flydsl_backends.py` | `FlyDSLAllReduceRMSNorm`, the fused backend. `CustomAllreduce` and `QuickAllReduce` each own one instance. |

## Kernels

`N` is the world size. `S` is the payload size in bytes.

| Kernel | Hops | Wire bytes for each rank | Accuracy | Use |
|---|---|---|---|---|
| One-shot | 1 | `(N-1)*S` | Exact: fp32 accumulate, one bf16 rounding | Small payloads (decode) |
| Exact two-shot | 2 | `2(N-1)/N*S` (bf16 in) | Exact: the one-shot's bits | Decode payloads above the one-shot's window; the fused short convolution |
| Mesh | 2 | `2(N-1)/N*S` | INT4, INT5, INT6 or FP16 on the wire | Medium and large payloads |
| Ring | `2(N-1)` | `2(N-1)/N*S` | INT4, INT6 or FP16 on the wire, per lap | Large payloads, mostly on PCIe |
| Hierarchical | 3 (mesh laps) to `2G-1` (ring laps) | `2(G-1)/G*S` inside the group, `S/G` to the partner | INT4, INT5, INT6 or FP16 on the wire, per lap | Medium and large payloads on a two-socket PCIe host |

### One-shot

Each rank pushes its full payload into the inbox of each peer. Each rank then
reduces the `N` copies. The kernel has no flags. An inbox slot holds a NaN
sentinel until the data of a peer arrives. The reader polls its slot until no
16-bit word is the sentinel.

### Exact two-shot

A reduce-scatter, then an all-gather, both Lamport-handshaked like the
one-shot, with no LDS staging and no workgroup barrier in the loop. Each
wave of a workgroup belongs to one owner rank. A non-owner wave pushes its
16 B atoms to the owner. The owner wave sums all `N` contributions in rank
order in fp32 and pushes the sum to every peer: rounded once to bf16, or in
fp32 where the short convolution reads the unrounded sum. The result is the
one-shot's bits on every rank. The reduce-scatter carries the input dtype
(bf16, or fp32 at the short convolution's MoE site). It runs the one-shot's
epilogues: the plain store or the short convolution.

### Mesh

The mesh is a two-shot all-reduce: a reduce-scatter lap, then an all-gather
lap. In each lap, each rank pushes to all `N-1` peers. Both laps use the same
wire format. The default is INT4 with one E5M2 scale for each group of 16
values. INT5 and INT6 use the same scale and add more bits for each value. FP16
sends the values without quantization and is used in testing.

### Ring

The ring is also a two-shot all-reduce. The ranks make a cycle. In each step,
a rank pushes one contiguous run of data into the inbox of its successor only.
This is better on PCIe, where each GPU has one shared x16 uplink.

### Hierarchical

For hosts whose GPUs split into two uniform groups of `G`, such as the two CPU
sockets of the MI350P host (GPUs 0-3 and 4-7). Ranks at the same position in
the two groups are partners. Three laps: a reduce-scatter inside each group,
an exchange of each rank's partial sum with its partner, and an all-gather
inside each group. Only the exchange crosses the groups, on `G` concurrent
pair streams; the mesh pushes to every remote peer, and the ring sends all of
its bytes over one crossing stream. The default codecs are INT4, INT6 for the
exchange, and INT4: INT4 on the exchange too costs about 1.8 dB, which puts it
under the mesh.

Each local lap runs one of two schedules inside the group, picked per rung of
`HIER_ST_LADDER` (`HierRung.local_rs`, `HierRung.local_ag`), or pinned with
`FlyQuickAllReduce(local_rs=..., local_ag=...)`:

* `mesh`: one hop to all `G-1` other ranks of the group.
* `ring`: `G-1` hops to the next rank of the group, each one contiguous run
  into one inbox. The reduce-scatter quantizes the running partial sum again
  at each hop, so a ring reduce-scatter left to its default codec runs INT6,
  as a TP`G` ring does. The all-gather forwards the bytes it received.

On a host that splits GPUs into two socket groups, `hier` takes the quantized
payloads from its window's floor (28 MiB on PCIe TP8) and the mesh runs below.

Each rank also writes its own exchange packet into its own inbox, so both
partners add the same two packets in the same order and every rank ends with
the same bits. The exchange slots are double-buffered: a partner can run a
super-tile group ahead, because its next local reduce-scatter does not wait
for us.

### Mesh and ring compared

| Item | Mesh | Ring |
|---|---|---|
| Quantizations in the reduce-scatter lap | 1 | `N-1`, one at each hop |
| Default reduce-scatter codec | INT4 | INT4 at TP2, INT6 from TP4 |
| Writers for each inbox slot | `N-1` peers | 1, the ring predecessor |
| LDS staging (TP8, block 256) | Packets for all destinations, 9216 B with INT4 | Packet for one destination, 1664 B with INT6 |

The ring quantizes the running partial sum again at each hop. The maximum
absolute value of the partial sum increases with each hop. For this reason,
the ring needs INT6 on the reduce-scatter lap from TP4. The all-gather lap sends
the received bytes without a change, so it adds only one quantization.

After the all-gather, every rank holds the same bits. Each rank decodes every
chunk from the packets that the lap sends, and the owner of a chunk decodes
its own chunk from the packet that it sent.

### Handshake: flag or Lamport

The mesh and the ring tell a receiver that a packet has landed in one of two
ways (`TwoShotRung.handshake`, or the `handshake` argument of
`FlyQuickAllReduce`):

* `flag`: the sender drains its payload stores (`vmcnt(0)`, a barrier, and on
  a cacheable inbox an L2 writeback), then writes a colour into a 64 B sector
  at the tail of the slot. The receiver spins on that sector.
* `lamport`: no flag. An unwritten inbox dword holds a sentinel, all ones, and
  the sender keeps its packets off that value (`lamport_safe_plane_words` in
  `quick_allreduce_codec.py`). Each thread polls the packet words that it
  reads until none is the sentinel, then writes the sentinel back. This
  removes the drain, the flag store and two barriers from each lap. The poll,
  the re-arm and the release are in `quick_allreduce_lamport.py`.

`lamport_safe_plane_words` keeps every polled dword off the sentinel, per plane:

* The scale dword (four E5M2 bytes) cannot be the sentinel, because the scale
  encode clamps its exponent field to 30. A finite fp16 extremum gives at most
  28; `-Inf`, `+Inf` and NaN land on the clamp, not on `0xFF`, which four
  `-Inf` pairs would turn into the sentinel.
* The INT6 and INT5 extra planes and the INT5/INT6 nibble words are fixed as
  the docstring of `lamport_safe_plane_words` describes.
* An INT4 nibble word whose eight values are all at code 15 moves one of them
  down one step. This needs eight values at -7/8 of their group's extremum,
  which sits in the neighbour thread, so it is rare; a crafted input that hits
  it in every word still gives 29.6 dB.
* The fp16 passthrough turns two NaN halves (`0xFFFF`) into `0x7FFF`.

Every rank decodes the same fixed packet, so the ranks still agree bit for
bit.

The Lamport mesh rotates three inbox buffers (1.5x the flag inbox): the
reduce-scatter and all-gather of a tile are two rounds of one sequence, and a
peer is at most one round ahead. The Lamport ring keeps two buffers per hop,
by super-tile group parity (2x).

On a fine-grained (cacheable) inbox a push can reach the reader by eviction
before the writer's release writes the line back, and a sentinel put back at
once could be overwritten by the same stale line. There the mesh and the ring
re-arm a round late instead (`lamport_defers_rearm`): whole slots, once the
reader holds a later packet from every writer of them, which left after that
writer's release. It costs one more inbox buffer: four on the mesh (2x the flag
inbox), three per hop on the ring (3x). The uncached inbox of xGMI keeps the
re-arm right after the poll. The fused builds take the same handshake
(`FusedTwoShotRung.handshake`, an optional `"handshake"` key on a rung of the
ladder file); their epilogue hooks are unchanged. gfx950 runs Lamport on
xGMI and PCIe, plain and fused; gfx942 runs flag.

The hierarchical kernel runs the Lamport handshake only, on all three laps
(`HierRung` is a `TwoShotRung` whose `handshake` must be `"lamport"`; it takes
no `MeshKnobs`). It re-arms whole slots one super-tile group late,
not each dword right after the poll: on a fine-grained inbox a push can reach
the reader by eviction before the writer's release, and a sentinel put back at
once could be overwritten by the same stale line. It keeps two local buffers
and three exchange buffers (see `quick_allreduce_hier.py`).

### Accuracy limits

The kernels convert the bf16 payload to fp16 and do all arithmetic in packed
fp16, for every wire format.

* A magnitude above 65504 saturates to 65504. The `fp16` wire format is not
  lossless for bf16 values outside the fp16 range.
* The group scale is an E5M2 byte (bias 12) spanning `[2**-12, 1.75 * 2**19]`,
  so every fp16 extremum fits and no group clips below the fp16 limit above,
  including the ring's requantized partial sums. NaN and Inf become finite
  values.

## Inbox memory

Each kernel writes into an IPC inbox on each peer. The `inbox_memory` argument
selects the memory type of the inbox:

* `uncached`: A store cannot stay in a cache. The peers can see the data when
  the store retires.
* `finegrained`: The memory is cacheable. Each publish writes the payload back
  from L2 before the flag store. On PCIe, this mode is faster than `uncached`,
  because uncached peer writes become slow when the fanout is wide.
* `auto` (default): `uncached` on xGMI hosts, `finegrained` on PCIe hosts. The
  interconnect comes from the KFD topology or from `AITER_FLY_AR_LINK` if the KFD
  topology cannot be read. At TP2, `auto` selects `uncached` on PCIe also, because
  there is only one remote peer.

The cache policy for each mode is in `_INBOX_POLICY` in `transport.py`.

## Dispatch

The FlyDSL kernels are not on by default. Set `AITER_FLY_AR=1` to use them.
Then `CustomAllreduce` uses the one-shot for small plain bf16 all-reduce
operations. `QuickAllReduce` uses the mesh and the ring when the INT4
quantization regime is set.

On a host whose ranks split into two uniform groups, `QuickAllReduce` also uses
the hierarchical kernel, in the window the policy gives it. The split comes from 
the KFD link weights or from `AITER_FLY_AR_GROUPS`.

The communicator tries `QuickAllReduce` first, then `CustomAllreduce`. For
this reason, a payload goes to the mesh or the ring if it is in the mesh or
ring window. Other payloads go to `CustomAllreduce`, which uses the one-shot in
the one-shot window and `cross_device_reduce` or RCCL outside it.

`aiter/ops/flydsl/allreduce_policy.py` contains every tuned value, in two
levels:

1. Which algorithm runs a payload. `FAMILY_POLICIES` has one `FamilyPolicy`
   for each arch, link type and world size. A policy has one payload-size
   window for each algorithm (`AllReduceAlgorithm`): `oneshot`, `mesh`,
   `ring` and `hier`. The `hier` window applies only on a host that splits
   (`FamilyPolicy.with_topology`); there it comes first, ends the mesh
   window where its own starts (the mesh runs alone on a host that does not
   split), and moves the start of the ring's window to its own end (on PCIe
   TP8 `hier` is unbounded, so the ring does not run there). A window includes its minimum and excludes its maximum, and a
   maximum of `None` means no upper limit. A missing or empty window disables
   the algorithm. A payload that is in no window goes to `cross_device_reduce`
   or RCCL. `FamilyPolicy.select()` gives the algorithm for a payload size.

   The mesh and the ring run only with the INT4 quantization regime, and their
   windows do not overlap. The one-shot is exact and runs in both modes. With
   quantization on, the mesh and the ring take the payloads of their windows
   first.
2. Which configuration of that algorithm runs. Each algorithm has a tuning
   ladder for each arch, link type and world size: `ONESHOT_LADDER`,
   `MESH_ST_LADDER`, `RING_ST_LADDER` and `HIER_ST_LADDER`.

### Inbox memory of the plain all-reduce

`QuickAllReduce` builds one engine for each ladder rung that a payload of the
algorithm's policy window can select, plus that rung's ST=1 fallback where a
payload of the window has fewer tiles than the rung's super-tile. A rung
outside the window is not built (`FlyQuickAllReduce(payload_range=...)`).

Each engine keeps its IPC inbox until the backend closes, so this memory is
not available to the model or the KV cache. The backend logs the total at
startup, and `inbox_bytes` reports it. On gfx950 with the shipped ladders, for
each GPU:

| Link | TP | Schedules | Inbox |
|---|---|---|--:|
| xGMI | 2 | mesh | 20 MiB |
| xGMI | 4 | mesh | 61 MiB |
| xGMI | 8 | mesh | 35 MiB |
| PCIe | 2 | mesh | 29 MiB |
| PCIe | 4 | mesh, ring | 164 MiB |
| PCIe | 8, no split | mesh, ring | 168 MiB |
| PCIe | 8, two socket groups | mesh, hier | 528 MiB |

On the split PCIe TP8 host, `hier` holds 519 MiB of the total: 408 MiB for
the ST=16 rung and 111 MiB for the ST=8 rung. An inbox grows with the
super-tile and the grid of its rung, and these two rungs have the largest of
both.

## Fused all-reduce + RMSNorm

The three kernels can also run with a residual add and an RMSNorm fused into
the epilogue (`fusion="rmsnorm"`). For each token row:

```text
residual_out = allreduce(inp) + residual
out          = rmsnorm(residual_out) * weight
```

Each kernel file holds the schedule. The schedule reaches HBM only through
an epilogue object, which the factory picks from `fusion`: the plain one
stores the reduced values, and the RMSNorm one in `*_rmsnorm.py` normalizes
them first. The epilogue also fixes the block and the row geometry. Its hooks
run inline in the kernel trace. They cannot hold a runtime `if` or loop,
because the FlyDSL AST rewriter sees only the `@flyc.kernel` body and
`@flyc.jit` functions. The one-shot's split-row exchange is a `@flyc.jit`
helper for that reason.

The quick-reduce RMSNorm epilogue has two extras, both used through
`FlyQuickAllReduceRMSNorm` directly and not routed by the dispatcher:

* `gemma_norm=True` scales by `1 + weight`. It is a runtime kernel operand
  (`w_bias`), so it shares the engines of the usual build.
* `allreduce_rmsnorm_mxfp4` also quantizes `out` to MXFP4 (gfx950, unpadded
  hidden): packed fp4x2 values and shuffled e8m0 scales, bit for bit what
  `per_1x32_f4_quant_hip(out, shuffle=True)` returns. It is a compile-time
  variant (`mxfp4=True`) of the epilogue, so it gets its own engines, built on
  first use or by `preload(hidden, mxfp4=True)`.

The mesh also has a low-latency build (`low_latency=true` on a ladder rung, or the
`low_latency=` argument of `FlyQuickAllReduceRMSNorm`): the epilogue loads the
residual ahead of the exchanges (`prefetch`) and two workgroups per CU stay
resident. It needs `super_tile=1` and the 256-thread block. It is currently
enabled only on xGMI.

A mesh row may span several ranks' reduce-scatter chunks (`wide_rows` in
`quick_reduce_atoms_choices`): the mesh normalizes only once the all-gather has
handed it the whole tile, so `atoms_per_row` may be any divisor of the tile's 8
atoms. The ring normalizes chunk by chunk, so its row still has
to fit one rank's `8 / world_size` atoms.

A rung of a width's own mesh ladder can set `block`
(`FusedTwoShotRung.block`), the workgroup width of that rung. The rung uses
the width's native geometry at that block, or pads the row (`h_pad`) if there
is none. A narrow block gives more tiles per payload at the cost of padding
bytes. This helps small payloads on widths whose only native block is wide
(7168: block 896, 5120: block 640, 8 rows per tile), where few workgroups
run. Large payloads fill the GPU anyway, so they keep the native geometry. An
MXFP4 build never pads, so it keeps the width's own geometry. On a padded
low-latency rung that geometry is not 256 threads wide, so the MXFP4 build of
that rung runs without the low-latency prefetch.

Every block from 128 threads up builds at every TP, TP8 included. The mesh
fanout stores one quad per (destination, sector) of a stripe and covers a
rank-tile in as many stripes as it takes (`mesh_stripe_width`): at block 128
and TP8 that is 4 sectors a stripe, three stripes for INT4's 9 sectors. A
128-thread tile is 16 KiB, so a grid of 256 workgroups covers 4 MiB in one
pass. That is why the TP8 xGMI ladders run block 128 only up to 4 MiB: past
it the workgroups take a second tile, and the build is about 40 % slower than
block 256.

A mesh rung of a width's ladder can also set `tile_atoms` with its `block`
(`FusedTwoShotRung.tile_atoms`). That picks the **lane-split** build
(`make_quick_allreduce_mesh_kernel(tile_atoms=A)`):

* A tile is `A` atoms of `block` threads. A token row is `A` atoms of
  `T = hidden / (8 A)` consecutive threads.
* Each rank owns `block / world_size` lanes of every atom, rather than whole
  atoms. On the wire, a rank's share is one packet of `A * block /
  world_size` lanes, padded to the 64 B sector grid.

The block no longer follows the width, and nothing is padded. Every multiple
of 1024 up to 8192 builds at blocks 128, 256 and 512, including 5120, whose
only atom-split block is 640. The loader checks the geometry at the width
(`allreduce_policy.lane_split_geometry`). An MXFP4 build of a lane-split rung
uses the width's own atom-split geometry.

Both ownerships run the same kernel body. Unit (atom `a`, thread `i`) of a tile
maps to (owner rank, virtual lane `v` of the owner's packet). The owner reduces
`v` on thread `v % block`, in round `v // block`:

* **Atom split**: owner `a // rank_atoms`, `v = (a % rank_atoms) * block + i`.
  The reducing thread holds the unit, so its own share stays in registers.
* **Lane split**: owner `i // w`, `v = a * w + i % w`. Its own share passes
  through an LDS area, one slot per sub-tile.

A rank's chunk is one packet of `rank_atoms * block` or `tile_atoms * w` lanes
(`codecs_for_virtual_block`). The all-gather packet is staged once and pushed
to every peer. So the lane split takes everything the atom split does: either
handshake, any super-tile, every codec and knob, and the low-latency build. A
lane-split low-latency rung may be any block; an atom-split one is 256
threads.

A split row (one token row over several workgroups, from a `split` rung of
the one-shot ladder) joins its sum of squares through HBM:

* Each wave of each slice stores its fp32 partial, tagged with an epoch, to
  its own slot (one cache line per slot, so writers do not contend).
* Each wave waits for all slots of the row, then sums them in writer order.
  The order is fixed, so all ranks get the same bits.
* The unsplit build sums its waves in the same order. With one atom per
  thread, a split row's `out` is therefore bit-identical to the unsplit
  build's, NaN and Inf included
  (`test_one_shot_allreduce_rmsnorm_split_exchange`). With more atoms per
  thread the waves hold different elements, and `out` can differ in the last
  ulp.
* A row has at most 64 writers (one per lane of the polling wave). This limits
  hidden to 32k at `atoms=1` and 64k at `atoms=2`. A wider row runs unsplit.

`CudaCommunicator.fused_allreduce_rmsnorm` uses the fused kernels with the
same split as the plain all-reduce:

* `QuickAllReduce` owns the quantized mesh and ring. It builds them only when
  `AITER_QUICK_REDUCE_QUANTIZATION=INT4`.
* `CustomAllreduce` owns the exact one-shot. It builds it in every regime.

The communicator tries `QuickAllReduce` first, then `CustomAllreduce`, and
both before the other fused kernels. If neither FlyDSL backend takes the call,
the communicator uses the HIP quick-reduce fused kernel, the
`CustomAllreduce` fused kernel, or an all-reduce and a separate RMSNorm.

The fused path has its own policy tables in `allreduce_policy.py`:
`FUSED_FAMILY_POLICIES` for the windows, and `FUSED_ONESHOT_LADDER`,
`FUSED_MESH_ST_LADDER`, `FUSED_RING_ST_LADDER` and `FUSED_QR_ROW_ATOMS` for the
configurations. Above the one-shot window, the exact path declines. A window
may have no upper limit, as the one-shot's does on gfx950/PCIe. With
quantization on, a payload in the mesh or the ring window runs quantized. Any
other payload runs on the exact one-shot, because the quantized backend has no
one-shot engine and declines it.

The configuration ladders are read from
`aiter/ops/flydsl/configs/comm/fused_allreduce_ladders.json` when
`allreduce_policy.py` is imported. `AITER_FLY_AR_FUSED_LADDERS=<file>`
names another file. Each platform has a default ladder per family and may have
a ladder of its own for a hidden size. A width without its own ladder runs the
default, and the default one-shot ladder never splits a row. Every rank must
read the same ladders, or the fused path declines.

### Pull: exact Gemma all-reduce + RMSNorm on registered graph inputs

`FlyQuickAllReduceRMSNorm(algorithm="pull")` is the third entry of
`ALGORITHMS`, and it keeps the one host interface (`allreduce_rmsnorm`,
`gemma_norm=True`). It is fused-only and it does not quantize: its codec is
the identity, named `bf16`, and it is the only value `rs_codec` and `ag_codec`
take. The engine hands the call to `PullAllReduceRMSNorm`, which has no
inbox, ladder or super-tile.

* Each rank reads the peers' inputs in place. `capture()` (entered by
  `CustomAllreduce.capture()` and so by `graph_capture()`) gives every captured
  call a row of an address table, and exchanges the IPC handles of the inputs
  when the capture ends. A call outside a registered capture is declined, and
  the next backend serves it.
* The reducer of a row sums the four partials in fp32 in the order of AITER's
  two-stage all-reduce (the chunk owner first, denormals flushed, one bf16
  rounding), publishes it, and the three other ranks pull it. The norm follows
  `gemma_add_rmsnorm`: Triton's `tl.sum` order and `y = s * rstd * (1 + w)`.
  `residual_out` therefore equals the two-stage kernel's, except a rare fp32
  summation-order difference; `out` differs from an fp32 reference by at most
  one bf16 ulp, at rounding ties.
* Where it runs is table data like the other families': the `pull` window of
  the fused policy row (`FUSED_FAMILY_POLICIES`, payload bytes; gfx950 / xGMI /
  TP4: 1-1024 rows of 6144 bf16, moved with
  `AITER_FLY_AR_FUSED_PULL_{MIN,MAX}_BYTES`) and the `pull` ladder of the width
  in `configs/comm/fused_allreduce_ladders.json` (one rung per kernel,
  `min_bytes` in ascending order, no default ladder: only a width with an entry
  is served). For hidden 6144 at TP4 on gfx950 the rungs are 1-11 rows one-shot
  with read acks, 12-256 one row per workgroup (wave hand-offs from 37 to 96),
  257-512 streamed with the weight hoisted (2 rows per workgroup), 513-1024
  streamed at 4 rows per workgroup. The one-row kernels hang above about 640
  rows (every workgroup has to be resident), so the engine refuses a ladder
  that reaches them there (`PULL_KERNEL_MAX_ROWS`). The measurements behind the
  rungs are in `docs/flydsl_pull_ar_m31.md`
  (`op_tests/multigpu_tests/bench_fused_ar_rms_gemma.py` reproduces them).
* `CustomAllreduce` builds it when `AITER_FLY_AR=1`, and
  `CudaCommunicator.fused_allreduce_rmsnorm` tries it first for `gemma_norm`
  calls. `AITER_FLY_AR_PULL=0` switches it off and `=1` builds it without the
  rest of the FlyDSL all-reduce: a kill switch, not a route. The ranks vote on
  a digest of the window and the ladders before building, so ranks that
  resolved different ones decline together. Every rank must set these alike.
* `AITER_AR_ROUTE_TRACE=1` (or a path prefix) counts which backend served
  each fused all-reduce call, by rows and width: graph captures count once per
  recorded call site, eager calls every call.

The fused path declines a call if:

* a tensor is not bf16, not contiguous, or not 16-byte aligned,
* the caller asks for gemma norm or a padded output (the quick-reduce
  classes themselves accept `gemma_norm`; the dispatcher routes it only to the pull schedule above),
* no build exists for the hidden size. One workgroup covers one row, so only
  some widths are supported, some of them with padding.

### Hidden sizes and graph capture

The fused wire layout depends on the hidden size, so the engines are built for
each hidden size. A build allocates an IPC inbox and exchanges handles, which
is not possible inside a HIP graph capture. Build a width before capture in one
of these ways:

1. Set `AITER_FLY_AR_FUSED_HIDDENS`. The engines build the widths at startup.
2. Call `FlyDSLAllReduceRMSNorm.prime(hidden)` on every rank.
3. Make one call at that width before capture. A warmup pass does this.

If a width is not built when a capture starts, the fused path declines it
during the capture and logs a warning. The capture then records the unfused
path. This is slower but correct.

Step 3 compiles every rung that the family's payload window can select, not only
the rung of the call itself. A capture at another payload size then finds every
binary ready.

Each of the three ways is a collective. It builds the engines, compiles and
loads the binaries, and then ranks agree on success. In step 3, 
`should_fly_fused_ar_rms` does this, before the dispatcher commits to
the fused path.

* Every rank must call `should_fly_fused_ar_rms` in the same order, with the
  same shape, dtype and contiguity, so that it gives the same answer on every
  rank.
* If the compile or the module load fails on any rank, every rank marks the
  width failed, and `should_fly_fused_ar_rms` declines it on every rank from
  then on. The dispatcher then serves the call with its next backend.

#### Memory per width

Each (family, hidden size) builds one engine for each distinct config in its
ladder. The mesh and the ring always also build the ST=1 engine, their fallback 
for payloads with fewer tiles than the super-tile. Callers that use 
`allreduce_rmsnorm_mxfp4` directly get a second set of engines for the MXFP4
variant.

Each engine owns its own IPC inbox and state, and nothing is freed until the
backend closes. Memory therefore grows with the number of distinct widths a
process uses. The `inbox_bytes` property of the backend and of each engine
reports it. Measured on MI350P (PCIe), per GPU and per width:

| TP | exact one-shot | quantized (mesh and ring) |
|---|--:|--:|
| 2 | 6 to 12 MiB | 2 to 8 MiB |
| 4 | 21 to 42 MiB | 47 to 166 MiB |
| 8 | 30 to 60 MiB | 10 to 20 MiB |

The ranges cover hidden sizes 4096, 7168 and 8192. The quantized TP4 number at
7168 is the largest.

`AITER_FLY_AR_FUSED_HIDDENS` does not limit the widths. It only builds the
listed widths at startup. Any other supported width is still built on its first
call outside a graph capture, and declined during a capture.


## Environment variables

### Enable the FlyDSL kernels

| Variable | Values | Effect |
|---|---|---|
| `AITER_FLY_AR` | `1`, or not set | `1` enables the FlyDSL kernels. All other values, and no value, disable them. |

The code reads `AITER_FLY_AR` when it creates `CustomAllreduce` and
`QuickAllReduce`. A change after this time has no effect.

`AITER_FLY_AR=1` does not enable a kernel on an unsupported system. The
kernels need gfx942 or gfx950, a world size of 2, 4 or 8, and the `flydsl`
package. These limits, and the values each kernel can build, are in the
"Limits" section of `aiter/ops/flydsl/allreduce_policy.py`.

### Set the interconnect type

| Variable | Values | Effect |
|---|---|---|
| `AITER_FLY_AR_LINK` | `xgmi`, `pcie`, or not set | The interconnect between the GPUs of the node. |

The interconnect selects the policy row, the tuning ladders and the inbox
memory. An MI350X (xGMI) and an MI350P (PCIe) both report `gfx950`, so the
arch does not tell them apart.

* If the variable is set, the code uses it as a backup for reading the KFD topology.
* If it is not set, the code reads the link types from
  `/sys/class/kfd/kfd/topology/nodes`. One xGMI link anywhere on the host makes
  the host xGMI.

### Change the payload-size windows

These variables replace the bounds of the windows in `FAMILY_POLICIES`. Each
value is a number of bytes. A minimum is included in the window, and a maximum
is not.

| Variable | Effect |
|---|---|
| `AITER_FLY_AR_ONESHOT_MIN_BYTES` | The minimum of the one-shot window. |
| `AITER_FLY_AR_ONESHOT_MAX_BYTES` | The maximum of the one-shot window. |
| `AITER_FLY_AR_MESH_MIN_BYTES` | The minimum of the mesh window. |
| `AITER_FLY_AR_MESH_MAX_BYTES` | The maximum of the mesh window. |
| `AITER_FLY_AR_RING_MIN_BYTES` | The minimum of the ring window. |
| `AITER_FLY_AR_RING_MAX_BYTES` | The maximum of the ring window. |
| `AITER_FLY_AR_HIER_MIN_BYTES` | The minimum of the hierarchical window. |
| `AITER_FLY_AR_HIER_MAX_BYTES` | The maximum of the hierarchical window. |

* If a variable is not set, is empty, or is `-1`, the code uses the value from
  the table.
* On a host that splits into groups and runs `hier`, the mesh window ends at
  the start of the `hier` window, whatever the `MESH_MAX` variable says.
* `none` or `inf` sets no upper limit. Only the `MAX` variables accept it.
* A maximum of `0` disables the algorithm. A minimum that is equal to the
  maximum also disables it.
* A variable cannot enable an algorithm that has no window in the table.
* If a value is not valid, the code logs a warning and uses the value from the
  table.
* If the mesh and the ring windows overlap after the change, the code logs a
  warning and does not use the FlyDSL kernels.

The windows are independent. The one-shot window can overlap the mesh and the
ring windows, because with quantization on the mesh and the ring take their
payloads first. To move the boundary between the one-shot and the mesh with
quantization on, set `AITER_FLY_AR_MESH_MIN_BYTES`. To change the payloads that
the one-shot serves without quantization, set `AITER_FLY_AR_ONESHOT_MAX_BYTES`.

### Set the socket groups

| Variable | Values | Effect |
|---|---|---|
| `AITER_FLY_AR_GROUPS` | e.g. `0,1,2,3;4,5,6,7`, or not set | The groups of ranks the hierarchical kernel uses, instead of the ones the KFD topology gives. |

Every rank must be in exactly one group. Rank 0's value is the one used. With
two groups, the hierarchical kernel can also run on a host that does not split,
which the tests use.

### Fused all-reduce + RMSNorm

With `AITER_FLY_AR=1`, `CudaCommunicator.fused_allreduce_rmsnorm` tries the
FlyDSL fused path before the HIP kernels. A call that FlyDSL serves is not
subject to `AITER_AR_1STAGE`, `AITER_AR_1STAGE_MAX_KB` or `prefill_support`; the
fused windows below decide. Calls it declines take the existing dispatch,
overrides included.

| Variable | Effect |
|---|---|
| `AITER_FLY_AR_FUSED_HIDDENS` | Comma-separated hidden sizes to build at startup, for example `4096,7168`. It does not limit the widths: other supported widths are still built on first use outside a graph capture. |
| `AITER_FLY_AR_FUSED_LADDERS` | Path to a ladder file to read instead of `aiter/ops/flydsl/configs/comm/fused_allreduce_ladders.json`. Read once at import; a malformed file raises `ValueError` naming the bad entry. Set it to the same file on every rank, or the fused path declines. |
| `AITER_FLY_AR_FUSED_ONESHOT_MIN_BYTES` | The minimum of the fused one-shot window. |
| `AITER_FLY_AR_FUSED_ONESHOT_MAX_BYTES` | The maximum of the fused one-shot window. |
| `AITER_FLY_AR_FUSED_MESH_MIN_BYTES` | The minimum of the fused mesh window. |
| `AITER_FLY_AR_FUSED_MESH_MAX_BYTES` | The maximum of the fused mesh window. |
| `AITER_FLY_AR_FUSED_RING_MIN_BYTES` | The minimum of the fused ring window. |
| `AITER_FLY_AR_FUSED_RING_MAX_BYTES` | The maximum of the fused ring window. |

The window variables follow the rules of the plain ones above, but they change
`FUSED_FAMILY_POLICIES`. The plain and the fused variables are independent.
The `AITER_CUSTOM_AR_*` limits do not apply to the fused one-shot.

### Related aiter variables

These variables are not new, but they change where the FlyDSL kernels run.

| Variable | Effect on the FlyDSL kernels |
|---|---|
| `AITER_QUICK_REDUCE_QUANTIZATION` | Set to `INT4` to use the mesh and the ring, plain and fused. With other values, `QuickAllReduce` does not use them. |
| `AITER_CUSTOM_AR_MIN_SIZE` | `CustomAllreduce` uses the plain one-shot only for payloads larger than this value. |
| `AITER_CUSTOM_AR_MAX_SIZE` | `CustomAllreduce` uses the plain one-shot only for payloads up to this value. With `0`, the plain one-shot is not used. |

If the `AITER_CUSTOM_AR_*` window and the one-shot window do not overlap,
`CustomAllreduce` does not build the plain one-shot.

## Tests and benchmarks

The multi-GPU tests check and time the kernels. The `--scenario` option selects
what a test does:

- `verify` is the default. It checks correctness and times the FlyDSL kernels.
- `bench` compares the FlyDSL kernels with the stock kernels on the same
  payloads.

| Test | FlyDSL kernels | Stock kernels in `bench` |
|---|---|---|
| `op_tests/multigpu_tests/test_flydsl_one_shot_allreduce.py` | One-shot | `cdr` and `cdr_naive`, the `CustomAllreduce` kernels with `use_new` on and off, and `rccl` |
| `op_tests/multigpu_tests/test_flydsl_quick_allreduce.py` | Mesh and ring | `hip`, the HIP `QuickAllReduce` kernel at the INT4 regime |
| `op_tests/multigpu_tests/test_flydsl_two_shot_exact_allreduce.py` | Exact two-shot (also `--scenario stress`) | `cdr`, and the FlyDSL one-shot |
| `op_tests/multigpu_tests/test_flydsl_allreduce_sconv.py` | One-shot and exact two-shot fused with the short convolution (also `--scenario stress`) | `cdr` and the FlyDSL one-shot, unfused |

A test fails if the arch is not supported, or if a world size that you name
with `--tp` needs more GPUs than the node has. By default a test runs one world
size, the largest that fits (8 on gfx9, 4 on gfx1250), and bf16: that is the run
CI makes. `--full` sweeps every supported world size instead, skips the ones that
do not fit, and fails if none of them does.

`--operation ar_rmsnorm` selects the fused kernels. Without it, `verify`
runs the plain and the fused kernels, and `bench` runs the plain ones.

The `verify` scenario drives the engines directly with `AITER_FLY_AR=0`. It
also has production-dispatch checks, which drive payloads across the window
boundaries through `CudaCommunicator.all_reduce` and
`CudaCommunicator.fused_allreduce_rmsnorm`. They verify that the expected
backends are built, that dispatch routes each payload to the expected backend,
and that the result is correct. The fused check runs with
`AITER_QUICK_REDUCE_QUANTIZATION` at `NONE` and at `INT4`.

```bash
python3 op_tests/multigpu_tests/test_flydsl_one_shot_allreduce.py --scenario bench --tp 4
python3 op_tests/multigpu_tests/test_flydsl_quick_allreduce.py --scenario bench \
    --tp 4 --report /tmp/quick_allreduce.md
```

The one-shot bench has two comparisons:

- `flydsl vs prod` compares with the kernel that production runs when the
  FlyDSL path is off.
- `flydsl vs best` compares with the fastest stock kernel.

The `variant` columns show which kernel each candidate ran. For `cdr` this is
`ll`, `ll128_<block>`, `1stage` or `2stage`. The quick all-reduce bench
compares each schedule with `hip`. A ratio above 1.0 means that the FlyDSL
kernel is faster.

All candidates are timed with the same method, on the same input, in the same
process. Each candidate is a CUDA graph of 10 back-to-back calls. The test
times the replays in rounds and rotates the order of the candidates in each
round. `op_tests/multigpu_tests/flydsl_allreduce_bench.py` describes the method
and how it prevents bias in the comparison.

## Notes

### The JIT cache follows changes in shared modules

FlyDSL 0.5.0 and later key the JIT cache on the traced kernel IR. A change to a
helper in another module, for example `transport.py`,
`quick_allreduce_codec.py`, `quick_allreduce_lamport.py` or the epilogue modules (`*_epilogue.py`,
`*_rmsnorm.py`), changes the IR of every kernel that uses it, so FlyDSL
compiles a new binary.

### Each rank compiles its own binary

The rank is a compile-time value in all three kernels, so each process
compiles a different binary. The JIT symbol name contains an `_r<n>_` field
for the rank. With a compile-time rank, a kernel can keep the part of the data
for its own rank in registers. That part does not go through the inbox.

### Engine construction is a collective operation

A host class builds one engine for each different config in its ladder. Each
engine exchanges IPC handles with all ranks. All ranks must build the same
engines in the same order. If they do not, the processes deadlock.

Each rank works out what to build on its own, from its environment
(`AITER_FLY_AR*`, `AITER_CUSTOM_AR_{MIN,MAX}_SIZE`,
`AITER_QUICK_REDUCE_QUANTIZATION`), its arch and its link, so ranks can
disagree. Before any engine is built, every rank votes over the CPU group on
what it would build: `CustomAllreduce` gathers each rank's plan for the
one-shot (`all_ranks_agree_on_plan`), and the backends in `flydsl_backends.py`
compare a digest of the policy, arch, link and FlyDSL version
(`vote_on_digest`). They build only if every rank agrees, otherwise FlyDSL
collectives are off on every rank. The vote runs even when FlyDSL is off or
declines on that rank, because a rank that skipped it would leave its peers
waiting.

### The mesh, the ring and hier are persistent kernels

All workgroups of a persistent kernel must be on the GPU at the same time.
If the grid is too large, the kernel deadlocks. The grid is fixed before the
kernel is compiled, because it sizes the inbox, so the host first estimates
it: `clamp_grid_cap` (`comm_collectives_host_shared.py`) limits the grid with
occupancy values measured on the mesh, and the host then uses the minimum grid
of all ranks. Before the first launch the host asks HIP whether the compiled
kernel fits that grid. If it does not, the host compiles it again under a
`waves_per_eu` floor for the grid, or raises if that does not fit either
(`FlyQuickAllReduce._load_checked`). A grid that is too small is always safe,
because each block then does more tiles.

### Change `acquire` and `recv` together

A workgroup-scope acquire does not invalidate a cache. It is safe only if the
payload loads go past L1 and L2 (`sc0 sc1`).
