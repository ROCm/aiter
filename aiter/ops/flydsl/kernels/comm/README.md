# FlyDSL all-reduce kernels

This directory contains the FlyDSL all-reduce kernels for gfx942 and gfx950.
The kernels support bf16 payloads and world sizes (TP) of 2, 4 and 8 in one
node.

## Files

| File | Contents |
|---|---|
| `one_shot_allreduce.py` | The exact one-shot kernel. |
| `quick_allreduce_mesh.py` | The quantized two-shot **mesh** kernel. |
| `quick_allreduce_ring.py` | The quantized two-shot **ring** kernel. |
| `quick_allreduce_codec.py` | The INT4, INT5, INT6 and FP16 wire codecs. The mesh and the ring use them. |
| `allreduce_shared.py` | Tile geometry, the inbox cache policy, and the peer store and load primitives. All three kernels use them. |

The host classes are in `aiter/ops/flydsl/`:

| File | Contents |
|---|---|
| `one_shot_allreduce.py` | `OneShotAllReduce`, the host class for the one-shot kernel. |
| `quick_allreduce.py` | `FlyQuickAllReduce`, the host class for the mesh and the ring. |
| `allreduce_policy.py` | The limits, the payload-size boundaries between the three kernels, the payload window of the INT4 sequence-parallel collectives, and the tuning ladders. |
| `allreduce_host_shared.py` | IPC inbox setup, link detection and other host helpers. |

## Kernels

`N` is the world size. `S` is the payload size in bytes.

| Kernel | Hops | Wire bytes for each rank | Accuracy | Use |
|---|---|---|---|---|
| One-shot | 1 | `(N-1)*S` | Exact: fp32 accumulate, one bf16 rounding | Small payloads (decode) |
| Mesh | 2 | `2(N-1)/N*S` | INT4, INT5, INT6 or FP16 on the wire | Medium and large payloads |
| Ring | `2(N-1)` | `2(N-1)/N*S` | INT4, INT6 or FP16 on the wire, per lap | Large payloads, mostly on PCIe |

### One-shot

Each rank pushes its full payload into the inbox of each peer. Each rank then
reduces the `N` copies. The kernel has no flags. An inbox slot holds a NaN
sentinel until the data of a peer arrives. The reader polls its slot until no
16-bit word is the sentinel.

### Mesh

The mesh is a two-shot all-reduce: a reduce-scatter lap, then an all-gather
lap. In each lap, each rank pushes to all `N-1` peers. Both laps use the same
wire format. The default is INT4 with one E5M2 scale for each group of 16
values. INT5 and INT6 use the same scale and add more bits for each value. FP16
sends the values without quantization and is used in testing.

The mesh also runs one lap on its own, for sequence parallelism.
`FlyQuickAllReduce.reduce_scatter(inp, out)` leaves each rank a contiguous
block of rows of the sum, and `all_gather(inp, out)` concatenates the ranks'
blocks. Both use INT4, `super_tile=1`, the 32 KiB tile (the payload is a whole
number of tiles) and the inbox and colors of the all-reduce's `super_tile=1`
engine. The reduce-scatter
quantizes a rank's own partial too, which the all-reduce does not, so a row's
value does not depend on which rank owns it. They are validated on the
`uncached` inbox only.

`compile_sp(full, shard)` is a collective preflight: every rank calls it, with
the same sizes, before CUDA graph capture. It loads both builds, checks that
every block of their grids fits the device at once (the kernels are persistent
and spin on their peers' flags), and agrees the call and the sizes across
the ranks. If a rank fails or differs, every rank raises, where a rank
that went on would poll its peers' flags forever. No launch is accepted until it
has passed; the first eager call runs it, and it cannot run under graph
capture. Later shapes must agree across ranks too. Launches and graph replays
on one communicator must run in one serialized device order. The single-phase
modes, and the all-reduce sizes that the ladder gives the same `super_tile=1`
engine, share that engine's colors and inbox slots, so calls on independent
streams need an event dependency; one order for all launches holds for every
ladder.

A sequence-parallel caller that also has an exact collective for the same layout
does not call these modes itself. `aiter/dist/device_communicators/sp_collectives.py`
chooses, by payload size:

- `aiter.dist.device_communicators.sp_collectives.create_sp_collectives(quick)`
  is the supported entry point. It is a collective (every rank calls it,
  outside graph capture). The ranks compare their windows first. It returns a
  `SequenceParallelCollectives`, or `None` if FlyDSL is unavailable, a rank has
  no window in `SP_INT4_WINDOWS`, the windows differ, or `compile_sp` fails, in
  which case every rank gets `None`.
- `reduce_scatter(inp)` and `all_gather(inp)` return a tensor when the bytes of
  the full tensor (the reduce-scatter input, the all-gather output) are inside
  the window, and `None` otherwise. They also return `None` for another dtype,
  a tensor that is not 2-D, or (reduce-scatter) a `T` that does not divide by
  the group size. So does a padded tensor of 4 GiB or more, or of more than
  twice the full tensor's bytes (`MAX_PADDING_RATIO`).
- `None` means the caller continues with its exact collective. The decision
  depends on the shape, dtype, window and platform only, so every rank decides
  alike.
- The router pads each rank's block with zero rows to a whole number of 32 KiB
  tiles (for hidden 2560: a multiple of 16, 8 or 4 rows at TP 2, 4 or 8),
  copies a misaligned or non-contiguous input, and returns the unpadded
  result. It zeroes only the padding rows. The window does not count the
  padding, so a block of a few rows is never served because its padding fills
  whole tiles.

`SP_INT4_WINDOWS` has one row: gfx950, xGMI, TP2, from 8 MiB up. There is no
environment override.

### Ring

The ring is also a two-shot all-reduce. The ranks make a cycle. In each step,
a rank pushes one contiguous run of data into the inbox of its successor only.
This is better on PCIe, where each GPU has one shared x16 uplink.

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

### Accuracy limits

The mesh and the ring do all arithmetic in packed fp16, for every wire format,
so large values saturate at 65504, and NaN and Inf become finite values. The
limits are in the "Limitations" section of the `quick_allreduce_codec.py`
docstring. `SCALE_CODEC_TAG` is part of every kernel's launch name: bump it
when the codec changes, or a warm FlyDSL cache keeps loading old binaries.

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

The cache policy for each mode is in `_INBOX_POLICY` in `allreduce_shared.py`.

## Dispatch

The FlyDSL kernels are not on by default. Set `AITER_FLY_AR=1` to use them.
Then `CustomAllreduce` uses the one-shot for small plain bf16 all-reduce
operations. `QuickAllReduce` uses the mesh and the ring when the INT4
quantization regime is set.

The communicator tries `QuickAllReduce` first, then `CustomAllreduce`. For
this reason, a payload goes to the mesh or the ring if it is in the mesh or
ring window. Other payloads go to `CustomAllreduce`, which uses the one-shot in
the one-shot window and `cross_device_reduce` or RCCL outside it.

`aiter/ops/flydsl/allreduce_policy.py` contains every tuned value, in two
levels:

1. Which algorithm runs a payload. `FAMILY_POLICIES` has one `FamilyPolicy`
   for each arch, link type and world size. A policy has one payload-size
   window for each algorithm (`AllReduceAlgorithm`): `oneshot`, `mesh` and
   `ring`. A window includes its minimum and excludes its maximum, and a
   maximum of `None` means no upper limit. A missing or empty window disables
   the algorithm. A payload that is in no window goes to `cross_device_reduce`
   or RCCL. `FamilyPolicy.select()` gives the algorithm for a payload size.

   The sequence-parallel INT4 collectives have their own table,
   `SP_INT4_WINDOWS`, with one `Window` for each arch, link type and world
   size (see the mesh section above).

   The mesh and the ring run only with the INT4 quantization regime, and their
   windows do not overlap. The one-shot is exact and runs in both modes. With quantization on, the mesh/ring takes those payloads first.
2. Which configuration of that algorithm runs. Each algorithm has a tuning
   ladder for each arch, link type and world size: `ONESHOT_LADDER`,
   `MESH_ST_LADDER` and `RING_ST_LADDER`. The fused add+RMSNorm has its own ladder,
   `MESH_NORM_LADDER`, because its epilogue wants a different grid than the
   plain all-reduce. A platform without a row there uses its `MESH_ST_LADDER`.
   Pass the row widths the fused call will use in the constructor's
   `rmsnorm_hidden`. The constructor then builds the fused engines and compiles
   and loads every fused binary of each width, so the first fused call can be
   inside a HIP graph capture. The RMSNorm epsilon is a launch argument, so it 
   does not select a binary.
   `compile_rmsnorm(hidden)` does the same after construction, on every rank.
   The fused epilogue reduces a row inside one workgroup, so a tile must hold
   whole rows. A row that never divides the default 8-atom tile, such as
   hidden 6144, runs on a 12-atom tile (`tile_atoms_for`). That tile splits
   only across TP 2 and 4, and its engines have their own IPC inbox.

## Environment variables

### Enable the FlyDSL kernels

| Variable | Values | Effect |
|---|---|---|
| `AITER_FLY_AR` | `1`, or not set | `1` enables the FlyDSL kernels. All other values, and no value, disable them. |

The code reads `AITER_FLY_AR` when it creates `CustomAllreduce` and
`QuickAllReduce`. A change after this time has no effect.

`AITER_FLY_AR=1` does not enable a kernel on an unsupported system. The
kernels need gfx942 or gfx950, a world size of 2, 4 or 8, and the `flydsl`
package. These limits are in the "Limits" section of
`aiter/ops/flydsl/allreduce_policy.py`.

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

* If a variable is not set, is empty, or is `-1`, the code uses the value from
  the table.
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

### Related aiter variables

These variables are not new, but they change where the FlyDSL kernels run.

| Variable | Effect on the FlyDSL kernels |
|---|---|
| `AITER_QUICK_REDUCE_QUANTIZATION` | Set to `INT4` to use the mesh and the ring. With other values, `QuickAllReduce` does not use them. |
| `AITER_CUSTOM_AR_MIN_SIZE` | `CustomAllreduce` uses the one-shot only for payloads larger than this value. |
| `AITER_CUSTOM_AR_MAX_SIZE` | `CustomAllreduce` uses the one-shot only for payloads up to this value. With `0`, the one-shot is not used. |

If the `AITER_CUSTOM_AR_*` window and the one-shot window do not overlap,
`CustomAllreduce` does not build the one-shot.

### Development variables

| Variable | Effect |
|---|---|
| `FLYDSL_EXTRA_SOURCE_DIRS` | Adds directories to the FlyDSL JIT cache key. Refer to [The JIT cache does not see changes in shared modules](#the-jit-cache-does-not-see-changes-in-shared-modules). |

## Tests and benchmarks

Two multi-GPU tests check and time the all-reduce kernels. The `--scenario`
option selects what a test does:

- `verify` is the default. It checks correctness and times the FlyDSL kernels.
- `bench` compares the FlyDSL kernels with the stock kernels on the same
  payloads.

| Test | FlyDSL kernels | Stock kernels in `bench` |
|---|---|---|
| `op_tests/multigpu_tests/test_flydsl_one_shot_allreduce.py` | One-shot | `cdr` and `cdr_naive`, the `CustomAllreduce` kernels with `use_new` on and off, and `rccl` |
| `op_tests/multigpu_tests/test_flydsl_quick_allreduce.py` | Mesh and ring | `hip`, the HIP `QuickAllReduce` kernel at the INT4 regime |

`op_tests/multigpu_tests/test_flydsl_quick_reduce_scatter_all_gather.py` checks
and times `reduce_scatter` and `all_gather`. It takes `--tp` and `-s` but no
`--scenario`.

`op_tests/multigpu_tests/test_flydsl_sp_collectives.py` checks the router on 2
GPUs (the factory and the platform window, payloads below the window, CUDA graph
replay) and on 4 (a router built over an engine, with a window that admits every
size): accuracy against the exact result, bit identity with the engine on an
input padded by the test, and zero padding rows. It then times the router, the
engine on an input padded by the test and RCCL on those shapes, and prints a
markdown summary. It takes `--tp`.
`tests/test_sp_collectives.py` checks the routing and padding rules on the CPU.

A test fails if the arch is not supported, or if a world size that you name
with `--tp` needs more GPUs than the node has. The default sweep skips the world
sizes that do not fit, and fails if none of them does; name a size that fits with
`--tp` instead.

The `verify` scenario drives the engines directly with `AITER_FLY_AR=0`, but it
also includes a production-dispatch check. That check drives payloads across the policy
window boundaries through `CudaCommunicator.all_reduce`. It verifies that
`_init_fly_backend` / `_init_fly_oneshot` built the slot, that dispatch routes
the in-window payloads to FlyDSL, and that the result is correct.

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

### The JIT cache does not see changes in shared modules

The FlyDSL JIT cache key includes the source of the kernel function. It does
not include helper functions from other modules, for example
`allreduce_shared.py` or `quick_allreduce_codec.py`. If you change a helper,
FlyDSL can run an old binary from the cache.

To prevent this, set this variable at the repository root before you run a
test:

```bash
export FLYDSL_EXTRA_SOURCE_DIRS=$PWD/aiter/ops/flydsl/kernels
```

FlyDSL then includes all the `.py` files in this directory tree in the cache
key. The tree includes `kernels_common.py`, which the codec also uses.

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
disagree. Before any engine is built, `CustomAllreduce` and `QuickAllReduce`
gather every rank's plan over the CPU group
(`flydsl_utils.all_ranks_agree_on_plan`). They build only if all plans match,
otherwise FlyDSL collectives are off on every rank. The vote runs even when 
FlyDSL is off, because a rank that skipped it would leave its peers waiting.

### The mesh and the ring are persistent kernels

All workgroups of a persistent kernel must be on the GPU at the same time.
If the grid is too large, the kernel deadlocks. `clamp_grid_cap` limits the
grid with measured occupancy values. The host then uses the minimum grid of
all ranks. A grid that is too small is always safe, because each block then
does more tiles.

### Change `acquire` and `recv` together

A workgroup-scope acquire does not invalidate a cache. It is safe only if the
payload loads go past L1 and L2 (`sc0 sc1`).
