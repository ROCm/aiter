# FlyDSL AOT cache: skipping the per-process trace

This page covers three things:

- Why FlyDSL 0.5.0 kernels are slow on first call in every new process.
- The general ways to deal with it, and why aiter picks an exported-object
  cache.
- The design of aiter's `aiter/ops/flydsl/aot_cache.py`, with the preshuffle
  GEMM as the first user.

## 1. The problem

FlyDSL 0.5.0 identifies a compiled artifact by the traced MLIR IR. To look up
its disk cache, it first runs the Python kernel to produce that IR. The
artifact cache saves the MLIR→ISA lowering, but not the trace. The comment at
`flydsl/compiler/jit_function.py:1199` says so: *"Every ordinary JIT/compile
request traces before ANY artifact hit"*.

The result is that every new process pays the full trace once for every
specialization it uses: each GEMM tile config, each MoE stage and each
`(N, K)`. Measured costs:

| kernel | trace on a warm FlyDSL disk cache |
|---|---|
| preshuffle GEMM (`kernels/preshuffle_gemm.py`) | 70–320 ms per config |
| MoE / attention kernels | 1–4 s per config |

A serving process that loads a tuned CSV with hundreds of configs therefore
spends minutes tracing at startup, or stalls on the first request that hits
each config.

## 2. Design options

### 2.1 Warm up at startup

Enumerate the configs a process will use (for a GEMM, one per unique tile
config of the tuned table: `M` is a runtime `Int32`, so it costs no compile),
compile them in parallel worker processes into FlyDSL's disk cache, then
trace each config once more in the main process to get a handle.

This moves the cost to startup and parallelizes the lowering, but it **does
not remove the trace**: every process still traces every config, because
FlyDSL 0.5.0 has no other way to produce a handle.

### 2.2 aiter today: build-time replay

`aiter/aot/flydsl/` already replays the tuned CSVs through the public op
entry points at build time. `dry_run.py` runs them under `FakeTensorMode`
with `COMPILE_ONLY=1` in parallel workers, which fills FlyDSL's disk cache.
This is the warm-up of §2.1 done at `setup.py` time, so it has the same
limit: each process still traces every config on first use.

### 2.3 Exported-object cache

Export each compiled specialization as a host object (`export_to_c`) under
a key the wrapper builds from its constexprs, and load the object on a later
hit (`flyc.load_module`) without tracing. The open questions are how to key
an entry and how to invalidate it when a kernel source changes:

- hashing a whole kernel directory into the cache directory is safe but
  invalidates every kernel on any edit;
- recording the files a trace runs needs no list, but what a trace runs
  depends on what the process ran before (a memoized factory, a module
  already imported), so the recorded set is not reliable;
- a list of source files declared per cache (§4.2), as FlashInfer's
  `gen_jit_spec(name, sources)` has, is per kernel family and explicit. A
  file missing from the list is checked for instead of detected at run time.

### 2.4 Comparison

| | removes trace on reload | needs FlyDSL internals | invalidation |
|---|---|---|---|
| startup warm-up | no (moves it to startup) | no | FlyDSL's own IR key |
| aiter AOT `dry_run` | no | no | FlyDSL's own IR key |
| this design | **yes** | no | toolchain/env dir + **sources declared per cache** + key |
| a cache of FlyDSL handles keyed by private state | yes | **yes** (rejected) | fragile |

## 3. FlyDSL building blocks

| API | use |
|---|---|
| `flyc.compile(exe, *args, compile_only=True)` | Compiles without launching and returns an exportable `CompiledFunction`, also under `COMPILE_ONLY=1` (where the call without `compile_only` returns `None`). The cache passes CPU placeholders, so FakeTensors work too. |
| `CompiledFunction.export_to_c(dir, file_name, function_prefix="")` | Writes `<file_name>.o` and `<file_name>.h`. `dir` must exist. Byte-for-byte deterministic for the same input. |
| `flydsl.compiler.protocol.cache_signature(jit_arg)` | Documented as "for keying user-managed caches of `flyc.compile` handles". For a torch tensor it gives `(TorchTensorJitArg, dtype, align, use_32bit_stride, shape=(-1,…), stride with the unit axis)`. |
| `flydsl.compiler.JitArgumentRegistry.get(type(v))` | Returns the JIT-argument constructor `flyc.compile` itself uses, for building `cache_signature`. |
| `flyc.load_module(path)` | Loads an `export_to_c` object in memory (no system linker), checks its schema and host triple, loads the GPU module on the current device (on another device at its first call there) and returns a `CompiledFunction` whose argument marshalling comes from the ABI in the object metadata. In FlyDSL since 0.5.1.dev1058 (aiter pins 0.5.1); with an older FlyDSL every key takes the JIT path. |

The object carries `SYM__metadata`, a JSON with the ABI slots, `arch`,
`backend`, `flydsl_version`, `host_triple` and `schema_version` (3). Each
tensor contributes two slots, a data pointer and a packed layout struct with
its dynamic shape and stride values; a scalar slot holds its value; the stream
slot holds a `hipStream_t`.

The APIs above are stable under FlyDSL's `docs/api_stability.md`
(including `flyc.load_module`). The cache also uses three FlyDSL
internals, which a FlyDSL release may move or rename without notice:

| internal | use |
|---|---|
| `flydsl.compiler.jit_argument.PointerJitArg` | Constructed with a null pointer as the placeholder of a pointer argument, so the compile-only export does not launch. |
| `flydsl.utils.env` (`env.compile.compile_only`) | Detects `COMPILE_ONLY`. |
| `fx.Stream._is_stream_param` | Recognizes a stream argument, whose placeholder is a null stream. |

Re-run `python3 -m pytest -q tests/test_flydsl_aot_cache.py` on every FlyDSL pin bump.

## 4. aiter design: `aiter/ops/flydsl/aot_cache.py`

The design is the exported-object cache of §2.3, built on the FlyDSL APIs
in §3.

Kernels opt in at their launcher factory (`aiter/ops/flydsl/aot_launch.py`,
§6); the op wrapper keeps calling `_run_compiled`, which hands a bound
launcher to the cache:

```
op wrapper ──► _run_compiled(launcher, *launcher_args)
                 │  launcher bound by aot_factory / bind_aot
                 ▼
               FlyDSLAotCache.launch(key, make_exe, *launcher_args)
                 │
                 ├─ memory hit (key) ───────────────────────► CompiledFunction(*args)
                 │
                 └─ digest = sha256(name, key, cache_signature of each runtime arg,
                    │                contents of the declared sources,
                    │                values of the declared variables)
                    dir    = $AITER_FLYDSL_AOT_CACHE_DIR/<fingerprint>/<name>/
                    │
                    ├─ some <digest>-<variant>.json that bakes the constexpr
                    │  values of this call, and its .o exists
                    │    ──► flyc.load_module(.o)   ~2-3 ms, no trace, make_exe not called
                    ├─ miss, launching ──► error log, trace on the JIT path;
                    │                      nothing is built or written
                    └─ miss under COMPILE_ONLY, i.e. a prebuild
                       (flock <digest>.lock, re-check)
                         check the declared sources for a forgotten kernel file
                         exe = make_exe()
                         flyc.compile(exe, *CPU placeholders, compile_only=True)
                         check that linked bitcode is declared
                         check that the sources still have the hashed contents
                         export_to_c into a temp dir
                         os.replace(.json), then os.replace(.o) last
```

**Who writes the cache.** A prebuild, a launch under `COMPILE_ONLY`
(what the replays in `aiter/aot/flydsl` run in their worker processes,
§4.4), builds every entry it requests. A process that launches kernels
builds the entry it misses too, under the same file lock, so the next
process loads it: a shape no tuned row reaches misses once, not in every
run. Python code is imported once, so a process that has run for a while
may trace code that is no longer what its files say (a `git pull` under a
running server), and its entry would be filed under the digest of the new
files. So a launch builds only if what the process imported has the
contents the entry is filed under, compared by content, never by file
times:

- `aiter/ops/flydsl/__init__.py` first installs `source_snapshot`, a meta
  path finder that hashes (sha256) each source as it is imported: those in
  a directory of declared sources, and any outside aiter and the installed
  libraries (about 5 ms per process). A module in a directory of
  declared aiter sources is also run from the very bytes hashed: its
  `.pyc` is used only if it is a checked-hash one of those bytes, and is
  rewritten as one otherwise, because Python picks a timestamp `.pyc` by
  the source's mtime and size, which a quick edit keeping the size leaves
  stale. Sources imported before the package (`chip_info`, a test file
  creating a cache) are hashed when it is installed, a moment later, and
  ran from the `.pyc` Python picked. It also records the environment, and
  each source imported again with other contents (a reload, or one file
  under two module names: other modules may still hold the first one's
  functions).
- A launch builds only if every declared source this process imported has
  the hash the entry's digest is made from; none of them was imported again with other contents; and every declared variable has the
  value it had when the snapshot was installed (kernels read many at
  import). The check runs again after the trace, which imports more. A forked worker
  inherits the record with its parent's modules.

A launch that may not build, a launch whose check fails only after its
trace or that finds a declared source edited on disk since the process
hashed it, a launch that cannot write the cache directory, and every launch
under `AITER_FLYDSL_AOT_RUNTIME_BUILD=0` (which `aiter/utility/base_tuner.py`
sets for the tuners: their candidates are not worth keeping) trace on the
JIT path, as before this cache (logged as described below), and FlyDSL's
own cache still saves the LLVM compile. A failed build, an undeclared
source among them, logs an error for its key and traces; each key tries its
own build. `verify` raises it, and so does a prebuild. A launch waits for
another process building the same entry, as a prebuild does. Every shape a
process meets adds an entry and a lock file: nothing deletes them, so clear
the directory if it grows too big.

**Warming an op up that no build prebuilds.** A build prebuilds nothing by
default: not the MegaMoE deployment profiles, nor the tuned MoE and GEMM
tables, unless it is asked to (below). The
planner, GDN, conv, FP8 attention, QKV front and unified attention replays
run at first use instead
(`aiter/ops/flydsl/aot_warm_up.py`). They are listed in
`aiter/aot/flydsl/sources.py` (`WARM_UP_MODULES`), each with the caches it
fills, the tuned table it replays and the archs of its job list. The first
launch of a process that finds no entry on disk for one of those caches
(`FlyDSLAotCache._warm_up`) runs the module's replay in a process of its own,
in the worker pool a build's replay uses,

```
python -m aiter.aot.flydsl.<module> --arch <gfx> [--csv <table>] --entries-only --cu-num <cu>
```

waits for it, and looks the entry up again; a key the replay does not cover
is built at its launch, as before. The serving process never enters
`COMPILE_ONLY`. On unless `AITER_FLYDSL_AOT_WARM_UP=0`.

- **What it builds.** The module's whole job list for this device, not only
  what the launch asked for: the rows of its tuned table for this GPU's arch
  and CU count (the table the runtime reads: the merged table of every model
  by default, or a model's own when `AITER_CONFIG_*` names it), or, for a
  module without a table, its own job list made for this device's CU count
  (`--cu-num`). The CU count names the fingerprint directory, so entries
  built for the largest device of an arch would not be found on a smaller
  one. `--entries-only` builds what a build's replay builds, but tells the
  sizes between two jobs apart by the AOT entries they request
  (`aot_cache.requested_entries`: the host code runs, nothing is traced) and
  does not trace a kernel that is built again.
- **Once.** A stamp under `<fingerprint>/warm_up/` (keyed by the table's
  contents, the aiter sources a replay runs (`aiter/ops`, `aiter/aot/flydsl`,
  `aiter/jit/utils`, and for the MoE lookups the modules of the package
  itself and `aiter/moev2`), the variables the AOT caches declare and the
  `AITER_*` variables those sources name, under which the host code may pick
  other kernels (`AITER_FLYDSL_STAGE2_FP8`, `AITER_MOEV2`, ...; not the
  switches of the caches and the warm-up, the tables' paths or logging))
  lets later processes skip it. Processes take one file lock per
  cache directory, so ranks that start together run one replay at a time,
  each with the worker budget of a build (`AITER_MAX_JOBS` bounds it), and a
  rank that waited finds the stamp. A rank waits for the lock no longer than
  a replay may take, then leaves its launches to build what they miss.
- **Failure.** A replay that fails or times out
  (`AITER_FLYDSL_AOT_WARM_UP_TIMEOUT`, 1800 s) logs a warning and leaves a
  `.failed` file beside the stamp. A process started
  `AITER_FLYDSL_AOT_WARM_UP_RETRY` seconds later (3600) runs it again, three
  times in all (a failure that repeats is a job's, not the host's); after
  that it is not run until the file is removed or the stamp's inputs change.
  Nothing raises into a launch.
- **The replay process** (`aot_warm_up_child.py`) is given this process's
  `sys.path`, so it imports the same aiter, FlyDSL and torch, and ends with
  this process from its start.
- **Not warmed up.** A process that may not build at a launch; one that
  cannot write the cache directory, which logs a warning naming the prebuild
  to run; a device whose CU count cannot be read; a module whose job list is
  for another arch (no replay is started).
- **Unified attention** has no AOT cache: it asks at its first launch, and
  its replay fills FlyDSL's own cache, where its stamp and lock are too
  (`<FlyDSL cache>/aiter_warm_up/`). AOT mode `0` does not turn it off;
  `FLYDSL_RUNTIME_ENABLE_CACHE=0`, which leaves nothing to keep, does.

A server that must not stall on a first request calls
`aiter.ops.flydsl.aot_warm_up.warm_up_all()` while it starts: it warms every
one of these modules up at once and returns what each came to.
`python -m aiter.ops.flydsl.aot_warm_up [module ...]` does the same from a
shell on the device, and exits non-zero unless every module has its entries.
`GPU_ARCHS=<gfx> python -m aiter.aot.flydsl.<module> --cu-num <cu>` prebuilds
one where there is no device, e.g. for a read-only image, whose processes
otherwise trace these ops on the JIT path; without `--cu-num` a module
without a table builds for the largest device of its arch only.

**Warming a call up: the call itself.** No build prebuilds the tuned GEMM
tables (a gfx950 replay of them is some 27,000 jobs, 15 minutes on 96
workers, and 790 MB of cache, most of it for shapes a deployment never
meets), the tuned MoE tables or the MegaMoE profiles, unless
`AITER_FLYDSL_AOT_PREBUILD_GEMM=1`, `AITER_FLYDSL_AOT_PREBUILD_MOE=1` or
`AITER_FLYDSL_AOT_PREBUILD_MEGA_MOE=1` asks for it (for an image whose cache
directory cannot be written at run time). Instead the entries that pick and
launch FlyDSL kernels replay the call their caller really makes
(`aiter/ops/flydsl/call_warm_up.py`). An entry is declared where it is
defined, by the decorator `@replayed_entry(name, tokens=..., ...)` on the
function (a class: `@replayed_instance`); `call_warm_up.entries()` lists
them:

- fused MoE: `aiter.fused_moe.fused_moe`, `_fused_moe_impl` (callers that
  enter below `fused_moe`: FHMoE, `fused_moe_prepare_stage2`, the comm-fused
  runtime), `fused_moe_router`, the moev2 `aiter.moev2.api.fused_moe` (what
  `MoeEngine`'s local plans run), and `MegaMoEV2` (its constructor);
- GEMM, each where its public spellings meet, beneath the routed custom op
  (whose fake would answer a replay in its place):
  `_gemm_a8w8_bpreshuffle_into` (`gemm_a8w8_bpreshuffle` and `_out`),
  `gemm_a8w8_bpreshuffle_splitk_deferred`, `_gemm_a8w8_blockscale_native`
  (`gemm_a8w8_blockscale`), `_gemm_a8w8_blockscale_bpreshuffle_native`,
  `gemm_a8w8_blockscale_abpreshuffle`, `gemm_a8w8_mxfp8_bpreshuffle`, the
  batched `_batched_gemm_a8w8_mxscale_bpreshuffle_impl` and its fused-quant
  form, `_gemm_a16w16` (`gemm_a16w16`, `gemm_a16w16_out`, `tgemm.mm`) and
  `gemm_a4w4`.

A warm-up of a *call signature* builds every entry a call with it can
launch at any token count, by replaying it in a process of its own, and
stamps it; later calls with that signature, in this process or another,
find their entries. Nothing is looked up in a table to guess what a caller
will pass: a caller's bias, pads, layout, scales, output buffer, expert
mask or wire are the call's own.

- **The signature** (`call_signature.py`) is every parameter of the entry,
  by name, defaults applied, but the token count M; and the device (arch,
  CU count, name) and the token bound of a replay. Every
  parameter is in it, so one added to an entry later is too. What a
  parameter's *value* may be is a closed set, each kind written as JSON and
  remade by its own code (no pickle, no reflection): None, bool, str, int,
  float (NaN equal to itself), an enum (by `module:qualname` and member), a
  torch dtype or device, a tuple, list or dict of these, and a tensor.
  Anything else (an object, a closure, a dataclass) makes the call one that
  is not replayed (logged once at INFO).
  A tensor is its shape (the token dimension blanked where the entry
  declares one: `tokens`, or `maybe_tokens` for a per-token or per-tensor
  activation scale), dtype, device type, layout (which dimensions are
  dense, the strides of the others), the alignment of its address up to 16
  bytes (host code takes another path, or refuses, by `data_ptr() % 16` and
  `% 4`), and the attributes of `call_signature.TENSOR_ATTRS` it carries
  (`is_shuffled`, `gate_up_interleave`, ...: the tags host code reads off a
  weight to pick kernels; a test scans the host code for a tag that is not
  listed). Left out, because no kernel is picked by them and they differ
  from call to call or rank to rank: data and addresses, `requires_grad`,
  the class a tensor is passed as, any other attribute a framework hangs on
  a tensor (vLLM's `weight_loader`).
  The token dimension of a `tokens` parameter may be M rounded up to a
  power of two (a scale padded to 32 or 256 rows, an activation padded by a
  row for an odd M: one call does not tell which, so 2, 32 and 256 are
  tried first; a later call the guess does not fit is not covered and is
  replayed as its own signature), and that of a `flat` one stands for all
  its dimensions but the last (`[..., K]` activations a GEMM flattens). A
  hook of the caller's is replaced by what the entry declares for it
  (`stand_ins`: `_stage2_override`, for which the replay launches the
  ordinary stage 2). An item a caller sets to a whole multiple of M is
  that multiple (`scaled`: `fused_moe_prepare_stage2(config_shape=(topk *
  M, 1))`, the config of the repeated input), so that one signature serves
  every M and the replay looks the config up for the multiple of each M;
  one that is no multiple of the captured M is a value of the signature.
  MegaMoE's `rank` and `device` are `normalize`d to 0
  and None: its kernels take the rank at launch, so one replay serves every
  rank.
- **A declaration is checked where it is made.** Every parameter name an
  entry declares (`tokens`, `flat`, `maybe_tokens`, `normalize`,
  `scaled`, `stand_ins`, `opaque_when_set`) must be a parameter of the decorated
  function, or the module does not import: a rename cannot leave M unread
  (and the call replayed at one token count). `MegaMoEV2`'s methods are not
  listed: every public method of the class, each alias of one, and
  `__call__`, run inside the instance's signature.
- **One call, one signature.** What a single call leaves open (an activation
  scale of as many rows as there are experts, at M = that many; rows padded
  to 32, at M = 32) makes two signatures of one caller. A call is settled
  when its signature is, or when the replay of a settled signature made that
  very call (`covers`: every tensor as that replay lays it out at this M),
  so such a caller is replayed once, or twice where its first call hid the
  padding.
- **When a signature is warmed up: before serving.** A server warms its
  calls up while it starts, and no request then waits for a replay:

  ```python
  from aiter.ops.flydsl import call_warm_up

  # The calls the model makes: any function above an entry, with tensors of
  # the model's shapes (their data and token count do not matter).
  outcomes = call_warm_up.warm_up_calls([
      (aiter.gemm_a8w8_bpreshuffle, (x, w, x_scale, w_scale), {"dtype": bf16}),
      (aiter.fused_moe, (), moe_kwargs),
      (MegaMoEV2, (), constructor_kwargs),   # an instance entry: its class
  ])
  # or, in a later run: every signature this cache directory's earlier
  # processes replayed (after an update that left their stamps stale)
  outcomes = call_warm_up.warm_up_recorded()
  ```

  `warm_up_calls` runs each function as far as its first entry and no
  further, so each entry call of a model is named on its own (a function
  that makes two is warmed up for the first) (the entry's wrapper hands the call over instead of making it:
  nothing launches, the tensors need no data), and replays the signatures
  that have no valid stamp in **one** process, which imports torch and
  aiter once. It returns `[(signature, outcome)]`.
  `aot_warm_up.warm_up_all()` does the same for the modules below.
- **Otherwise: at the first launch that misses.** The wrapper of an entry
  reads nothing of the call: it notes it for the thread (a frame: the entry
  and the arguments as they were passed), calls the entry and takes the
  frame down (0.1 to 0.2 us a call). Whether the call is warmed up is asked
  where a launch is about to build, and nowhere else: at a miss of the AOT
  cache and at a trace on the JIT path, through
  `call_warm_up.warm_up_launch`. That launch makes the signature of the
  call it is part of, replays it (once per process and signature), waits,
  and looks at the disk again. A call whose kernels are loaded in the
  process or on disk, and a call that launches no FlyDSL kernel at all
  (another backend's), never make a signature and never wait. The
  outermost entry call that warms up is the one replayed; one that does not
  (switched off, skipped) leaves the entry calls it makes theirs. A launch
  of another thread than the entry call's is part of no call.
- **Who waits for whom.** A launch that misses warms up *before* it takes
  its cache's lock (`FlyDSLAotCache._warm_up_miss`), so the cache's other
  keys launch while a replay runs. In a process, a signature has a lock of
  its own (`aot_warm_up.key_lock`): threads with the same signature share
  one replay, threads with different ones replay side by side. Across
  processes the lock is the stamp's (`<stamp>.lock`): ranks that start
  together with the same call run one replay and the others take its stamp;
  ranks (or threads) with different calls do not wait for each other. How
  many call replays of a cache directory run at once is bounded by slots
  (`aot_warm_up.replay_slot`): as many as fit, each with its workers (32,
  `AITER_FLYDSL_AOT_WARM_UP_JOBS`), in half of the CPUs.
  The first miss *waits* for its replay rather than launching on the JIT
  path while a replay runs behind it, for three reasons: the wait is what
  makes the next launches of the call builds-free (a launch that builds at
  the same time compiles the same kernels as the replay, in the serving
  process, under the GIL); "the call returned" then means "its signature is
  warmed up", which strict mode and tests can hold a process to; and a
  failure is known at that call, not later. A server that must not wait at
  a request warms up before it serves (above).
- **The replay** (`python -m aiter.aot.flydsl.call_replay --arch <gfx>
  --cu-num <cu> --entries-only --results <file> --spec <file> [...]`) loads
  each signature (a JSON file beside its stamp), imports the module that
  declares its entry, and calls the function the entry's wrapper wraps,
  under `dry_run` on FakeTensors remade from it; it answers each signature
  in the results file as it ends. A call entry is replayed at every M the
  runtime may tell apart: 0 to 16, each power of two and its neighbours up
  to `AITER_FLYDSL_AOT_WARM_UP_MAX_M` (default: eight times the last tier
  of `get_padded_M`, which serves every M above it with the rows tuned
  there, so that the sweep reaches the M-dependent geometry beyond; the
  runtime refuses some of those M itself, e.g. the 32-bit stage-2 reduce
  limit), every token count a row of the tuned tables *the call read* is
  tuned at (a lookup changes rows there) and its neighbours, the tiers of
  `get_padded_M`, the activation-dtype bounds and the captured M; then the M
  between two neighbours that request different kernels are bisected (each
  pair by one worker). A GEMM picks kernels by M's tile counts, which is
  not monotonic in M (on gfx1250 a cluster launch that fits one workgroup
  runs the plain kernel; the gfx950 4-wave GEMM runs a remainder of
  `parents % cus` tiles as a round of sub-tiles), so its replay names every
  tile edge instead: each multiple of 16 up to 16384 and of 256 up to 131072
  (two rounds of 256 CUs in tiles of 256 rows: every remainder such a plan
  can leave), with its neighbours. A choice that is periodic in M in another
  way beyond those is sampled by the powers of two, not enumerated. Naming an M
  (`requested_entries`: the host code runs, nothing is traced) is some
  milliseconds; the replay names the captured M itself, so that its workers
  inherit the tuned tables it read, then the others in batches. Then each
  entry missing on disk is built by one worker (`aot_cache.build_only`), and
  every M is named again: an entry whose object on disk bakes other
  constexpr values than an M passes is built by that M. An instance entry
  is not named first (making the instance is seconds of host code): workers
  make it and build a share of its kernels each (`build_share`).
- **A device probe** the host code asks (`fmoe_fp8_blockscale_g1u1_has_kernel`:
  which asm kernels the live device has; its C++ side aborts without a
  device) is answered both ways (`call_replay._DEVICE_PROBES`): the replay
  builds what the call requests under either answer.
- **Refusal and failure are told apart by type, and by nothing else**
  (`call_replay._verdict`). Host code that refuses a call (this token
  count, this size) raises `aiter.utility.unsupported.Unsupported` (its
  subclasses are also the `ValueError`, `RuntimeError` or
  `NotImplementedError` such a refusal was): the M requests nothing more,
  builds what it requested before, and is listed in the replay's log
  (`[REFUSED]`). The dry run's stand-in for a Triton launch raises
  `dry_run.OtherBackend`: the runtime serves that M there. *Any other
  error at any M fails the replay*, which is then not stamped: the dry run
  reaching the GPU runtime, an op FakeTensors cannot carry out, a bug in
  host code, or a refusal that is not raised as one (the log says where it
  was raised, which is where to type it). A replay also fails where the
  captured call itself is refused, a named entry has no object for some M
  at its end (an export that failed is not taken for a warm-up; nor is a
  key the cache cannot file), a worker dies, or a bisection does not end.
  The entries it built stay; the launches build the rest, with a warning.
- **The stamp** of a signature is named after the signature and what its
  replay depended on (`warm_up/call-<entry>-<digest>.<dependencies>.done`)
  and *holds those dependencies, as the replay recorded them*: the aiter sources its processes
  imported (each with its hash), the variables those sources name (with
  their values; not a rank's own, a device's, a path), and the tuned tables
  it read (`AITER_CONFIGS.reads`: every `AITER_CONFIG_*_FILE` lookup, plus
  a file the call itself names), each with its hash. A stamp is taken for a
  warm-up only while all of them still are what they were; the log says
  which one changed. One whose table changed is removed; one of other
  sources or variables is another environment's (another aiter on the same
  directory during an upgrade, a rank with a variable of its own) and
  stays beside this one's, the eight most recently used of a signature.
  Nothing is listed by hand: there is no per-entry list
  of tables or sources to keep in step with the host code (a table an op
  starts to read is in the next stamp), and an edit to a file no replay
  imported, or a variable none of them names, invalidates nothing.
  *Trade-offs.* The sources are those imported, a superset of those the
  call ran (`import aiter` imports most ops): never too few, sometimes too
  many. A failure is recorded with the same dependencies (`.failed`), and
  is tried again once a source or a table of those changed, besides the
  retries of a module's warm-up. A version or git hash instead would miss uncommitted edits of an
  editable install; a hand-kept list per entry would go stale silently,
  which shows as kernels built at launches. A variable read through a name
  that is no literal in the sources is not seen (`sources.COMMON_ENV` and
  the AOT caches' declared variables are always held). Locks, retries, the
  read-only directory warning (once per directory) and the quiet skip
  without a device are those of a module's warm-up.
- **What it costs.** The first launch that misses an entry waits for its
  call's replay: on MI355X, 6 to 8 s for a GEMM or fused-MoE signature (3 s
  of it the replay process's import; a batch of `warm_up_calls` pays that
  once). A signature whose kernels at the token counts it is called with
  are all on disk (another signature's replay built them, or a prebuild) is
  replayed when a call of it first misses one, which may be later than its
  first call: warm up before serving to rule that out.
  `aot_warm_up.warm_up_tuned_tables()` (`python -m
  aiter.ops.flydsl.aot_warm_up --tuned-gemm [table ...]`) builds the kernels
  of every tuned GEMM row of the device in one replay per table beforehand,
  by the rows (`aiter.aot.flydsl.gemm`).
- **A build at a launch is named.** A kernel that is still built
  at a launch *inside a warmed-up call* is one its replay did not build: a
  WARNING names it once, with the signature and where it was launched from
  (strict mode raises instead). One built *under no warmed-up call* (a
  launch beneath no entry, or an entry whose warm-up was skipped or failed)
  is named by a WARNING at its first build, with where it was launched
  from: the AOT cache's own "built ... at a launch" line for its caches, a
  "JIT compile of ..." line for a kernel that goes through none (from the
  process's first entry call on, when FlyDSL is watched; a mere trace,
  which every process makes of such a kernel, is not reported outside a
  warmed-up call). With the warm-up switched off there is nothing to say.
- **Not replayed**: a call under `torch.compile` tracing (the eager call
  beneath its guard is), a call whose signature holds a value outside the
  closed set (a process group, a closure with no stand-in), a call with the
  gfx1250 EP scatter context `stage2_scatter` (its grouped GEMM bakes the
  process's arena handle as a constexpr, so no other process can build it:
  `opaque_when_set`). Their launches build what they miss. So do the
  launches a caller makes *outside* these entries, which strict mode
  therefore does not hold to anything (the warning above names them):
  `fused_moe_run_stage2` with another stage 2 than the one
  `fused_moe_prepare_stage2`'s replay launched (`per_slot`, another `w2`:
  its token dimension is the sorted rows', which no signature of the entry
  holds); the reduce a caller finishes a
  `gemm_a8w8_bpreshuffle_splitk_deferred` output with on gfx1250
  (`gemm_a8w8_bpreshuffle_splitk_reduce`); a comm-fused runner's own stage
  2; `MegaMoeTP` and the gfx1250 MegaMoE; a moev2 path that returns before
  `_fused_moe_impl` where a caller enters at `fused_moe_` or `fhmoe_`
  directly; the public `flydsl_*` kernel functions called directly (§7).
- **Strict mode.** `AITER_FLYDSL_AOT_STRICT=1`: inside an entry call whose
  warm-up is done, an AOT cache miss at a launch, or a FlyDSL trace or
  compile on the JIT path, raises `StrictCompileError` with the kernel and
  the whole signature (`call_warm_up.violations()` lists them, also where a
  caller caught it); so does a build inside a call whose replay *failed*.
  A call whose warm-up is switched off or skipped (an unreplayable
  argument, a read-only cache directory) is held to nothing, and neither is
  a launch beneath no entry or in another thread than the entry call's: a
  job that runs strict as a gate also checks that its calls were stamped,
  as the gate test does.
  For validation and CI: `tests/test_flydsl_strict_gate.py` runs
  representative GEMM and fused-MoE callers on a device under it (`pytest
  -m flydsl_strict_gate tests`).
- **Watching FlyDSL.** A kernel that goes through no AOT cache is traced
  (and compiled, on a miss of FlyDSL's own cache) by FlyDSL at a launch.
  FlyDSL (0.5.5) has no hook for either, so `call_warm_up.watch_flydsl`
  wraps `JitFunction._trace` and `MlirCompiler.compile`, as narrowly as
  that can be done: only in a process that warms up or runs strict, at its
  first entry call; each wrapper passes its arguments through as they come
  (`*args, **kwargs`) and keeps the descriptor kind, so a FlyDSL that adds
  a parameter is not broken by it; and both targets are looked up and
  checked before either is replaced. With one missing nothing is wrapped
  and a WARNING says so once (strict mode, whose guarantee would be void,
  raises `FlyDSLNotWatched`); a test holds the pinned FlyDSL to the two
  names. The hook asked of FlyDSL, which would replace this:

  ```python
  # flydsl.compiler
  def add_compile_observer(observer) -> Callable[[], None]:
      """Call ``observer(event)`` before FlyDSL traces a kernel for a launch
      or compile request (``event.kind == "trace"``) and before it lowers
      one to a binary (``"compile"``: a miss of the artifact cache).
      ``event``: ``kind``, ``name`` (the kernel function's qualified name),
      ``compile_only`` (the request launches nothing). An observer that
      raises aborts the request with that error. Returns a function that
      removes the observer. Observers run in the requesting thread, outside
      FlyDSL's artifact lock for "trace" and inside it for "compile"."""
  ```
- **The variables of the warm-up** (`aiter/aot/flydsl/env.py` is their one
  list and reads them all; a switch is `1`/`true`/`yes`/`on` or
  `0`/`false`/`no`/`off`, anything else its default):

  | variable | default | |
  |---|---|---|
  | `AITER_FLYDSL_AOT_WARM_UP` | 1 | 0: no warm-up at all (modules, calls, instances) |
  | `AITER_FLYDSL_AOT_WARM_UP_SHAPES` | 1 | 0: no warm-up of GEMM and fused-MoE calls (modules and MegaMoE stay on), for an image built with the `PREBUILD` variables |
  | `AITER_FLYDSL_AOT_WARM_UP_MAX_M` | 8 x 131072 | the largest token count a call is replayed at; a call of more is replayed at its own |
  | `AITER_FLYDSL_AOT_WARM_UP_TIMEOUT` | 1800 | seconds a replay process may take, and a wait for another process's |
  | `AITER_FLYDSL_AOT_WARM_UP_RETRY` | 3600 | seconds after which a failed replay is run again (three times in all) |
  | `AITER_FLYDSL_AOT_WARM_UP_JOBS` | 32 (modules: a build's) | worker processes of one replay; `AITER_MAX_JOBS` bounds it |
  | `AITER_FLYDSL_AOT_STRICT` | 0 | 1: raise on a build, trace or compile inside a warmed-up call |
  | `AITER_FLYDSL_AOT_RUNTIME_BUILD` | 1 | 0: a launch builds nothing, and nothing warms up |
  | `AITER_FLYDSL_AOT_PREBUILD_GEMM`, `AITER_FLYDSL_AOT_PREBUILD_MOE`, `AITER_FLYDSL_AOT_PREBUILD_MEGA_MOE` | 0 | 1: a build prebuilds the tuned GEMM / MoE tables, the MegaMoE profiles |
  | `AITER_FLYDSL_AOT_TRACEBACK` | 0 | 1: a replay prints the traceback of what a call raised |

  The switches are read where a call settles, except whether a process
  notes its entry calls at all, which is read at its first entry call (a
  process with the warm-up and strict mode both off pays nothing in the
  wrappers; `call_warm_up.reconfigure()` reads them again).

### 4.1 Keys

- **`key`** is chosen by the caller. Within one cache `name` it must
  determine the specialization: every constexpr given to the factory, plus
  every tensor dtype that can vary. It is the in-memory lookup key, so the
  hit path does no hashing.
- **The disk digest** also hashes `cache_signature` of every runtime
  argument (dtype, rank, unit-stride axis) and the Python type of every
  scalar. A key that forgets something the signature covers can then at
  worst miss on disk; it cannot load another process's mismatched `.o`.
- **Key elements** are ints, floats, bools, strings, `None`, torch dtypes
  and devices, and tuples of those (hashable: the key also looks the kernel up in memory). The disk digest uses a
  normalized form (`_normalize_key`): dtypes become strings, a device becomes
  only its type, since one `.o` serves every GPU. A device in `key` thus
  separates entries in memory only, which the JIT path needs (§4.3). Anything
  else raises, because its `repr` may hold a memory address and would give
  every process a different digest.
- **Scalar types** come from the ABI in the object metadata, so a hit never
  builds `exe`. That matters: running the `compile_preshuffle_gemm(...)`
  factory alone costs about 230 ms of AST rewriting, and importing a kernel
  module about 30 ms, so wrappers import the compiler inside `make_exe`.

### 4.2 Invalidation (how `.o` files stay current)

There are two levels.

**Level 1: the directory.** `fingerprint()` selects the top-level directory.
It is computed on each miss; only the FlyDSL hash is cached per process, since
an AOT build switches arch and environment within one process. It covers everything that is not aiter
source:

- the cache schema, Python `major.minor` and `platform.machine()`;
- `flydsl.__version__`, **the contents of every FlyDSL `.py`**, and FlyDSL's
  native libraries: their sha256 from the wheel's `RECORD`, so reinstalling
  the same wheel (e.g. in a later Docker stage) keeps the fingerprint, or, for
  a source build without a `RECORD`, the name, size and mtime of its
  `.so`/`.a` files;
- the ROCm device bitcode (`ocml.bc`, `ockl.bc`, …) FlyDSL links into a
  kernel that calls it: FlyDSL's own digest of the files under the toolkit it
  resolves (bundled, or `ROCM_PATH` / `/opt/rocm` without in-process LLD);
- `torch.version.hip` and the target arch. That is
  `torch.cuda.get_device_properties().gcnArchName`, or FlyDSL's
  `get_rocm_arch()` when there is no device or `FLYDSL_GPU_ARCH` is set;
- the CU count, `chip_info.get_cu_num()`. It honours `CU_NUM`, which the AOT
  dry run sets from each tuned row's `cu_num`, so a prebuild for a CU count
  and a process on such a GPU use the same directory;
- the variables that change what the toolchain makes of any kernel:
  `HSA_OVERRIDE_GFX_VERSION`, `COMPILE_OPT_LEVEL` and the ones FlyDSL keys
  its own artifact cache on (`FLYDSL_COMPILE_OPT_LEVEL`,
  `FLYDSL_DEBUG_ENABLE_DEBUG_INFO`, `LLVM_GFX1250_ANY_XNACK_CODEGEN`, …; the
  list is read from FlyDSL). A variable that kernel code reads, an
  `AITER_FLYDSL_*` one included, is not here: the cache of that kernel
  declares it (level 2), so setting it makes that cache miss and no other.

**Level 2: the sources a cache declares.** aiter sources are not hashed as a
directory, and nothing is detected at run time. Each cache declares the files
its launchers are built from, as FlashInfer's `gen_jit_spec(name, sources)`
does. The declarations of every cache are in one table,
`aiter/aot/flydsl/sources.py`, by cache name; a launcher only names its cache
(`@aot_factory("gemm_a8w8_blockscale")`):

```python
AOT_CACHES = {
    "gemm_a8w8_blockscale": {
        "sources": [
            "gemm_tune/flydsl_gemm_a8w8_blockscale_common.py",
            "kernels/gemm_a8w8_blockscale_8wave.py",
        ],
    },
    "moe_gfx942_gemm": {
        "sources": ["kernels/moe_gemm_2stage/gfx9_fp8"],
        "env": ["AITER_FLYDSL_MOE_BF16_RTA_SIMPLIFIED", ...],
    },
}
```

So a list is not part of a kernel file: changing one does not touch the
kernel, and the lists of all caches read as one page, with the lists that
several caches share written once. (`sources=` and `env=` of `aot_factory`
and `FlyDSLAotCache` remain for a cache outside that table, a test's say; a
name that is in the table must not pass them.)

- A path is relative to `aiter/ops/flydsl`, or absolute. A directory stands
  for every `.py` below it.
- The file that creates the cache is always one of its sources.
- So are the common sources, `COMMON_SOURCES` of that module, which no
  cache lists: the helpers nearly every kernel is built with
  (`kernels/kernels_common.py`, `kernels/tensor_shim.py`,
  `kernels/buffer_ops.py`) and the per-arch hardware constants kernels size
  themselves by (`aiter/jit/utils/chip_info.py`, `lds_capacity.py`), which are
  outside `aiter/ops/flydsl/kernels`, the only place the import check looks. An edit
  to one of them makes new entries in every cache.
- `"env"` names the environment variables the declared files read,
  `AITER_FLYDSL_*` ones included. The variables the common sources read
  (`COMMON_ENV` there, the kernel-argument preload switches) are
  inputs of every cache. A prebuild, and the unit test, raise for a variable
  a declared file reads by a literal name that is neither declared, nor in
  the fingerprint, nor listed in `ENV_NOT_CODE` there (the target
  selectors, `COMPILE_ONLY`, the cache's own switches). A name that is
  computed (`os.environ.get(f"X_{stage}")`) is not seen. `"get_gfx()"` stands for
  `chip_info.get_gfx()`, for code that picks instructions by it.
- Bitcode a kernel links with `link_extern(..., bitcode_path=...)` is a
  source too, by its absolute path.

The sha256 of each file and the value of each variable go into the digest
that names an entry. So an edit to a declared file, or another value of a
declared variable, makes new entries for that cache only, when each is next
used; every other cache still hits. A file inside the aiter package is named
relative to it and one outside by its file name, so entries built in a source
tree still match once the package is installed elsewhere (a prebuilt wheel).

A file that is not declared invalidates nothing. Two checks find a forgotten
one, both when an entry is built, so a hit pays nothing:

- **A kernel file.** The declared files under `kernels/` are parsed, and
  every file under `kernels/` they import (anywhere in the file, including
  inside a function) must be declared, `tensor_shim.py` included (its
  `ptr_buf_tensor` and friends emit code). The cache's own modules
  (`aot_cache.py`, `aot_launch.py`) are exempt.
- **Bitcode.** The files the compiled kernel links must be declared.

Either one raises `_UndeclaredSourceError` in a prebuild and under
`verify`, so it does not fall back to the JIT path; a launch that builds the
entry logs it as an error for the key and traces on the JIT path. `tests/test_flydsl_aot_launch.py` runs the
first check over every cache in the tree, so CI reports a forgotten file
without building anything. The checks do not follow imports of a wrapper
outside `kernels/` (a wrapper imports other families' wrappers), a dynamic
import, or code outside the aiter package: declare those by hand.

Entries are stored per version of sources and variables,
`<digest>-<variant hash>.{o,json}`. Switching a file or a variable back (e.g.
`git checkout` of another branch and back) finds the earlier build again
instead of rebuilding it. Old variants are never
read once their sources change; delete them, or old fingerprint directories,
to reclaim space.

The declared sources are hashed once per process, on a cache's first use.
A launch only looks entries up by that digest. A prebuild compares the
contents again before and after each build, since a factory may import its
kernel module only when it builds: a source that changed since it was hashed
is found then, and that build is not stored. A declared source that cannot
be read keeps that cache on the JIT path.

A cache name is unique: creating a cache of one name from two files raises,
since the two would share a directory.

Known holes, and how they are handled:

| hole | example | mitigation |
|---|---|---|
| A source the checks do not see | a helper the wrapper (outside `kernels/`) imports, `importlib.import_module(name)`, a helper in another installed package | Declare it in `sources`. `verify` mode detects a stale entry |
| A variable the kernel code reads that is not declared | `os.environ.get("MY_SWITCH")` in a kernel file | Declare it in `env`, or pass its value in `key`. `verify` mode detects it |
| The trace reads state that is neither env nor source | a global set at runtime, a config file, a device property other than arch and CU count | Put it in `key`. `verify` mode detects it |
| An incomplete hand-written `key` | a value the factory closes over but does not take as an argument | The disk digest still covers the argument types. `verify` mode re-exports and compares |
| A `Constexpr` launch argument missing from `specialization_key` | `launch(..., tile: Constexpr[int])` | Stored per entry and compared on lookup (§6); two values under one key raise |
| Compile hints set by the caller | `with CompilationContext.compile_hints(...)` around the launch | Hashed into the disk digest. In memory a key keeps the function of its first launch in the process, as on the JIT path, so one key must launch under one set of hints |
| A partially written or corrupt entry | crash during a build | `.o` is published last with `os.replace`. A launch that cannot load an entry logs an error and takes the JIT path; it never deletes or rebuilds one. A prebuild rebuilds an object that does not start like an ELF file |

Declared sources give per-family granularity with an explicit list; the
checks above and `verify` mode cover what a list can miss.

Modes, set with `AITER_FLYDSL_AOT_CACHE`:

- `1` (default): on. An edit to a kernel file makes the entries of the caches
  that declare it miss, until a prebuild adds them.
- `0`: off. The op uses the existing `_run_compiled` path.
- `verify`: like `1`, but on every disk hit it re-traces, re-exports, and
  byte-compares the `.o`. A mismatch raises and names the stale entry.
  `export_to_c` is deterministic, so a mismatch always means the key or the
  fingerprint missed an input. Use it in CI and after FlyDSL bumps.

The cache root is `AITER_FLYDSL_AOT_CACHE_DIR`, or by default `aot` in
FlyDSL's own cache directory (`FLYDSL_RUNTIME_CACHE_DIR`, else
`~/.flydsl/cache`), so the entries and FlyDSL's JIT artifacts share one
directory. A `PREBUILD_KERNELS` build writes both to `aiter/jit/flydsl_cache`
only when it is asked to (the MegaMoE profiles with
`AITER_FLYDSL_AOT_PREBUILD_MEGA_MOE=1`, the MoE and GEMM tables with
`AITER_FLYDSL_AOT_PREBUILD_MOE=1` and `AITER_FLYDSL_AOT_PREBUILD_GEMM=1`;
by default it builds nothing and writes no such directory), and importing aiter points `FLYDSL_RUNTIME_CACHE_DIR` there when it exists, so
the entries ship with the package and a container image that copies the tree
carries them:

```
aiter/jit/flydsl_cache/
├── <kernel function>/<key>.pkl        FlyDSL JIT artifacts
└── aot/<fingerprint>/<cache>/<digest>.{o,json}   export_to_c entries
```

### 4.3 Launching

A hit is the `CompiledFunction` `flyc.load_module` returns. It fills the ABI
slots from the arguments with FlyDSL's own `CallState` and calls the entry;
a nonzero status raises. Pointer arguments (`ptr_arg`, a `PointerJitArg`) are
compiled with a null pointer of the same element type, address space and
alignment: a non-null pointer counts as a live device argument and
`flyc.compile` would launch on it.

**Every bound launch goes through `launch`.** Mode `0` binds nothing, so
`_run_compiled` takes its JIT path unchanged. Keys that cannot be exported
or loaded (an argument type `export_to_c` does not support) use
`_JitKernel`, which calls `_run_compiled(exe, *args,
specialization_key=key)`. Every launch sent to the JIT path, whatever the reason (a failed load or export, a key the cache cannot store, a launcher it cannot bind, a factory that was reset), logs one error per key with `logger.error`, except a missing entry: the first
miss it does not build logs one warning that says why it did not build
(a source changed since it was imported, the directory cannot be written,
the switch is off), and the first build at a launch one that says why the cache had no
entry (no cache for this fingerprint,
with the parts that differ from the fingerprints present, recorded in each
fingerprint directory's `fingerprint.manifest`; nothing built for the
launcher; every entry built from other sources or variable values; or only
this key not built), and its later misses are logged at INFO, since their
cause is usually the same. Nothing raises and the launch runs. Caller bugs
(`_UsageError`: an unsupported element in a key passed to `launch` directly;
a bound launcher with such a `specialization_key` takes the JIT path, §6) and
`verify` failures
raise instead. On this path a handle only launches on the device it was
compiled on (FlyDSL issue 4 in §7), so a wrapper whose factory is cached per
device puts the device in `key`, as `gemm_a8w8_blockscale` does. A loaded
entry works on every device.

**The stream argument.** `torch.cuda.current_stream()` builds a Python
stream object and costs about 5 us, more than half of a launch. Wrappers
pass `current_stream_arg(device)` from `kernels/tensor_shim.py`, which reads
the raw handle with `torch._C._cuda_getCurrentRawStream` and wraps it in
`fx.Stream`: about 0.6 us. `current_raw_stream` returns the int for code that
keys buffers by stream.

### 4.4 Build-time prebuild (compile-only)

Under `COMPILE_ONLY=1`, including aiter's `aot/flydsl/dry_run.py` with
FakeTensors, `launch()` still builds the `.o` but neither loads nor launches
it. The placeholders are made with `unset_fake_temporarily`. This holds even
for a key the process already launched: like `_run_compiled`, `launch` never
dispatches under `COMPILE_ONLY`. The hot path tests `"COMPILE_ONLY" in
os.environ` (0.1 us) and reads the FlyDSL option (0.8 us) only when it is
set.

Under `COMPILE_ONLY`, `launch()` also runs FlyDSL's own compile-only launch
(`_run_compiled`), as the JIT path does, after the export. The replay in
`aot/flydsl/gemm.py` needs it: `requested_kernels()` learns which kernel an M
requests from that launch, and bisects M between two rows when their ends
request different kernels. Without it, a key whose `.o` is already on disk
(from an earlier run, or another M in the same run) traces nothing; the
bisection then stops early and skips kernels. On the mxfp8 CSV below this
lost 7 of 49 kernels. The export runs first. When the
export just built the entry, its own compile already showed the replay the
request and filled FlyDSL's cache (the same artifact), so the JIT launch is
skipped. Otherwise it runs and also fills FlyDSL's own cache for mode `0`
and the fallback, like before this cache.

Cost, gfx950 mxfp8 and a4w4 CSVs above, run one after the other on fresh
directories: 155 s at HEAD, 164 s with the cache (62 GPU binaries, the same
set). A replay whose entries all exist still traces every request.

A preload (`tensor_shim._preload_compiled`) also turns `COMPILE_ONLY` on for
the process, to warm one launcher up in a serving or tuning process. That is
not a prebuild: launches of other threads meanwhile build an entry only as a
launch may (§4), and load none. (They do not run either, as on the JIT path: `COMPILE_ONLY` is read for the whole
process. Preload before serving, not beside it.)

A preload of a bound launcher (a `factory.lazy(...)` handle or a `bind_aot`
launcher) goes through the cache instead. In a prebuild it builds the entry,
as a launch does. In another process it loads the entry without launching
(`aot_launch.preload_bound`, `FlyDSLAotCache.preload`) and returns the loaded
function, which takes the launcher's arguments; later `_run_compiled`
launches of the key use it too. A key with no entry is built and loaded as
a launch would; if the process may not build it, it logs the usual miss and
is preloaded on the JIT path, as before. A caller that keeps the function
`flyc.compile` returned and calls it directly (the MegaMoE combine) gets the
same from `tensor_shim._compile_and_keep`, which launches it.

Parallel replays share both caches safely. FlyDSL's own disk cache takes a
per-artifact file lock, so one process runs LLVM and the others load its
result; the export takes `flock <digest>.lock`. Measured on the mxfp8 CSV,
two replays at once on one directory (40 workers): 58 LLVM compiles and 58
exports for 58 kernels, none twice. Each process still traces the kernels it
requests, which the replay needs. With `FLYDSL_RUNTIME_ENABLE_CACHE=0` or an
IR dump, FlyDSL skips its cache and lock, and processes compile the same
kernel in parallel; exports stay single. `flock` assumes a local file system.

Measured on the bmm rows: editing another kernel's file rebuilds nothing,
editing `kernels/bmm_a8w8_mxscale_gfx950.py` rebuilds exactly its 8 entries,
and reverting the edit reuses the earlier ones.

Running the AOT dry run with `AITER_FLYDSL_AOT_CACHE=1` and a fixed
`AITER_FLYDSL_AOT_CACHE_DIR` therefore prebuilds `.o` files for a target arch
on any machine. The dry run's fingerprint equals the one a process on that
arch computes, so the runtime hits them without tracing.
Ops routed through `torch.ops.aiter_routed` (`aiter/plugin`) with a
registered fake need care: under the dry run's `FakeTensorMode` the fake runs
instead of the op, so a replay that calls the public name never reaches
FlyDSL (its rows are reported `[UNREACHED]`). A replay therefore calls what
does not route: `gemm_a8w8_blockscale_bpreshuffle` with `out=`, and for
`gemm_a8w8_blockscale` the op's body, `_gemm_a8w8_blockscale_native`.

## 5. Validated cases

### 5.1 gfx942: `flydsl_preshuffle_gemm_a8`

```python
@aot_factory("preshuffle_gemm_a8")
@functools.cache
def _preshuffle_launcher(**compile_kwargs):
    return _get_compile_fn()(**compile_kwargs)

_run_compiled(
    _preshuffle_launcher.lazy(**compile_kwargs),
    *args,
    specialization_key=(x_scale.dtype, w_scale.dtype, XQ.device),
)
```

- All launcher tensors are flat contiguous views. `compile_kwargs`
  (`N`, `K`, tiles, `in_dtype`, `out_dtype`, `split_k`, …) together with the
  two scale dtypes determine the signature.
- `M` and `N` are runtime `Int32`s, so one entry serves every `M`. For a
  tuned CSV that means one entry per unique `(N, K, tile config)`.

MI308X (gfx942), FlyDSL 0.5.0.dev1039 (with `flyc.load_module`),
each mode in a fresh process (an earlier, larger version of
`tests/test_flydsl_aot_cache.py`; the test now runs two fp8 shapes and no
timing loop). "first ms" is the wall time of the first call of that config in
the process.

| m | n | k | qdtype | jit first ms | aot miss first ms | aot hit first ms | aot verify first ms | jit us | aot hit us | bitwise equal |
|--:|--:|--:|:--|--:|--:|--:|--:|--:|--:|:--|
| 1 | 1024 | 512 | fp8 | 463.6 | 864.3 | 17.0\* | 357.9 | 4.14 | 4.48 | True |
| 1 | 1024 | 512 | int8 | 174.4 | 171.8 | 3.7 | 93.2 | 4.15 | 4.48 | True |
| 200 | 2048 | 1024 | fp8 | 219.5 | 176.7 | 3.4 | 90.7 | 10.27 | 10.25 | True |
| 200 | 2048 | 1024 | int8 | 280.3 | 174.2 | 3.3 | 93.8 | 9.86 | 9.99 | True |
| 64 | 1024 | 2048 | fp8 | 241.4 | 209.5 | 26.1\*\* | 122.7 | 9.47 | 9.73 | True |
| 64 | 1024 | 2048 | int8 | 218.9 | 186.9 | 3.4 | 102.2 | 9.41 | 9.91 | True |
| 128 | 4096 | 1024 | fp8 | 316.2 | 192.3 | 3.4 | 102.8 | 11.19 | 11.30 | True |
| 128 | 4096 | 1024 | int8 | 343.7 | 194.6 | 3.5 | 102.5 | 11.29 | 11.43 | True |

\* one-time process setup, mostly the fingerprint (about 15 ms). The first
`load_module` in a process takes about 9 ms, later ones about 2 ms.
\*\* includes the first allocation of the split-K semaphore.

- The JIT column is measured with FlyDSL's own disk cache already warm, so
  it is the trace alone.
- These numbers are from when a launch built a missing entry: the "aot miss"
  column is the trace plus the export, which a prebuild pays now; a launch
  that misses costs what the JIT column shows. A hit costs about 2-3 ms.
- Kernel time is unchanged. Host time of the whole wrapper is 36.4 µs on a
  hit against 37.7 µs through JIT (m=1, n=1024, k=512, 2000 calls).

Also verified (`AITER_FLYDSL_AOT_CACHE_DIR` fresh each time):

- Two prebuilds started together on one empty cache build each entry once,
  leave no `.tmp-*`, and a third only hits.
- CUDA graph capture and replay match eager, also when the first call of
  an entry (and so its `load_module`) happens inside the capture, and when
  the capture is on a second GPU of the process.
- One entry launched on all 8 GPUs of one process gives identical results.
  `load_module` creates a HIP context only on the current device; another
  device loads the module on its first call there.
- Alternating `cuda:0` and `cuda:1` in one process is correct. (Through the
  JIT path, mode `0`, this fails at HEAD as well; see FlyDSL issue 4.)
- `verify` mode passes on good entries and raises on a tampered `.o`.
- Editing an unrelated kernel file still hits; editing
  `kernels/preshuffle_gemm.py` or the wrapper rebuilds only these entries,
  and restoring it hits the earlier variants with no rebuild.

### 5.2 gfx950: `run_gemm_a8w8_blockscale`

```python
_run_compiled(
    _compile_gemm.lazy(N, K, kernel_name, XQ.device, Out.dtype),
    ...
)
```

`_compile_gemm` (an `aot_factory`) keeps one launcher per device, so the
device is one of its arguments and so in `key`
(memory only; the `.o` is shared). Validated compile-only on gfx942 under
`dry_run("gfx950", 256)` for the tuned kernel
`flydsl_blockscale_8w_256x256x128_F8_F8_B16_ps0`, M=8192 N=768 K=7168, bf16
and fp16 output:

- the first process builds two `.o` (metadata `arch: gfx950`), a second
  process builds nothing, `verify` passes;
- the final ISA of each exported kernel is byte-identical to the JIT compile
  of the same call (`FLYDSL_DUMP_IR`, 1487 and 1360 lines);
- the dry run's fingerprint equals the one a gfx950 process computes.

`python -m aiter.aot.flydsl.gemm --csv` on the tuned CSV builds the same
entries (same fingerprint) through the public op. Runtime on gfx950 hardware
is still to be checked.

### 5.3 gfx950: mxfp8 / a4w4 GEMMs

Three launcher families, five caches:

| Cache | Wrapper | Key |
|---|---|---|
| `mxscale_preshuffle_gemm`, `_fused`, `mxscale_preshuffle_splitk_reduce` | `mxscale_preshuffle_kernels.flydsl_mxscale_preshuffle_gemm` (also a4w4) | the launcher's constexprs; `(split_k, out_dtype, strided)` for the reduce |
| `gemm_a8w8_mxfp8_8wave` | `gemm_a8w8_mxfp8_8wave` | `compile_mxfp8_8wave_gemm`'s arguments |
| `bmm_a8w8_mxscale_gfx950` | `batched_gemm_a8w8_gfx950` | the launcher's constexprs |

The key is each `aot_factory`'s arguments. Every launch also passes the device
of the output or first tensor as `specialization_key`, for the JIT path
(FlyDSL issue 4 in §7); the disk digest keeps only the device type.

The constexprs are bound by a cached `@flyc.jit` wrapper per key, which copies
the kernel launcher's `compile_hints` (the bmm one sets an LLVM option).

Validated compile-only on gfx942 with `GPU_ARCHS=gfx950 python -m
aiter.aot.flydsl.gemm` on two tuned CSVs: 20 a8w8 mxfp8 rows (bmm split-K
1/2/4/8, 8-wave, preshuffle split-K 1/2/4 and fused 3/7) and 3 a4w4 rows
(split-K 7/8 with the separate reduce):

- the replay requests the same 49 kernels as without the cache, and every
  final ISA is byte-identical (`FLYDSL_DUMP_IR`, md5 of `*final_isa*`);
- it builds 62 `.o`; a second run with the same directory builds nothing and
  requests the same 49 kernels.
- Rerun with FlyDSL 0.5.0.dev1039: mode `0` and two runs of mode `1` give the
  same 62 `gpu.binary` blobs (compared in FlyDSL's cache `.pkl` files, not the
  per-name ISA dumps, which keep only the last of several compiles), identical
  to the earlier FlyDSL as well.

Runtime on gfx950 hardware is still to be checked. gfx1250 mxfp8 kernels are
not converted.

### 5.4 gfx942 / gfx950: every GEMM and 2-stage MoE launcher of the AOT replays

The replays in `aiter/aot/flydsl` (`gemm.py`, `moe.py`) name the FlyDSL
launchers a build precompiles. On gfx942 and gfx950 every one of them now
launches through this cache:

| Cache | Launcher | How |
|---|---|---|
| `gemm_a16w16_gfx950` | the default HGEMM, one module-level launcher for every config | `bind_aot`; the `specialization_key` is the config items its constexpr param struct is made from, and the device |
| `gemm_a16w16_band_gfx950`, `gemm_a16w16_skinny_gfx950` | band and skinny HGEMM | `aot_factory` |
| `gemm_a8w8_fp8_8wave`, `gemm_a8w8_int8_4wave` | per-token-per-channel a8w8 | `aot_factory` |
| `mixed_moe_gemm1`, `mixed_moe_gemm2`, `mixed_fhmoe_gemm1`, `mixed_fhmoe_gemm2` | MX 2-stage MoE and FHMoE | `aot_factory` |
| `mxfp4_moe_gemm1` | a4w4 stage 1 | `aot_factory` |
| `mxmoe_gemm2` | MX stage 2 (`mxmoe_dispatcher.get_g2`) | `bind_aot` under `get_g2`'s own key |
| `moe_reduction` | stage-2 reduce | `aot_factory` |
| `moe_silu_and_mul_fq`, `moe_swiglu_and_mul` | the fused gate activation (+ quant + scale sort) of split-K stage 1 and of the CK-Tile stage 1 of an interleaved a8w4 call | `aot_factory` on the builders (`kernels/silu_and_mul_fq.py`, `kernels/swiglu_and_mul.py`); `moe_kernels._get_compiled_silu_fused` / `_get_compiled_swiglu` return `builder.lazy(...)` |

Their call sites are unchanged, except the HGEMM, which launched through its
own `flyc.compile` cache (`run_cached`, removed) and now calls
`_run_compiled`. It passes its tensors as
`flyc.from_dlpack(t).mark_layout_dynamic(...)` arguments; a function loaded
with `flyc.load_module` makes a DLPack view of such an argument in every
fill, unless the argument carries its tensor as `torch_tensor`, which the
HGEMM now sets.

Validated compile-only on gfx942 (FlyDSL 0.5.3) with the full replays, each
run twice on one cache directory, recording every `flyc.compile`:

| Replay | Entries | Second run builds | Launchers still compiled by the JIT path |
|---|--:|--:|--:|
| `GPU_ARCHS=gfx950 python -m aiter.aot.flydsl.gemm` | 5240 | 0 | 0 |
| `GPU_ARCHS=gfx950 python -m aiter.aot.flydsl.moe` | 2882 | 0 | 0 |
| `GPU_ARCHS=gfx942 python -m aiter.aot.flydsl.gemm` | 80 | 0 | 0 |
| `GPU_ARCHS=gfx942 python -m aiter.aot.flydsl.moe` | 132 | 0 | 0 |

No launch fell back to the JIT path. With `AITER_FLYDSL_AOT_CACHE=0` the
same replays leave the same FlyDSL artifacts, byte for byte (4874, 2747, 80
and 100 `.pkl` files), so the cache changes no compiled kernel. Runtime on
gfx950 hardware is still to be checked.

Host time of one launch, MI308X, an empty kernel, the launcher's arguments
built on every call:

| Launch arguments | as passed by | JIT path | this cache |
|---|---|--:|--:|
| 6 typed pointers, 2 ints | mxscale, bmm, the gfx942 MoE | 20.5 us | 20.3 us |
| 6 raw addresses, 2 ints, 2 floats | the a16wmix and MX MoE GEMMs | 10.3 us | 11.3 us |
| 5 flat tensors, 2 ints | preshuffle, blockscale, 8-wave | 12.1 us | 14.2 us |
| 3 dynamic-layout tensors with `torch_tensor`, a constexpr struct (arguments prebuilt) | the gfx950 HGEMM | 11.9 us | 12.5 us |
| the same without `torch_tensor` | | 11.8 us | 30.8 us |

The HGEMM row is a launcher of the HGEMM's argument shape run on gfx942; it
gives the same results on both paths for row- and column-major tensors.

### 5.5 gfx942 / gfx950: the planner, GDN, conv and FP8 attention replays

The replays no build runs (`aiter/aot/flydsl/sources.py`, `WARM_UP_MODULES`;
they run at first use, §4) build these launchers, which now launch through this cache on gfx942
and gfx950:

| Replay | Arch | Cache | Launcher | How |
|---|---|---|---|---|
| `pa_decode_plan` | gfx942, gfx950 | `pa_decode_plan` | `kernels/pa_decode_plan.py:compile_pa_decode_plan` | `aot_factory`, `plan_pa_decode` launches `.lazy(...)` |
| `chunk_gdn_h` | gfx942 | `chunk_gated_delta_h` | `linear_attention_prefill_kernels._get_or_compile_opt` | `aot_factory` + `.lazy`; the flags the caller passes are coerced with `bool()` |
| `gdn_fused_prefill` | gfx950 | `gdn_fused_prefill` | `kernels/gdr_prefill/gdn_fused_prefill.py:compile_gdn_fused_prefill` | `aot_factory` + `.lazy` |
| `conv` | gfx950 | `conv3d_implicit_gfx950` | `kernels/conv/conv3d_implicit_gfx950.py:compile_conv3d_implicit` | `bind_aot`, keyed by the fields of its `Conv3dImplicitParam`; a variable-resolution kernel leaves `d`/`h`/`w` out and keys the constants it closes over (`_dyn_hw_closure_key`); rerouted |
| `conv` | gfx950 | `conv3d_transpose_ncdhw_ndhwc` | `kernels/conv/conv3d_transpose.py:compile_transpose_ncdhw_ndhwc` | `bind_aot` under `(n, c, BIG)`: `s` is a launch argument, and the kernel bakes only whether `n*c*s` needs 64-bit offsets; rerouted |
| `fmha_fp8` | gfx950 | `flash_attn_fp8_gfx950` | `kernels/flash_attn_func_fp8_gfx950.py:_build_fp8` | `bind_aot` of the builder's `@flyc.jit` launcher (now `_launch.launcher`) under `_build_fp8`'s arguments |

Each cache declares the files its builder runs as sources (the conv plans in
`conv3d_im2col.py`, the FMHA traits in `fmha_gfx950/`; §4.2). The conv wrapper
launched through its own cache (`exe.compile`, then the `CompiledFunction`
kept on the builder's result); `conv_kernels._dispatch` now launches the
`@flyc.jit` launcher through the cache the first time
(`tensor_shim._compile_and_keep`, under the same, empty, `CONV_COMPILE_HINTS`)
and calls the function it got directly afterwards.
`op_tests/test_flydsl_pa_decode.py` spies on `compile_pa_decode_plan`; its
spy now wraps `.lazy`.

No key needed a value moved to the caller: every value these factories read
is one of their arguments (tuned BV, tile, split count, the gfx942 schedule
flag), the arch, or a variable under `aiter/ops/flydsl` read by name.
`AITER_CONV3D_KW_REUSE` and `AITER_CONV3D_DYN_HW` are read by the conv
wrapper and reach the kernel as the `kw_reuse` and `dyn_hw` fields of its
key, so no cache declares them in `env`.

Validated compile-only on gfx942 (MI308X, FlyDSL 0.5.3), each replay run
twice on one cache directory, then under `verify`, recording every
`flyc.compile`; then again under `AITER_FLYDSL_AOT_CACHE=0` with its own
FlyDSL cache:

| Replay | Entries | Second run builds | JIT-path compiles | `verify` | FlyDSL `.pkl`, mode 0 = mode 1 |
|---|--:|--:|--:|---|--:|
| `GPU_ARCHS=gfx942 python -m aiter.aot.flydsl.pa_decode_plan` | 96 | 0 | 0 | passes | 96/96 |
| `GPU_ARCHS=gfx950 python -m aiter.aot.flydsl.pa_decode_plan` | 96 | 0 | 0 | passes | 96/96 |
| `GPU_ARCHS=gfx942 python -m aiter.aot.flydsl.chunk_gdn_h` | 198 | 0 | 0 | passes | 198/198 |
| `GPU_ARCHS=gfx950 python -m aiter.aot.flydsl.gdn_fused_prefill` | 88 | 0 | 0 | passes | 88/88 |
| `GPU_ARCHS=gfx950 python -m aiter.aot.flydsl.conv` | 140 + 9 | 0 | 0 | passes | 139/139 |
| `GPU_ARCHS=gfx950 python -m aiter.aot.flydsl.fmha_fp8` | 92 | 0 | 0 | passes | 92/92 |

The conv replay launches 304 convs and 304 transposes. Resolutions of one
variable-resolution kernel share an entry (140 entries for 130 FlyDSL
artifacts),
and so do the spatial sizes of one transpose (9 entries, 9 artifacts). Key
completeness was checked by re-exporting the launcher on every launch of
each replay above and comparing objects per disk digest: no digest of any
of the six caches produced two different objects.

Also checked on these caches: an edited comment in a kernel file rebuilds
that cache's entries only, and reverting it finds the first variants again;
two replays started together on an empty directory build each entry once,
leave no `.tmp-*` directory, and a third builds nothing. On gfx942,
`op_tests/test_flydsl_pa_decode.py`, `op_tests/test_flydsl_linear_attention_prefill.py`
and `op_tests/test_gated_delta_rule.py` give the same results under modes
`0`, `1` (twice) and `verify` (except `test_chunk_opt_vk_indice[...-hip]`,
the HIP backend, which fails intermittently in every mode), and
`tests/test_flydsl_aot_launch.py` compares the outputs of the planner and
the GDN hidden-state kernel bitwise across mode `0`, a miss and a hit. The
gfx950-only kernels are validated compile-only; their runtime on gfx950 is
still to be checked.

Host time of one launch on MI308X, minimum of five fresh-process runs, the
arguments built on every call (the gfx950 rows are empty kernels of the
same argument shape run on gfx942):

| Launch arguments | Launcher | JIT path | this cache |
|---|---|--:|--:|
| 3 typed pointers, 4 ints, torch stream | `pa_decode_plan` (real) | 16.9 us | 17.2 us |
| 12 tensors (1-D to 5-D), 5 ints, torch stream | `chunk_gated_delta_h` (real) | 22.9 us | 25.1 us |
| 12 flat tensors, 7 ints, torch stream | `gdn_fused_prefill` | 14.3 us | 17.9 us |
| 11 flat tensors, 6 ints, a float, `fx.Stream` | `flash_attn_fp8_gfx950` | 14.1 us | 17.0 us |
| 4 tensors (5-D, 5-D, 2-D, 1-D), 14 `Int64`, through `_dispatch` | variable-resolution conv3d | 13.9 us | 14.5 us |
| 4 tensors, through `_dispatch` | fixed-resolution conv3d | 12.1 us | 12.7 us |
| 2 5-D tensors, an `Int32`, through `_dispatch` | conv transpose | 10.6 us | 10.9 us |

A loaded object fills each tensor slot with FlyDSL's generic fill (§7, issue
3), about 0.25 us per tensor more than the JIT path's generated fills, so
the launchers with 11 or 12 tensors pay 2 to 3.5 us; they run for tens of
microseconds or more. The conv `_dispatch` keeps the function its first
launch got (`tensor_shim._compile_and_keep`: the entry the cache loaded, or
the JIT's when there is none) and calls it directly, as it did with its own
`CompiledFunction` before; the conv rows above predate that. With an empty
four-tensor kernel a steady-state `_dispatch` takes about 11 us with or
without an entry.

### 5.6 gfx950: intranode MegaMoE

`python -m aiter.aot.flydsl.mega_moe` builds a `MegaMoEV2` of each profile
(rank 0: the kernels take the rank at launch) under `dry_run` and calls its `preload_aot_bundles()` and
`quantize()`. Every launcher it compiles now launches and preloads through
this cache:

| Cache | Launcher | How |
|---|---|---|
| `mega_moe_prepare` | `mega_moe_prepare.compile_mega_moe_prepare` (also the fast EP8 prepare it returns) | `aot_factory` |
| `mega_moe_stage1_bundle` | `mega_moe_stage1.compile_mega_moe_stage1_bundle` | `aot_factory` on `_stage1_bundle_launcher`, which takes the `Stage1Config` variants as tuples of their fields: a dataclass is no key element |
| `mega_moe_small_m_stage1`, `mega_moe_large_m_stage1` | `compile_mega_moe_stage1` of `mega_moe_small_m.py` and `mega_moe_large_m.py` | `aot_factory` |
| `mega_moe_stage2`, `mega_moe_stage2_aligned_pair` | `compile_mega_moe_stage2`, `compile_mega_moe_stage2_aligned_pair` (were cached in module dicts) | `aot_factory` |
| `mega_moe_mx_quant` | `quant.build_per_1x32_mx_quant_module` (`per_1x32_mx_quant`) | `aot_factory` |
| `mega_moe_combine` | `make_combine_jit` of a combine after the fused GEMM2 (`combine_no_stage1`) | `aot_factory`; the op keeps the function it gets (`_compile_and_keep`, `_preload_compiled`) |

The runtime keeps the `lazy` handles where it kept launchers, and
`preload_aot_bundles()` preloads through the cache (§4.4): in a serving
process it loads every entry without launching. The dispatch and the
regular `combine()` of the intranode op, which `aiter.dist` uses beyond
MegaMoE and no replay builds, keep their JIT path; so do the fixed-slot
Stage1 (`mega_moe_stage1.compile_mega_moe_stage1`) and `compile_gemm1`,
which the replay does not compile. The combine's launch geometry comes from a
tuning CSV and the device name; both reach the kernel only as `block_num`
and `warp_num_per_block`, which are in its key. `per_1x32_mx_quant` is also
the internode MegaMoE's quant, which so launches through `mega_moe_mx_quant`
too; an `n` the intranode replay does not build is built at its first launch.

Host cost of the lookups that changed, per launch (CPU only, measured
before/after): Stage2 2.7 to 1.6 us, Stage1 bundle 1.7 to 2.5 us (the
variants are turned into tuples, cached), prepare 0.32 to 0.36 us, quant
0.11 to 0.18 us; `_run_compiled` of a kept handle adds 0.2 us to the JIT
path's, before the slot fills of §5.4. The combine keeps calling the
function it kept.

Validated compile-only on gfx942 (FlyDSL 0.5.3, no MORI) with `GPU_ARCHS=gfx950
python -m aiter.aot.flydsl.mega_moe --experts-per-rank 48 --mtpr 8192` (16
jobs), recording every `flyc.compile`. (These counts are from before each
Stage1 variant became an entry of its own, §4: a profile's `Stage1 bundle`
entries are now one per variant, 8 for V4-Pro a8w4 mtpr 8192, whose instance
requests 59 entries in all.)

| | Result |
|---|---|
| Entries after the first run | 674: prepare 352, small-input Stage1 112, Stage2 96, combine 80, Stage1 bundle 16, large-input Stage1 8, aligned-pair Stage2 8, quant 2 |
| Second run on the same directory | 0 builds, no `JIT path` error; 58 s against 167 s |
| `flyc.compile` calls outside the cache | 0 of 1176 |
| `verify` replay on that directory | passes: every entry re-traced to the IR it was built from |
| Key probe (each of the 1176 launches re-exported) | 674 digests, none with two objects |

The default build (`python -m aiter.aot.flydsl.mega_moe`, every production
profile, 234 jobs on 179 workers) writes 7655 entries, 634 MB, in 444 s; a
second run on the same directory builds none in 148 s, and no launch of
either takes the JIT path.

With `AITER_FLYDSL_AOT_CACHE=0` and `=1` the replay leaves the same 594 +
80 FlyDSL artifacts (the same traced-IR names; the 80 combine ones byte for
byte). The GPU binary in 34 to 43 of the 594 differs between any two runs,
two `=0` runs as much as `=0` and `=1`, with identical input IR: LLVM does not
make the same bytes of some prepare kernels twice, so compare these
artifacts by name and IR, not bytes. Runtime on gfx950 with MORI is still to
be checked.

### 5.7 gfx1250: GEMMs

Their sources are in `aiter/aot/flydsl/sources.py`, like every cache's. The
a8w8 and a4w4 caches also declare `AITER_FLYDSL_INST_PREFETCH`, which
`kernels/gemm_common_gfx1250.py` reads.

| Cache | Wrapper | Key |
|---|---|---|
| `gemm_a8w8_gfx1250`, `gemm_a8w8_256x256_gfx1250` | `mxfp8_bpreshuffle_gemm_gfx1250`, `bpreshuffle_gemm_gfx1250`, `batched_gemm_a8w8_gfx1250` | `specialization_key`: the launcher's constexprs |
| `gemm_a8w8_splitk_reduce_gfx1250` | the first two wrappers above | `(split_k, out_dtype, partial_dtype)` |
| `gemm_a4w4_gfx1250`, `gemm_a4w4_256x256_gfx1250` | `a4w4_mxscale_bpreshuffle_gemm_gfx1250` | `specialization_key`: the launcher's constexprs |
| `gemm_a16w16_gfx1250` | `gemm_a16w16_gfx1250.gemm_a16w16` | the compile config (`N`, `K`, tiles, dtypes, ...) |
| `gemm_a16w16_tdm_gfx1250` | `gemm_a16w16_tdm` | `build_gemm_gfx1250`'s arguments; the device keys the launcher in memory only, one entry on disk serves every device |

The a8w8 and a4w4 kernel launchers are module-level `@flyc.jit` functions that
take their constexprs as launch arguments. Their factory takes no argument and
only imports the kernel module; the launch passes the constexprs in
`specialization_key`, as it did on the JIT path, and each entry stores them
under `baked` (§6). The mxfp8 wrapper gives its flags one type first (`False`,
not `0`), since the values are compared. One launcher has one cache, also when
several wrappers launch it: `launch_gemm_a8w8` serves the mxfp8, the plain
bpreshuffle and the batched GEMM through `gemm_a8w8_launcher`. These wrappers
no longer import the kernel modules themselves, so a hit skips their
`@flyc.kernel` definitions (about 0.7 s for each a8w8 module).

These caches serve what
`GPU_ARCHS=gfx1250 python -m aiter.aot.flydsl.gemm` prebuilds: the tuned rows
that select one of these kernels. `preload_a4w4_kernel`, which the a4w4 tuner
runs in its workers, preloads under the key its launches look up
(`_preload_compiled`, §4.4): it loads an entry that exists and otherwise
preloads on the JIT path, as before. A tuner's candidates have no entry;
`base_tuner` sets `AITER_FLYDSL_AOT_RUNTIME_BUILD=0`, so their launches trace
instead of building one each. A shape with no tuned row, which a heuristic
kernel serves, is built by the first launch that meets it (§7).

Not converted, since no replay would prebuild them: the gfx1250 attention
kernels (fmha, MLA, PA decode), the gather projection and the split-K reduce
of the ASM GEMM (`gemm_op_a8w8._reduce_mxfp8_partials`). The batched A8W4
wrapper keeps its JIT launcher as well; the grouped MoE GEMM is in §5.8.

Validated compile-only on gfx942 (FlyDSL 0.5.3), without gfx1250 hardware:

- `GPU_ARCHS=gfx1250 python -m aiter.aot.flydsl.gemm` on 29 tuned rows (plain
  bpreshuffle, mxfp8_32 general and compute-bound, a4w4 general and
  compute-bound, bmm mxfp8_128) and 12 bf16 rows: 64 and 12 `.o`. A second run
  writes nothing, and `verify` passes.
- `gemm_a16w16_tdm`, called under `dry_run("gfx1250", 256)`: one `.o`; a
  second run writes nothing and `verify` passes.
- No launch took the JIT path in these runs.

An earlier revision of this conversion, on the cache as it was before the
declared sources, ran on gfx1250 hardware (256 CUs): sampled GEMM cases gave
bitwise equal outputs through the cache and through the JIT path. That is not
a run of this revision.

### 5.8 gfx1250: grouped MoE

`aiter.aot.flydsl.moe` replays the gfx1250 rows of the grouped tables. The
FlyDSL kernels those rows reach launch through these caches:

| Cache | Kernel | How |
|---|---|---|
| `grouped_gemm_a8w4_tdm_gfx1250` | `launch_gemm_a8w4_tdm`, the grouped GEMM (`grouped_gemm_mxfp4`) | `bind_aot` in the kernel file under key `()`; the launch already passes every constexpr in `specialization_key` |
| `moe_fused_quant_preshuffle_route_ksplit` | `build_moe_fused_quant_preshuffle_route_ksplit_module`, the route-indexed quant and scale preshuffle | `aot_factory` on the builder |
| `moe_gather_reduce` | `build_moe_gather_reduce_module` | `aot_factory` on the builder |
| `moe_token_multidest_quant`, `moe_token_multidest_compact_quant` | the multi-destination quant builders of `kernels/moe_fused_route_quant_scatter.py` | `aot_factory` on the builder |
| `moe_topids_to_rows`, `_lds` | the routing builders of `kernels/moe_route_maps.py` | `aot_factory` on the builder |
| `moe_contiguous_psum_remap`, `moe_route_psum_fused` | `kernels/moe_contiguous_psum.py` | `aot_factory` on the builder |
| `moe_scatter_copy_preshuffle_scale`, `moe_apre_quant`, `moe_apre_scatter` | the scale-scatter and pre-shuffled quant builders | `aot_factory` on the builder |

The other helper builders stay on the JIT path: no replay reaches them. They
run only on the non-compact EP path (`moe_g2l_lut`, the g2l routing,
`contiguous_psum_remap_ep`), under debug switches (the unrouted
`fused_quant_preshuffle`), for a model width that is not a multiple of 512
(the single compact scatter), on MegaMoE's compact wire (the paired compact
scatter), or not at all outside tests.

The helper launchers take only pointers, `Int32` and the stream (no
constexpr), so the builder's arguments are the whole key, with the one
environment variable some of them read (`AITER_FLYDSL_INST_PREFETCH`, declared
in `sources.py`).

The caches are created in the kernel files, not in the wrappers
(`grouped_moe_gfx1250.py`, `moe_kernels.py`): the file that creates a cache is
one of its sources, and those wrappers read a dozen host-side variables (debug
switches, table paths) that would then have to be inputs of the entries. The
wrappers' cached getters of the builders return `builder.lazy(...)`, so a
hit never builds the kernel; `grouped_gemm_mxfp4` gives the grouped GEMM's
constexprs one type (`int`).

An EP-scatter launch of the grouped GEMM bakes its arena handle, a value of
the process, as a constexpr, so no prebuild can write its entry: it launches
through `launch_gemm_a8w4_tdm_ep()`, an unbound copy of the launcher that stays
on the JIT path. The activation builders of `moe_kernels.py`
(`silu_and_mul_fq`, `swiglu_and_mul`: split-K stage 1 and the CK-Tile stage 1
of an interleaved a8w4 call reach them) go through the caches
`moe_silu_and_mul_fq` and `moe_swiglu_and_mul`.

Validated compile-only on gfx942, without gfx1250 hardware:
`GPU_ARCHS=gfx1250 python -m aiter.aot.flydsl.moe` on 44 rows of the grouped
tables (232 jobs) writes 87, 21 and 21 `.o`. A second run writes nothing,
`verify` passes and mode `0` replays the same jobs. That run predates the
helper caches above. The full gfx1250 grouped table (459 rows, 3002 jobs)
was replayed compile-only for this revision: 0 failed, `--check` and `verify`
pass, and it builds the grouped GEMM and every helper cache above.

### 5.9 The QKV front, the gfx950 ring HGEMMs, the 4-wave mxfp8 GEMM, gfx1250 conv3d

The remaining launchers of the replays:

| Cache | Launcher | How |
|---|---|---|
| `qkv_chain_cooperative`, `qkv_reduce_insert`, `mxfp8_gemm_decode_splitk` | the three kernels of `kernels/qkv_chain.py` (`aiter.aot.flydsl.qkv_front`) | `aot_factory` on the factories; `specialization_key` is the device |
| `gemm_a16w16_ring_gfx950`, `gemm_a16w16_cat_x_ring_gfx950` | `compile_ring`, `compile_cat_ring` | `aot_factory`; the device (a `torch.device`, not an index) keys the launcher in memory only |
| `gemm_a8w8_mxfp8_4wave` | `compile_mxfp8_4wave_gemm` | `aot_factory` |
| `conv3d_implicit_gfx1250` | `compile_conv3d_implicit_gfx1250` | `lazy_launcher` under the fields of `Conv3dImplicitParam1250`: the host adapter it returns launches a handle, so a hit does not define the kernel; the compile hints are those of every launch |

Validated compile-only on gfx942 (no GPU visible), each build followed by
`--check` and by `--check` under `AITER_FLYDSL_AOT_CACHE=verify`, all
passing: `qkv_front` (4, 1 and 3 entries); `gemm` on the MiniMax-M3 rows
that select the ring and 4-wave kernels (40 jobs: 5 ring, 9 cat-x ring, 3
4-wave entries); `conv` on the `qwenimage_vae_gfx1250` table (64 entries).

## 6. Adopting it for another op

Opt in at the launcher factory, not at the call site:

```python
@aot_factory("my_kernel")   # declared in aiter/aot/flydsl/sources.py
@functools.cache
def my_launcher(N, K, tile_m, ...):  # its arguments are the key
    return compile_my_kernel(N, K, tile_m, ...)

_run_compiled(my_launcher.lazy(N, K, tile_m, ...), *args, stream)
```

A launcher built inside a wrapper (no factory returning it) binds where it is
built: `bind_aot(launch, FlyDSLAotCache("my_kernel"), (TOPK, N))`. A
wrapper that is not cached by its arguments, or that a hit should not run,
returns `lazy_launcher(cache, key, build)` instead: `build()` makes the
launcher, and runs only to trace it or on the JIT path. The JIT launcher holds
one device's compiled function, so a handle is for one CUDA device (`device=`,
default the current one): handles of two devices share the entry on disk but
never a JIT launcher.

A factory argument the cache cannot key (e.g. a numpy scalar) leaves that
launcher on the JIT path, and so does such a `specialization_key` (an Enum),
for that key. `factory.cache_clear()` drops the launchers the cache loaded and
keeps the factory on the JIT path for the rest of the process: the caller
wants a new trace, possibly of state the cache does not track (a patched
module global), which an entry on disk would not reflect.

0. **Launch `factory.lazy(...)` on hot paths.** It does not call the factory,
   so a hit pays neither the compiler import nor the `@flyc.kernel`
   definitions (a few hundred ms of AST rewriting per kernel module in a fresh
   process). `_run_compiled(factory(...), ...)` works too, and is what an
   unchanged call site does; it calls the factory once per process and key.
1. **Launch arguments are runtime only.** Every launcher parameter that
   varies per call is a tensor, an `fx` numeric (`Int32`, …) or an
   `fx.Stream` (a torch stream as the last argument is converted). Constexprs
   go to the factory and so into the key. A launcher that keeps a
   `Constexpr[T]` launch argument must pass it in `specialization_key`, as on
   the JIT path. The object ignores such an argument, so each entry stores
   the values it was built with in its sidecar (`baked`) and serves only calls
   that pass them: a prebuild with another value builds its own variant.
   Within a process, one key launched with two values raises, where the JIT
   path would silently run the first. This holds for ints, floats, bools,
   strings, `None` and tuples of those, and so does a launch with more
   arguments (it may pass a constexpr the first launch left to its default)
   or too few for the constexprs the entry was built with.
   A constexpr value the cache cannot compare (a lambda, a `Type[T]`) leaves
   the key on the JIT path, which keeps one compiled function per key and
   does not check; under `verify` it raises, as a failed export or load does.
   (A factory argument or `specialization_key` the cache cannot key takes
   the JIT path under `verify` too.)
2. **The key covers the specialization.** The factory's arguments must
   determine its launcher, as `functools.cache` on it already requires. Pass
   anything else the compiled function depends on, e.g. a tensor dtype that
   can vary for one launcher, as `_run_compiled`'s `specialization_key`, as
   on the JIT path. Arch and CU count are in the fingerprint; declare any other
   variable the kernel's files read in `env`. Tensor rank and unit-stride axis are covered by the
   disk digest.
3. **Declare the sources.** Add the cache to `AOT_CACHES` in
   `aiter/aot/flydsl/sources.py` and list under `"sources"` every file the launcher's
   code is generated from, besides the common sources (§ level 2): the
   kernel module, the helpers it imports, a
   tuning table the wrapper reads its tiles from, linked bitcode (§4.2). The
   first build, and `tests/test_flydsl_aot_launch.py`, raise for a kernel
   file or bitcode that is missing.
4. **Keep the wrapper branch-free.** `_run_compiled` handles mode `0`, the
   fallback and compile-only.
5. **Test it.** CI runs every op test under `AITER_FLYDSL_AOT_CACHE=verify`
   (`.github/scripts/aiter_test.sh`): an entry a test loads from disk, built by
   the wheel's prebuild or an earlier launch, is re-traced and compared.
   `verify` checks disk hits only, so locally run the test once on a cache
   directory (its launches build the entries; or run the op's replay), then
   again under `verify` on that directory, and add a bitwise check against
   the JIT path.

## 7. Limitations and next steps

FlyDSL-side issues found with an earlier `flyc.load_module`. Issues 1-3 are
fixed by the `load_module` FlyDSL ships (0.5.0.dev1039 here: first load about
9 ms with no subprocess, one HIP context, a hit's host time below the JIT
path's). Issue 4 is in the JIT path and remains.

1. **The first load runs `rocm_agent_enumerator`** (~145 ms). It resolves the
   runtime libraries through `get_backend()`, which detects the target arch;
   linking needs no arch. Resolving them from `_get_backend_class(metadata
   ["backend"])` (with `jit_runtime_lib_basenames` a classmethod) makes the
   first load 3.4 ms.
2. **It loads the module on every visible device**, which creates a HIP
   context on each: about 186 MiB per extra GPU in a process that uses one,
   multiplied by every TP rank. Loading on the current device and, when the
   entry returns -2 (not loaded on this device), loading there and retrying
   costs nothing on the hot path and leaves other GPUs untouched.
3. **Slot fills are generic**: about 1.0 µs per tensor layout slot and 0.3 µs
   per data slot, against 0.2-0.3 µs for the JIT path's generated fills. One
   generated fill per slot (as `TorchTensorJitArg` does) takes a call from
   16.2 to 11.1 µs.
4. **A JIT `CompiledFunction` launches only on its first device.**
   `JitFunction._mem_cache` is keyed without the device, so `flyc.compile` on
   another device returns a handle whose module is not loaded there:
   `hipErrorInvalidDevice`, printed, not raised. A loaded `.o` is not
   affected.

- Nothing garbage-collects old fingerprint directories or source variants
  yet. Build directories (`.tmp-*`) left by a crashed process are removed
  after an hour.
- The prebuild replays tuned CSV rows only. A shape with no tuned row, such
  as a batched mxfp8 GEMM that falls back to its heuristic config, has no
  prebuilt entry: the first process that launches it builds the entry
  (§4); tuning the shape adds it to the prebuild.
- No replay prebuilds the gfx942 whole-MoE launchers (`moe_gfx942_gemm`,
  `moe_gfx942_sorted_sum`, `moe_gfx942_absmax`, `moe_gfx942_quant_per_tensor`):
  `aiter.aot.flydsl.moe` builds only the 2-stage ones for gfx942. Until one
  does, they take the JIT path.
- Only the launchers in §5 are converted: those of the AOT replays on gfx942
  and gfx950 (GEMMs, 2-stage MoE, the paged-attention planner, the GDN
  prefill kernels, conv3d, the gfx950 FP8 attention and the gfx950
  intranode MegaMoE), the GEMMs and grouped MoE of gfx1250 (§5.8), and the
  QKV front, ring HGEMMs and gfx1250 conv3d (§5.9). Other FlyDSL kernels,
  e.g. the gfx1250, TP and internode MegaMoE, the other attention kernels,
  the a8w4 `comm_fused_moe` and the FlyDSL all-reduce, still trace and
  compile on their first call in each process. The gfx1250 attention kernels need a replay
  that prebuilds them first. (`moe_reduction` is not
  specific to an arch, so a gfx1250 MoE that calls it launches it through the
  cache, and so does `plan_pa_decode` on gfx1250; neither is validated.)
- The call warm-up (§4) covers the declared entries
  (`call_warm_up.entries()`). A caller that launches FlyDSL kernels outside
  them builds, or traces, at its launches, and a WARNING names the first
  build of each kernel (§4, "Not replayed"): `fused_moe_run_stage2` with
  another stage 2 than the prepared one, the gfx1250 deferred split-K
  reduce, the stage 2 a comm-fused runner replaces the ordinary one by,
  `MegaMoeTP` and the gfx1250 MegaMoE (their kernels go through no AOT
  cache), the gfx1250 grouped GEMM under an EP scatter (an arena handle
  baked as a constexpr), the HERD top-k and FlyDSL sort kernels (no AOT
  cache: each process traces them once), and a moev2 path that returns
  before `_fused_moe_impl` where a caller enters at `fused_moe_` or
  `fhmoe_` directly.
- A full gfx950 prebuild (`GPU_ARCHS=gfx950 python -m aiter.aot.flydsl.gemm`,
  24136 rows) writes about 5240 entries, 180 MB, in 15 to 20 minutes. Rows
  tuned for another CU count (e.g. the MiniMax-M3 rows for 128 CUs) go to
  that CU count's fingerprint directory, which a GPU with another count
  does not read.
- `.lock` files, one per digest, are not removed.
