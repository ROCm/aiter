# FlyDSL AOT cache: skipping the per-process trace

This page covers three things:

- Why FlyDSL 0.5.0 kernels are slow on first call in every new process.
- The general ways to deal with it, and why aiter picks an exported-object
  cache.
- The design of aiter's `aiter/aot/flydsl/aot_cache.py`, with the preshuffle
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

## 4. aiter design: `aiter/aot/flydsl/aot_cache.py`

The design is the exported-object cache of §2.3, built on the FlyDSL APIs
in §3.

Kernels opt in at their launcher factory (`aiter/aot/flydsl/aot_launch.py`,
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
(`aiter/aot/flydsl/aot_warm_up.py`). They are listed in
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

- **Attention.** A configured `AITER_FLYDSL_AOT_FMHA_SHAPES` list runs
  first and is included in the module warm-up stamp. A remaining miss
  triggers call replay for dense forward, varlen or batch prefill. The
  [FMHA instructions](../aiter/aot/flydsl/README.md#dense-varlen-and-batch-prefill)
  cover the offline model suite, shape expansion and worker preload.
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
  contents, the aiter sources a replay runs and the variables the AOT caches
  declare) lets later processes skip it. Processes take one file lock per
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
`aiter.aot.flydsl.aot_warm_up.warm_up_all()` while it starts: it warms every
one of these modules up at once and returns what each came to.
`python -m aiter.aot.flydsl.aot_warm_up [module ...]` does the same from a
shell on the device, and exits non-zero unless every module has its entries.
`GPU_ARCHS=<gfx> python -m aiter.aot.flydsl.<module> --cu-num <cu>` prebuilds
one where there is no device, e.g. for a read-only image, whose processes
otherwise trace these ops on the JIT path; without `--cu-num` a module
without a table builds for the largest device of its arch only.

**Warming a call up: the call itself.** No build prebuilds the tuned GEMM
or MoE tables or the MegaMoE profiles unless
`AITER_FLYDSL_AOT_PREBUILD_GEMM=1`, `AITER_FLYDSL_AOT_PREBUILD_MOE=1` or
`AITER_FLYDSL_AOT_PREBUILD_MEGA_MOE=1` asks for it (e.g. for an image whose
cache directory cannot be written at run time). Instead the entries that
pick and launch FlyDSL kernels replay the call their caller really makes
(`aiter/aot/flydsl/call_warm_up.py`). An entry is declared where it is
defined with `@replayed_entry(name, tokens=..., ...)` (a class:
`@replayed_instance`): the fused-MoE entries (`fused_moe`, `_fused_moe_impl`,
`fused_moe_router`, moev2 `fused_moe`, and `fused_moe_op` / `fhmoe_op`
beneath the `fused_moe_` / `fhmoe_` custom ops), `MegaMoEV2`, and the FlyDSL
GEMM entries beneath their routed custom ops.

- **Coupled attention shapes.** The gfx942 and gfx950 FlyDSL forward
  wrappers declare `variants` in place of `tokens`. Their signature retains
  all dimensions, including total Q and both maximum sequence lengths.
  The replay names the captured call first. For common inference layouts
  it then samples Q, KV and batch sizes together up to 32K tokens per
  sequence (or a smaller `AITER_FLYDSL_AOT_WARM_UP_MAX_M`). It uses the
  original dtype, scale, head counts and page layout. The workers build
  each missing entry once. Other supported signatures replay just the
  captured call. A cache hit skips signature capture and replay.
- **torch.compile.** A wrapper does nothing while dynamo traces it (no frame,
  no read of the module's state, so no guard or graph break), so an entry the
  compiled region calls in Python is not warmed up there. What runs at the
  call is the custom op's body, whose own entry warms the call up: the GEMM
  entries, and `fused_moe_op` / `fhmoe_op` for a compiled `fused_moe`.
  `fused_moe_op` and `fhmoe_op` are declared `outermost=True`: inside an entry call (an eager `fused_moe`)
  they note nothing, the outer call's replay covering what they launch.

- **Signature** (`call_signature.py`): every parameter of the entry by
  name, defaults applied, except a declared token count M, plus the device. Tensors
  are recorded by shape (token dimension blanked), dtype, layout, address
  alignment and the weight tags of `TENSOR_ATTRS`, never by data. A value
  outside the supported set (an object, a closure) makes the call
  unreplayable; its launches build what they miss.
- **When.** The entry wrapper only notes the call for the thread. The first
  launch inside it that misses the AOT cache (`FlyDSLAotCache`, or a FlyDSL
  trace/compile on the JIT path) replays the call's signature and waits for
  it, outside the cache's lock. A signature has a per-process lock and a
  per-stamp file lock, so ranks with the same call share one replay;
  concurrent replays of a cache directory are bounded by
  `aot_warm_up.replay_slot`. One deadline (`_TIMEOUT` from the first miss)
  bounds the waits for the per-stamp lock and for a slot; the warm-up is
  skipped, with nothing recorded, when either does not come free in time.
  The replay then has the full `_TIMEOUT` of its own, and one that times
  out leaves a `.failed` file. A MegaMoE instance (`@replayed_instance`)
  captures its constructor's signature and is warmed up the same way, at
  the first launch inside it that misses: an instance whose entries are on
  disk starts no replay.
- **Instance state.** The replay makes the instance from its constructor's
  signature and passes the entry's `load` the state the instance recorded
  (`call_warm_up.note_instance_state`, sorted name/value pairs in the
  signature; none keeps its digest). A MegaMoE instance records
  `shared_in=True` once `prepare_shared_in()` ran (its first call with
  `shared_in`), so `load_mega_moe` builds the shared_in kernel variants of
  an instance that takes them and only those: the new state is a new
  signature, replayed at the instance's next launch that misses, and an
  instance never called with `shared_in` builds none. MoeEngine's
  `mega_moe_v2` segment launches the routes outside the instance, so its
  first call with `shared_in` loads the instance's kernels again
  (`preload_aot_bundles`, inside it): that load is the launch that misses.
- **Replay** (`call_replay.py`, in a process of its own): calls the wrapped
  function under `dry_run` on FakeTensors at every M the runtime may tell
  apart (0-16, powers of two and neighbours up to
  `AITER_FLYDSL_AOT_WARM_UP_MAX_M`, tuned M of the tables the call read,
  padded-M tiers; GEMMs also every tile edge; on gfx1250 a grouped MoE
  call also its route, gather and quantization transitions for its top-k,
  hidden dimension and CU count, `MOE_REPLAY["edges"]`), bisects between M that
  request different kernels, and builds each missing entry once. The
  default bound is eight times the last padded-M tier (1,048,576), for MoE
  and GEMM alike: some 65 points for a MoE call, some 4,400 for a GEMM,
  whose tile edges are every 16 rows up to 16,384 and every 256 up to
  131,072. The replay's log says how many points each round names. A
  `ValueError`/`RuntimeError`/`NotImplementedError` raised by a `raise`
  statement of aiter host code (outside `aiter.aot` and `aiter.jit`) is the
  runtime refusing that M (skipped). The same raised by torch, FakeTensor,
  a C/C++ op or the dry run, and any other error, fails the replay, which
  is then not stamped. Triton launches do nothing in the replay, so the
  FlyDSL launches after a Triton op are reached. Host queries of the live
  device, which the replay hides, take no M: the waiting process asks them
  on its device for the call (`Entry.probes`; for MoE the asm blockscale
  kernel check, `fmoe_fp8_blockscale_g1u1_has_kernel`) and the replay
  answers from that. A query it was not given fails the replay.
- **Files.** A replay that is stamped leaves only its stamp: its lock
  file is removed once the stamp is there, its log after it. A failed one
  keeps its log, which its warning names, and a `.failed` file.
- **Stamp** `warm_up/call-<entry>-<digest>.<deps>.done` holds what the
  replay depended on: the aiter sources it imported, the variables they
  name (with the values of the process that waited for the replay, not the
  replay process's, which differ by design), and the tuned tables it read
  (`call_replay._config_reads`), each with its path and hash. It is reused only while all of them are unchanged. Stamps that no longer
  hold are not removed (another install sharing the cache directory may
  hold under them); a signature keeps its eight most recently used ones.
- **Strict mode.** `AITER_FLYDSL_AOT_STRICT=1` raises `StrictCompileError`
  on any build, trace or compile at a launch inside a warmed-up call (or one
  whose replay failed). Without it a WARNING names such a kernel once.
  Strict mode applies only where the call warm-up is on. FlyDSL has no
  compile hook, so `call_warm_up.watch_flydsl` wraps `JitFunction._trace`
  and `MlirCompiler.compile` in processes that warm calls up.
- **Not replayed:** the trace of a call under `torch.compile` (its custom
  op's entry warms the compiled call up when it runs), calls with the
  gfx1250 EP scatter context (`stage2_scatter`, `ep_source_token_map`),
  calls with no tokens,
  calls of one token with a one-element token argument other than the one
  M is read from (a per-tensor scale cannot be told from a per-token one
  there: the first call of more tokens warms up),
  calls whose tensors are on another device than the current one, and
  launches outside every entry.
- **Serving.** The replay runs at the first launch that misses, on the
  thread of that call, which waits for it (up to the timeout). A server
  should therefore make its warm-up (dummy) run of every shape it serves
  before its collectives run under a timeout, or a rank waiting on its
  replay stalls the others' collectives. A data-parallel rank that runs
  only idle (0-token) steps warms nothing up: it warms up at its first call
  with tokens.
- **Decided once.** Whether entry calls are noted is decided at the first
  entry call of a process, from `AITER_FLYDSL_AOT_WARM_UP` and
  `AITER_FLYDSL_AOT_WARM_UP_SHAPES`: the wrappers read no variable per
  call. A switch set later can still turn a call's warm-up off, but not on.
- **Cap.** A process starts at most 64 replays per entry (signatures found
  stamped do not count); later signatures of that entry are not warmed up
  and a WARNING says so once. Far more would mean a parameter follows M
  without being declared a token one.
- **Variables:** `AITER_FLYDSL_AOT_WARM_UP=0` (all warm-up off),
  `AITER_FLYDSL_AOT_WARM_UP_SHAPES=0` (FMHA, GEMM, MoE and MegaMoE call warm-up
  off),
  `AITER_FLYDSL_AOT_WARM_UP_MAX_M`, `_TIMEOUT` (1800 s), `_RETRY` (3600 s),
  `_JOBS` (workers, default half the CPUs up to 32),
  `AITER_FLYDSL_AOT_STRICT`, `AITER_FLYDSL_AOT_TRACEBACK` (replay prints
  tracebacks).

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
  separates entries in memory only. Anything else raises, because its `repr`
  may hold a memory address and would give every process a different digest.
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
            "kernels/gemm_a8w8_blockscale_8wave_gfx942.py",
            "kernels/gemm_a8w8_blockscale_8wave_gfx950.py",
            "kernels/gemm_a8w8_blockscale_utils.py",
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
| The trace reads state that is neither env nor source | a global set at runtime, a config file, a device property other than arch and CU count, such as the XCD count from `get_num_xcds()` | Put it in `key`. `verify` mode detects it |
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
compiled on (FlyDSL issue 4 in §7), so `_run_compiled` keeps one launcher and
its handles per GPU: the first GPU uses the launcher itself, each further GPU a
copy with empty in-process caches, which reloads the build from FlyDSL's disk
cache (`tensor_shim._launcher_on`). `_compile_and_keep` compiles the same
launchers, and its callers keep one function per GPU. Both launch on the
current GPU, so the caller makes the tensors' GPU current. A device in `key`,
as `gemm_a8w8_blockscale` has, is not needed for this. A loaded entry works on
every device.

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
`flyc.compile` returned and calls it directly (the intranode combine) gets the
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
- Alternating `cuda:0` and `cuda:1` in one process is correct, and so it is
  through the JIT path (§4.3).
- `verify` mode passes on good entries and raises on a tampered `.o`.
- Editing an unrelated kernel file still hits; editing
  `kernels/preshuffle_gemm.py` or the wrapper rebuilds only these entries,
  and restoring it hits the earlier variants with no rebuild.

### 5.2 gfx950: `run_gemm_a8w8_blockscale`

```python
num_xcds = get_num_xcds(device_index=XQ.device.index)
_run_compiled(
    _compile_gemm.lazy(N, K, kernel_name, XQ.device, Out.dtype, num_xcds),
    ...
)
```

`_compile_gemm` (an `aot_factory`) keeps one launcher per device, so the
device is one of its arguments and so in `key`
(memory only; the `.o` is shared). The kernel's workgroup remap is built for
the device's XCD count, which the cache directory's fingerprint does not
cover, so `num_xcds` is an argument too. It is read for `XQ`'s device, by
index; without one, `get_num_xcds()` reads the current HIP device, and a
process using GPUs with different XCD counts could build or look up the entry
for the wrong count. Validated compile-only on gfx942 under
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
| `mxscale_preshuffle_gemm`, `_fused`, `mxscale_preshuffle_splitk_reduce` | `mxscale_preshuffle_kernels.flydsl_mxscale_preshuffle_gemm` (also a4w4) | the launcher's constexprs; `(split_k, tile_m, tile_n, out_dtype)` for the reduce |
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
| `gemm_a16w16_splitk_reduce_gfx950` | the reduction of the BF16 partials of a workspace split-K launch of the default HGEMM | `aot_factory`, keyed by `split_k`; the `specialization_key` is the device |
| `gemm_a16w16_band_gfx950`, `gemm_a16w16_skinny_gfx950` | band and skinny HGEMM | `aot_factory` |
| `gemm_a16w16_small_m_wave`, `gemm_a16w16_small_m_block_mfma` | small-M HGEMM, policies `smw` / `smbm` (gfx942 and gfx950); a row of M > 1 has a second entry for an A whose row stride is not K (kernel name `..._sA`), replayed as a job with `strided_a=True` | `aot_factory` |
| `gemm_a8w8_fp8_8wave`, `gemm_a8w8_int8_4wave` | per-token-per-channel a8w8 | `aot_factory` |
| `mixed_moe_gemm1`, `mixed_moe_gemm2`, `mixed_fhmoe_gemm1`, `mixed_fhmoe_gemm2` | MX 2-stage MoE and FHMoE | `aot_factory` |
| `mxfp4_moe_gemm1` | a4w4 stage 1 | `aot_factory` |
| `mxmoe_gemm2` | MX stage 2 (`mxmoe_dispatcher.get_g2`) | `bind_aot` under `get_g2`'s own key |
| `moe_reduction` | stage-2 reduce | `aot_factory` |
| `moe_clear_incomplete_rows` | A4W4 reduce scratch preparation (`moe_kernels._clear_incomplete_rows`) | `aot_factory` keyed by topk, row length in 32-bit words, local token count mode and device |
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

### 5.5 gfx942 / gfx950: the planner, GDN, conv and attention replays

The replays no build runs (`aiter/aot/flydsl/sources.py`, `WARM_UP_MODULES`;
they run at first use, §4) build these launchers, which now launch through this cache on gfx942
and gfx950:

| Replay | Arch | Cache | Launcher | How |
|---|---|---|---|---|
| `pa_decode_plan` | gfx942, gfx950 | `pa_decode_plan` | `kernels/pa_decode_plan.py:compile_pa_decode_plan` | `aot_factory`, `plan_pa_decode` launches `.lazy(...)` |
| `chunk_gdn_h` | gfx942 | `chunk_gated_delta_h` | `linear_attention_prefill_kernels._get_or_compile_opt` | `aot_factory` + `.lazy`; the flags the caller passes are coerced with `bool()` |
| `chunk_gdn_blocked` | gfx950 | `chunk_gdn_carry` | `linear_attention_prefill_kernels._get_or_compile_chunk_gdn_carry` | `aot_factory` + `.lazy`, keyed by heads, `use_initial_state`, `state_bf16` and `num_xcds` |
| `gdn_fused_prefill` | gfx950 | `gdn_fused_prefill` | `kernels/gdn/gdn_fused_prefill.py:compile_gdn_fused_prefill` | `aot_factory` + `.lazy` |
| `conv` | gfx950 | `conv3d_implicit_gfx950` | `kernels/conv/conv3d_implicit_gfx950.py:compile_conv3d_implicit` | `bind_aot`, keyed by the fields of its `Conv3dImplicitParam`; a variable-resolution kernel leaves `d`/`h`/`w` out and keys the constants it closes over (`_dyn_hw_closure_key`); rerouted |
| `conv` | gfx950 | `conv3d_transpose_ncdhw_ndhwc` | `kernels/conv/conv3d_transpose.py:compile_transpose_ncdhw_ndhwc` | `bind_aot` under `(n, c, BIG)`: `s` is a launch argument, and the kernel bakes only whether `n*c*s` needs 64-bit offsets; rerouted |
| `fmha` | gfx942, gfx950 | `fmha_dense_fwd` | `kernels/fmha_dense_fwd.py:build_dense_fwd` | `aot_factory` + `.lazy`, including the selected tile, layout and feature flags |
| `fmha` | gfx950 | `fmha_dense_long_gfx950` | `kernels/fmha_dense_long_gfx950.py:build_long_fwd` | `aot_factory` + `.lazy` for aligned unmasked long BF16 |
| `fmha` | gfx942, gfx950 | `fmha_varlen_fwd` | `kernels/fmha_varlen_fwd.py:build_varlen_fwd` | `aot_factory` + `.lazy`, including KV layout, tile, split count and flags |
| `fmha` | gfx942, gfx950 | `fmha_batch_prefill_fwd` | `kernels/fmha_batch_prefill_fwd.py:build_batch_prefill` | `aot_factory` + `.lazy`, including page layout, tile, split count and flags |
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

`python -m aiter.aot.flydsl.mega_moe` builds a `MegaMoEV2` per rank of each
profile under `dry_run` and calls its `preload_aot_bundles()`, which preloads
the kernels of its small- and large-input routes. Every launcher it compiles
launches and preloads through this cache:

| Cache | Launcher | How |
|---|---|---|
| `mega_moe_small_m`, `mega_moe_large_m` | `compile_mega_moe_small_m` of `mega_moe_small_m.py`, `compile_mega_moe_large_m` of `mega_moe_large_m.py` | `aot_factory` |
| `mega_moe_mx_quant` | `quant.build_per_1x32_mx_quant_module` (`per_1x32_mx_quant`) | `aot_factory` |

The runtime keeps the `lazy` handles where it kept launchers, and
`preload_aot_bundles()` preloads through the cache (§4.4): in a serving
process it loads every entry without launching. The dispatch and the
`combine()` of the intranode op, which `aiter.dist` uses and no replay
builds, keep their JIT path. The combine's launch geometry comes from a
tuning CSV and the device name; both reach the kernel only as `block_num`
and `warp_num_per_block`, which are in its key. `per_1x32_mx_quant` is also
the internode MegaMoE's quant, which so launches through `mega_moe_mx_quant`
too; an `n` the intranode replay does not build is built at its first launch.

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
| `iod_pack_gfx1250` | `iod_locality.pack` and the gfx1250 MXFP4 MoE replay | `build_pack.lazy()`, device key in memory only. Addresses, E, column and K-block counts, and gate interleaving are runtime arguments. |
| `moe_gather_reduce` | `build_moe_gather_reduce_module` | `aot_factory` on the builder |
| `moe_token_multidest_quant`, `moe_token_multidest_compact_quant` | the multi-destination quant builders of `kernels/moe_fused_route_quant_scatter.py` | `aot_factory` on the builder |
| `moe_topids_to_rows`, `_lds` | the routing builders of `kernels/moe_route_maps.py` | `aot_factory` on the builder |
| `moe_contiguous_psum_remap`, `moe_route_psum_fused` | `kernels/moe_contiguous_psum.py` | `aot_factory` on the builder |
| `moe_scatter_copy_preshuffle_scale`, `moe_apre_quant`, `moe_apre_scatter` | the scale-scatter and pre-shuffled quant builders | `aot_factory` on the builder |

The gfx1250 MXFP4 MoE replay also builds the IOD weight packer. Its
placeholder arguments are used only for compilation. To build just this
entry in a configured gfx1250 build environment, run the following command
with the same cache directory and compiler settings as the serving process.

```bash
COMPILE_ONLY=1 AITER_FLYDSL_AOT_CACHE=1 python -c '
import torch
from aiter.ops.flydsl.kernels.iod.pack import preload_iod_pack
preload_iod_pack(torch.device("cuda"))'
```

The first pack in a new process loads the object. To move that load
before weight preparation, call `preload_iod_pack` with the indexed
device of the destination tensor outside graph capture. The disk entry
is shared across devices with the same fingerprint.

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
on the JIT path. With call warm-up enabled, gfx1250 MegaMoE compiles those
handles at construction, in its process, with the live arena and meta tensors
(`mega_moe_gfx1250/warmup.py`, `tensor_shim.preload_launches`: compile-only,
no launch, no peer memory or collective): the compact plan alignments and
widths, the dispatch schedule, the configured combine wires, the grouped GEMMs
at receive-bucket boundaries (CSV splits and the capacity included) and the
eligible fused stage-1 launchers. Its first eager collective still runs in the
original order on all ranks. Bias dtypes are known only at a forward, so a
biased call compiles its GEMMs at its first eager launch, as before. Nothing
runs per forward. A failed preload is logged once and its kernels compile at
first use; it raises under strict mode, which is a check for one process: the
other EP ranks of a rank that raises wait in their next collective. The S1F
stage-1 plans stay required, as before the warm-up: they must exist before a
graph capture. These launchers, the EP-scatter
grouped GEMMs included, are not AOT entries: each process traces them again
(FlyDSL's disk cache spares their compile).
The activation builders of `moe_kernels.py`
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

### 5.10 gfx942 / gfx950: LayerNorm

| Cache | Launcher | How |
|---|---|---|
| `layernorm` | `kernels/layernorm.py:build_layernorm_module`, launched by `layernorm.py:layernorm_rows` for `layer_norm` and `layernorm2d_fwd` | `aot_factory` on `_layernorm_launcher(n, dtype_str, eps, x_bias, large_batch)`; `specialization_key` is the device |
| `layernorm_add` | `kernels/layernorm.py:build_fused_add_layernorm_module`, launched by `layernorm.py:layernorm_add_rows` for `layernorm2d_fwd_with_add` | `aot_factory` on `_layernorm_add_launcher(n, dtype_str, eps, x_bias)`; `specialization_key` is the device |
| `layernorm_smoothquant` | `kernels/layernorm.py:build_layernorm_smoothquant_module`, launched by `layernorm.py:layernorm_smoothquant_rows` for `layernorm2d_fwd_with_smoothquant` and `layernorm2d_fwd_with_dynamicquant` | `aot_factory` on `_layernorm_smoothquant_launcher(n, dtype_str, eps, x_bias, quant)`; `specialization_key` is the device |
| `layernorm_add_smoothquant` | `kernels/layernorm.py:build_fused_add_layernorm_smoothquant_module`, launched by `layernorm.py:layernorm_smoothquant_rows` for `layernorm2d_fwd_with_add_smoothquant` and `layernorm2d_fwd_with_add_dynamicquant` | `aot_factory` on `_layernorm_add_smoothquant_launcher(n, dtype_str, eps, x_bias, quant)`; `specialization_key` is the device |

The row length, the dtype, `eps`, whether there is an `x_bias` operand and,
for the smoothquant kernels, the output type (`quant`: `"i8"` or `"fp8"`) are
compile-time constants of the kernels, so each combination is one entry; the
row count and each tensor's row stride are launch arguments. On gfx950,
plain 4096-wide rows without input bias use a second cache entry for batches
of at least 1024 rows (`large_batch=True`). This selects two waves per row.
Smaller batches keep four waves per row. Every operand
is a bare pointer, so a launcher knows no layout or dtype: the wrappers check
that each of the `[M, N]` rows is contiguous, the parameters contiguous `[N]`
and the dtypes the ones the key names (an fp8 output is written as bytes)
before they launch.
No replay prebuilds them: there is no table of the row lengths models use,
so the first process to launch one builds it (§4).

Validated on gfx950 (MI355X) and gfx942 (MI308X), FlyDSL 0.5.5. Plain: twelve
entries (`n` 1000, 4096, 4100; fp16 and bf16; with and without `x_bias`).
Fused: sixty entries (the same `n`, dtypes and `x_bias`; `layernorm_add`, and
the two smoothquant caches with an int8 and an fp8 output). In both cases the
first process builds every entry, a second builds none, `verify` passes, and
the outputs of the build, the hit, `verify` and mode `0` are bitwise equal.

### 5.11 gfx942: FP8 block-scale whole MoE

The `flydsl_gfx942_fp8_blockscale` backend
(`fused_moe_fp8_blockscale_gfx942.py`) launches four kernels, each through a
cache of its own. The caches are created in the kernel files
(`kernels/moe_a8w8_blockscale_gfx942/`), on the factories the launches already
called, and the launches pass `.lazy(...)`:

| Cache | Factory | Key |
|---|---|---|
| `moe_gfx942_fp8_blockscale_gateup` | `compile_moe_gateup_a8w8_blockscale_gfx942_lds` | `(inter_dim, hidden_dim, topk, num_experts, activation)` |
| `moe_gfx942_fp8_blockscale_down` | `compile_moe_down_a8w8_blockscale_gfx942_lds` | `(hidden_dim, inter_dim, topk, num_experts, single_store)` |
| `moe_gfx942_fp8_blockscale_route_counts` | `compile_moe_route_counts` | `(topk,)` |
| `moe_gfx942_fp8_blockscale_zero_rows` | `compile_moe_zero_rows` | `(hidden_dim, bounded)` |

The launchers take no constexpr: the token count, the block count and the
BM128 K-loop trip count are `Int32` launch arguments, so `baked` is empty and
an entry serves every token count. `specialization_key` stays the device,
which keys the launcher in memory only. All four declare the kernel directory
as their source; no file in it reads a variable.

`aiter.aot.flydsl.moe` replays the backend's tuned rows
(`impl__flydsl_gfx942_fp8_blockscale__<mode>`) with per-128x128 FP8 weights,
`shuffle_weight` (16, 16) with FP32 `[E, N/128, K/128]` scales: the
`QuantType.per_1x128` recipe of `_caller_inputs`, which the
`impl__flydsl_gfx942__` block-scale rows use too.

Validated on gfx942 (MI300X, FlyDSL 0.5.5):

- The replay of the 12 rows of `a8w8_blockscale_tuned_fmoe_ep8_gfx942.csv`
  (48 jobs) writes 4, 6, 4 and 6 `.o`; a second run writes nothing.
- 16 `fused_moe` calls: each row's shape and token count on rank 0 of 8
  (`expert_mask`, `num_local_tokens`), and per shape one call in which every
  token has one local route. With the replayed directory they load their
  entries and log no missing one. With an empty directory the first process
  builds the 17 entries they use, with one warning per cache, and the next
  process loads them. Under `verify` they pass. In the one-route calls no two
  BF16 atomics meet, and the outputs are bitwise equal to mode `0`, from
  replayed and from launch-built entries alike.
- The 16 calls take 7 s in a fresh process with the entries, 36 s in mode
  `0` with FlyDSL's own cache warm, and 89 s with neither; the process that
  builds the entries takes as long.
- `op_tests/test_moe_blockscale.py` passes under `verify` on that directory.
  Its two shapes of the table load their entries; the first launch of each
  other shape builds its entry.

### 5.12 gfx942: one-launch fp8 block-scale MegaMoE (Qwen3 / Qwen3.5 / Qwen3-Next)

| Cache | Launcher | How |
|---|---|---|
| `mega_moe_gfx942_fp8` | `build()` of `kernels/mega_moe_gfx942_fp8.py` (Qwen3, EP8, <= 128 tokens), `kernels/mega_moe_gfx942_fp8_fly35.py` (Qwen3.5 397B, EP8, <= 128 tokens), `kernels/mega_moe_gfx942_fp8_ag35.py` (every other configuration) | `aot_factory` on `mega_moe_gfx942_fp8._launcher(kernel, build_args, device)` (a JIT launcher per device; on disk the device is only its type); every launch argument is a runtime value, so one entry per (geometry, EP size, token capacity 128 / 512, CUs per XCD), shared by every GPU; `aiter.aot.flydsl.mega_moe_gfx942_fp8` replays `precompile` for the six models x EP 2 / 4 / 8 x 128 / 512 tokens on 38-CU-per-XCD parts (36 entries); other CU counts build theirs at the first launch |

Validated on gfx942 (8x MI300X, FlyDSL 0.6.0): `python -m aiter.aot.flydsl.mega_moe_gfx942_fp8` builds the 36
entries (110 s), then `--check` and `--check` under `AITER_FLYDSL_AOT_CACHE=verify` pass (36 ok, 0 failed, 0 refused);
the multi-GPU test `op_tests/multigpu_tests/test_mega_moe_gfx942_fp8.py` (EP 8 / 4 / 2, 128 and 512 tokens) then runs
on the cached entries.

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
   on the JIT path. Arch and CU count are in the fingerprint; the XCD count is
   not, so a kernel built for `num_xcds` takes it as a factory argument, read
   for the launch's device (`get_num_xcds(device_index=...)`; without an index
   it reads the current one). Declare
   any other variable the kernel's files read in `env`. Tensor rank and unit-stride axis are covered by the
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
path's). Issue 4 is in the JIT path and remains in FlyDSL; `_run_compiled`
works around it (§4.3).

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
   affected. Code that calls `flyc.compile` itself and keeps the handle still
   meets this, also with the device in its own key.

- Nothing garbage-collects old fingerprint directories or source variants
  yet. Build directories (`.tmp-*`) left by a crashed process are removed
  after an hour.
- The prebuild replays tuned CSV rows only. A shape with no tuned row, such
  as a batched mxfp8 GEMM that falls back to its heuristic config, has no
  prebuilt entry: the first process that launches it builds the entry
  (§4); tuning the shape adds it to the prebuild.
- The gfx942 whole-MoE launchers (`moe_gfx942_gemm`,
  `moe_gfx942_sorted_sum`, `moe_gfx942_absmax`, `moe_gfx942_quant_per_tensor`
  and the `moe_gfx942_fp8_blockscale_*` caches of §5.11) are prebuilt for the
  shapes of their tuned rows (`impl__flydsl_*`), which `aiter.aot.flydsl.moe`
  replays. Any other shape is built by the first process that launches it.
- Only the launchers in §5 are converted: those of the AOT replays on gfx942
  and gfx950 (GEMMs, 2-stage MoE, the gfx942 whole MoE, the paged-attention
  planner, the GDN
  prefill kernels, conv3d, the gfx950 FP8 attention and the gfx950
  intranode MegaMoE), the GEMMs and grouped MoE of gfx1250 (§5.8), and the
  QKV front, ring HGEMMs and gfx1250 conv3d (§5.9), and LayerNorm, plain
  and fused (§5.10). Other FlyDSL kernels,
  e.g. the gfx1250, TP and internode MegaMoE, the other attention kernels,
  the a8w4 `comm_fused_moe` and the FlyDSL all-reduce, still trace and
  compile on their first call in each process. The gfx1250 attention kernels need a replay
  that prebuilds them first. (`moe_reduction` is not
  specific to an arch, so a gfx1250 MoE that calls it launches it through the
  cache, and so does `plan_pa_decode` on gfx1250; neither is validated.)
- The call warm-up (§4) covers only the declared entries; a FlyDSL launch
  outside them builds at its launch, and a WARNING names its first build.
- A full gfx950 prebuild (`GPU_ARCHS=gfx950 python -m aiter.aot.flydsl.gemm`,
  24136 rows) writes about 5240 entries, 180 MB, in 15 to 20 minutes. Rows
  tuned for another CU count (e.g. the MiniMax-M3 rows for 128 CUs) go to
  that CU count's fingerprint directory, which a GPU with another count
  does not read.
- `.lock` files, one per digest, are not removed.
