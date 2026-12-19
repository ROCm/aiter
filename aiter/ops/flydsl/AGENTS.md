# Agent instructions: FlyDSL ops

This file is for coding agents, such as Claude Code, Codex and Copilot. It applies
to `aiter/ops/flydsl/`, `aiter/aot/flydsl/` and the FlyDSL op tests. It holds only
what is specific to aiter. The FlyDSL API itself is documented in FlyDSL's skills
(`flydsl-kernel-authoring`, `kernel-code-cleanup`, `api-stability`) at the
version below.

- **FlyDSL version.** Use the version `requirements.txt` pins, not a newer local
  FlyDSL checkout. Check the imported module with
  `python -c 'import flydsl; print(flydsl.__version__, flydsl.__file__)'`.
- **Where code goes.** `@flyc.kernel` code and shared kernel helpers live in
  `aiter/ops/flydsl/kernels/`; launch wrappers, compile helpers and public op
  entry points live in `aiter/ops/flydsl/*.py`; AOT prebuild lists live in
  `aiter/aot/flydsl/`. MoE code has its own packages: wrappers and entries in
  `aiter/ops/flydsl/moe/`, kernels in `aiter/ops/flydsl/kernels/moe/`
  (`sorting/`, `routing/`, `reduce/`, a package per MegaMoE or 2-stage family).
  Their old import paths still resolve (`_backward_compat.py`); aiter imports
  the new ones.
- **Reuse `aiter.ops.flydsl.kernels.tensor_shim`.** Use its `_run_compiled` and
  `ptr_arg` for cached dispatch, pointer extraction and failed-compile cleanup.
  `moe_kernels._run_compiled(exe, args)` is a tuple-argument adapter over it.
  Do not add a second copy in a wrapper module.
- **Compiled-handle caches.** `flyc.compile(exe, *args)` with live device
  arguments compiles and launches once; it does not launch under `COMPILE_ONLY`
  or when any argument is a CPU tensor or placeholder. The returned handle skips
  argument checks: only data pointers, scalars and the stream may change between
  calls, its fast path does not fill in defaulted arguments, and a launch
  failure is printed, not raised. Any cache of handles (`_run_compiled`'s
  `specialization_key`, `FastJitLauncher`) must therefore key the device, each
  tensor's dtype, rank and unit-stride axis, constexprs and mode globals (as
  `kernels/topk/topk_launch.py:_launch_key` does for tensors). Verified on
  FlyDSL 0.4.0 and 0.4.1, MI355X: a handle reused on a view without the
  unit-stride axis it was compiled for writes outside the view, and one reused on
  another device does not launch.
- **AOT cache.** A launch goes through the `export_to_c` cache when its launcher
  factory is an `aot_factory` (or its launcher is bound with `bind_aot`) and the
  wrapper launches `factory.lazy(...)`. Every constexpr is a factory argument or
  in `_run_compiled`'s `specialization_key`. What each cache is built from is
  declared in one table, `aiter/aot/flydsl/sources.py`: every file the kernel's
  code comes from (besides the common sources) and every variable those files
  read; an edit to a file that is not declared leaves stale entries. A prebuild (`COMPILE_ONLY`,
  the replays in `aiter/aot/flydsl`) builds entries, and so does a launch that
  misses one, unless a declared source or variable changed since its process
  imported it (or a source was reloaded, or imported before it could be
  hashed), the cache directory cannot be written, or
  `AITER_FLYDSL_AOT_RUNTIME_BUILD=0`: it then traces on the JIT path, and the
  first such miss logs a warning saying why. A build prebuilds nothing unless
  asked (`AITER_FLYDSL_AOT_PREBUILD_{MEGA_MOE,MOE,GEMM}=1`): a GEMM call, a
  fused-MoE call or a MegaMoE instance replays its own call signature at its
  first launch that misses (`aiter/aot/flydsl/call_warm_up.py`). A new
  public entry that launches FlyDSL kernels is declared with
  `@call_warm_up.replayed_entry(name, tokens=...)` (a class:
  `@replayed_instance`). The replay of another op is listed in `sources.py`
  (`WARM_UP_MODULES`) and run at the first miss
  (`aiter/aot/flydsl/aot_warm_up.py`).
  `AITER_FLYDSL_AOT_STRICT=1` raises on a build inside a warmed-up call.
  All three unless `AITER_FLYDSL_AOT_WARM_UP=0`. Follow
  `.claude/skills/flydsl-aot-export/SKILL.md` to convert or review one;
  `docs/flydsl_aot_cache.md` has the design.
- **Legacy `buffer_ops`.** `aiter/ops/flydsl/kernels/buffer_ops.py` exists for
  older kernels. New code uses FlyDSL buffer tensors and `fx.copy`.
- **Raw ops.** A raw `rocdl`, `llvm`, `arith` or inline-asm call stays only with
  a comment at the call naming the stable API that is missing or slower, backed
  by ISA or benchmark evidence. Prefer typed `fx` operations (`.bitcast(...)`,
  operators, `fx.arith.cmpi`) over raw `arith.*`.
- **Architectures.** aiter targets gfx942, gfx950 and gfx1250; check ISA, MMA
  atoms and LDS sizes against each arch the kernel claims
  (`aiter.jit.utils.chip_info`). Use `get_gfx_runtime()` for dispatch and test
  gates, `get_gfx()` for build-time codegen and AOT.
- **Tests.** Follow `.claude/skills/aiter-op-test/SKILL.md`; extend the existing
  `op_tests/test_<op>.py`.
- **MegaMoE CI budget.** The MegaMoE steps of `.github/scripts/aiter_test.sh`
  (`op_tests/multigpu_tests/test_mega_moe_v2.py --suite ci` and
  `test_mega_moe_tp.py`) must stay under 5 minutes cold on MI355X together. Do
  not add a CI instance, case or shape for a new model, layout or route; cover
  it with a row of an existing instance or replace a row, and keep shapes
  small. A PR that changes either step states both steps' cold time before and
  after.
- **Review checks.** `.github/instructions/aiter-ops-flydsl.instructions.md`.
