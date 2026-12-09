# Running AITER on the gfx1250 FFM emulator

FFM is AMD's CPU model of MI450 (gfx1250). It runs real code objects, so it checks
correctness, not speed (about 5 GFLOP/s of WMMA work on a 48-core host). Everything
below was run with `rocm/composable_kernel:ck_ub24.04_gfx1250_ffm`
(`sha256:2ede8ad2...`, FFM git 55a02ceb, build 909, asic mi450) on AITER main 52e35a6.

## Environment

```bash
export HSA_MODEL_LIB=/libhsakmtmodel.so      # the image ships .so only
export HSA_MODEL_TOPOLOGY=/topology/mi450
export ROCPROFILER_REGISTER_ENABLED=0        # needed with the PyTorch ROCm 7.14 wheel, see below
export GPU_ARCHS=gfx1250                     # otherwise the JIT also targets gfx908 and fails there
```

- The image has no torch. A PyTorch nightly `rocm7.14` wheel works; without
  `ROCPROFILER_REGISTER_ENABLED=0` device init aborts (`agent.cpp: Found 0 rocprofiler
  agents and 2 HSA agents`). With it the profiler is off, so `run_perftest` reports 0 us
  and tests that look up kernels in the trace (e.g. `op_tests/test_f4gemm.py --mode func`)
  fail although the kernel runs.
- The AITER JIT needs `rocm[devel]` and `python -m rocm_sdk init` from the same wheel index,
  and an unversioned `libamdhip64.so` on `LIBRARY_PATH`.

## Debug options

Pass them as `HSA_MODEL_TOML=/ffm_config.toml HSA_MODEL_ARGS=<name>[,<name>]`, names from
the sections of `/ffm_config.toml`.

| option | use |
|---|---|
| `ffm_enable_itrace` (+ `LD_LIBRARY_PATH=/` so `itrace_plugin.so` loads) | per-instruction trace with SGPR/VGPR/LDS reads and writes, written to `hsa_queue.*.itrace` in the cwd (tens of MB per launch) |
| `ffm_force_mem_dep_check` | models `s_wait_*cnt` for async LDS loads; see below |
| `ffm_exec_order_ascending` / `descending` / `random` (+ `ffm_debug_sync_signals`) | wave order; a result that changes with it is a synchronization dependence |

A process that dies on an FFM assertion loses the unflushed part of the itrace of the
waves that were running. Installing a `SIGABRT` handler that scans the aborting
thread's stack finds the SGPR copies the failing instruction read (that is how the
tensor descriptor in ROCm/aiter#9492 was read).

## Known behavior

- Default mode executes some async LDS loads (`tensor_load_to_lds`,
  `global_load_async_to_lds`) in a way that gives wrong rows or NaN for multi-stage
  kernels such as `fmha_fwd_mxfp8_d128` and the D128 bf16 FMHA forward at S > 256, and the
  wrong rows depend on wave order. With `ffm_force_mem_dep_check` the same launches match a
  CPU reference. The option is marked "not fully implemented" and prints
  `using pending data for LDS` for these kernels.
- The ASM bf16 FMHA forward for D64 / D128 aborts with `Tensor Load/Store invalid type 0`
  when `s_opt` has both `reverse_kv` and `double_q` set, which the host launchers do by
  default: ROCm/aiter#9492.
- Correct in default mode: the ASM FMHA backward (`fmha_v3_bwd`), `f4gemm`, FlyDSL
  GEMMs and the CK-tile TDM GEMM (checked against CPU references).
