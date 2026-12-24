# Complete mHC MXFP8-post production defaults from the R36 sweep

These sources preserve task1.2 only: `has_post=true`, `quantize=true`, hidden
width5120,20 Sinkhorn iterations, and the model's BF16 preshuffled inputs.
The full kernel includes post/projection/normalize/gates/Sinkhorn, MXFP8
encoding and scale output. Native code objects are audit references only;
the saved kernels compile mnemonic source through FlyDSL and do not load or
call the native code object.

## Saved source and lower calls

| Family | Kernel module | Lower-call module | Recorded scope |
|---|---|---|---|
| ASM_PS | `aiter/ops/flydsl/kernels/mhc_ps_mxfp8_full.py` | `aiter/ops/flydsl/mhc_ps_mxfp8_full.py:main_asm_physical29_launch` |119 real modes, N640..N16384 |
| ASM_NS32 | `aiter/ops/flydsl/kernels/mhc_ns32_mxfp8_full.py` | `aiter/ops/flydsl/mhc_ns32_mxfp8_full.py:main_asm_packed_launch` | N384 eager, N512 eager/cudagraph |
| HIP_split3 | Existing `aiter/ops/flydsl/kernels/mhc_hip_split3.py` | Existing `aiter/ops/flydsl/mhc_hip_split3.py` | N1152/N1280 eager |

Normal `mega_mhc(...)` calls select the measured PS/NS32 implementations for
the recorded MXFP8-post scopes on gfx1250 CU256/XCC8. This needs no tuning
environment flag. The existing N1152/N1280 eager HIP split3 defaults remain
the same. Unknown shapes, BF16 output, nopost, identity-pre and unsupported
device/layout configurations follow the existing dispatch.
The lower-call functions and their marshalling helpers have the same AST as
the tested adapters. Only module resolution is changed to package-relative
imports with a cached `get_gfx_runtime()` gate. They expect the normal main
public-call validation and workspace preparation. Pointer lifetimes, alias
rules,29 arguments, stream and the shared `tensor_shim._run_compiled` path are
preserved. PS retains the explicit `assumed_align=1` pointer construction.
No experiment loader, absolute packet path, observer preload or data file is
needed by these modules. The optional observation hooks are unset by default.

The kernel modules are byte-identical copies of the measured sources. Their
raw LLVM/inline-asm boundary is intentionally retained: replacements using
typed `fx.gemm` and `fx.copy` have not been validated for the complete native
register, kernarg-preload, barrier and fused quantization schedule.
The full-contract native-copy work and the actual CO/ABI/numerical
audits supplied the evidence for retaining this boundary. No change to that
schedule or to its numerical rules is made in this source-saving commit.

## Evidence and remaining acceptance

The R36 sweep ran on e08-1 physical GPU1 with `HIP_VISIBLE_DEVICES=1`, the
`hyg_dsv41_allflydsl_opt_20261221` container, and stock FlyDSL0.5.5 at
`/tmp/ep4-flydsl055`. The independent comparison is against the corresponding
native main dispatch. Eager records complete public-call wall time; cudagraph
records the actual captured GPU call. JIT/cold calls are recorded separately.

| Family | Valid modes | Regression <=15% | Regression <=3% | Regression <=0% | Reduction >0.1% |
|---|---:|---:|---:|---:|---:|
| ASM_PS |119|119|119|85|69|
| ASM_NS32 |3|3|3|3|3|
| HIP_split3 |2|2|2|2|2|
| Total |124|124|124|90|74|

These are paired5 screening results. Production selection follows the model
scope's current <=3% coverage target; independent PS/NS32 17/31-round formal
performance acceptance remains pending. There is no universal reduction
>0.1% admission gate; that column remains descriptive. The existing HIP two-mode
default was already verified with17/31 rounds and committed in
`7810daa5a3e6ab56a18939a8611acef16b859379`; it is not changed here.
The34 positive-increase modes remain optimization work, even though all124
modes currently satisfy the15% and3% coverage thresholds.

The measured source SHA256 values are:

- PS kernel: `9d52234ff262bf63a201cba42fec922825146baf7cfd78340fd9968a155f7c16`.
- PS original lower adapter: `c0e99358904a039fa34d31f6cfa5f86376ccb9ad5ec651d778d9374efa2eee26`.
- PS CO: `519f5d08646ae2f0e8d97e9d64729cb1ffe2a85a892c3a277eb492583425a459`.
- NS32 kernel: `6daaf62672310eecd8bf4bc012215a9b9fa2770d5a9958e68c6003355fd2a823`.
- NS32 original lower adapter: `3825fd07f672d0e93d598bdb06b154c63f6ec2676abad590f930ea3c2b5dde60`.
- NS32 CO: `89896d50fb4fd8d6f8e15d2992ac09bb886a084d084f76a2b9b9304d7f6d88ea`.

Native ASM29 has a192-byte argument record. The NS32 compiler metadata reports
188 bytes and passes29 separate `kernelParams` slots; no total runtime buffer
length is observable for that API. The old strict192, byte-identity and
full-physical-ABI flags remain false. The fixed functional-contract review,
unused-tail proof and runtime observation must be used alongside those facts;
metadata188 must not be relabeled as an observed188-byte runtime buffer.

The full CSV and raw artifacts remain outside Git under the shared directory:

`dsv41_flash_infer_all_flydsl/kernel_all_shape_comparison_20261223/parallel5_plan_20261223_r0/results/task1_2_all124_gpu1_20261224_r36/`

The `ALL124_COMPARISON_GPU1_R36.csv` SHA256 is
`89d39bfe02b1c8f9d624771fd3d6bf40f452dc459e7804ce021de61eb2191a8e`.
Source-saving validation must not be reported as a new GPU benchmark result.

## Default-path verification

The integration keeps the kernel modules byte-identical to the R36 sweep
and preserves both lower-call bodies, output allocation, native scratch,
29-slot order, aliases and MXFP8 rounding rules. Verification exercises
normal public calls with tuning environment flags unset, including the
captured eager/cudagraph modes, and the original independent mHC oracle.
A default-path correctness run is separate from the R36 paired5 timings.
