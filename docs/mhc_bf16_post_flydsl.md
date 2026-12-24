# Complete BF16 post FlyDSL kernels

The complete BF16/post replacements preserve the actual main GPU-kernel
boundary, the ASM29 lower interface, original output allocations, alias rules
and global-token partials. They compile mnemonic source with FlyDSL 0.5.5;
they do not load, link or call the original code objects at runtime.

| Main kernel | FlyDSL kernel | Measured scope |
|---|---|---|
| `mhc_ps_bf16_hp1_ip0_cs2` | `mhc_bf16_post_native_ps_physical29_complete_r12_0` | 116 signatures / 119 execution modes |
| `mhc_ns32_bf16_hp1_ip0_cs2` | `mhc_ns32_bf16_native_raw29_no_grid_r15_0` | N384 eager; N512 eager and cudagraph |
| native HIP BF16 split3 | existing `mhc_pre_hip_bf16_post` | N1152 and N1280 eager; already committed in 7810daa5a |

The fixed-revision paired five-round comparison on e08-1 GPU0 covers all 120
real deduplicated signatures and 124 execution modes. All 124 have numerical
and valid contemporaneous timing evidence. Regression tiers <=15%, <=3%, <=0%
are 124, 124 and 82 respectively; 75 modes reduce wall time by more than 0.1%.
The remaining 42 positive increases belong to PS; the maximum is 0.84934375 us.
These candidate results are not a claim that every production scope beats main.

The default production gate selects all 116 measured PS shapes, including the
three cudagraph scopes N1024, N2048 and N3072, and both NS32 shapes. The current
round follows the requested <=15%, then <=3%, then <=0% coverage policy. The
former >0.1% reduction requirement for default enablement is disabled for this
round; positive increases remain explicitly documented. The gate requires
the original gfx1250/CU256 ASM eligibility, H5120, Sinkhorn20, BF16 post with
learned pre-mix, plain layout and CS2. No tuning environment variable is needed.
The complete measured implementations also remain available through their
ASM29 wrappers for further optimization of the positive-increase scopes.

The PS kernel source SHA256 is
`9320985e64f98660c3e912bd89c757a8c8f807586c77b9b04c923b1daf353c89`;
the NS32 source SHA256 is
`01bf9265132e1c466f17f76977a2cd2910e6d2d8a5fe7c424b933ec4845dd933`.
The complete comparison CSV SHA256 is
`87aaec9475eb856b8536f4dd1fa82e7151931ea9007e85fb21ddce97fd6cf0a5`.
Source and evidence are under the shared workspace directory
`dsv41_flash_infer_all_flydsl/kernel_all_shape_comparison_20261223/parallel5_plan_20261223_r0`.
The result subdirectory is
`results/task1_1_full124_R12_NS15_HIP_e081_gpu0_20261224_r0`.
Large code objects, IR, raw samples and model data are not included in Git.

The original GPU schedules use TDM, WMMA, cluster publication and explicit
register live-ins. Their tested complete inline-assembly boundary is retained:
the former typed multi-component FlyDSL paths did not reproduce the complete
main schedule or its wall time. Independent complete-symbol/CFG, active-field,
argument-layout and normal-runtime evidence accompany both implementations.
The kernarg payload ends at byte 185; the candidate descriptor's 188-byte size
and main's 192-byte size are recorded separately, with no reads of the padding.

Five rounds are the full-scope comparison protocol. Independent 17/31-round
runs are optional stability checks, not an additional mandatory full-scope
acceptance gate. Production integration is checked separately through normal
unset-default public calls, including the original call overhead.
