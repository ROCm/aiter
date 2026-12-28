# Historical mHC MXFP8-post measurements

The copied-ISA ASM_PS and ASM_NS32 implementations have been removed. Their
mnemonic bodies, dedicated launch adapters and production dispatch registrations
are retired. Normal tiled Mega-MHC calls now use the existing native kernel,
with the original validation, workspace, aliases and MXFP8 numerical rules.

The API-based HIP split3 implementations remain available in
`aiter/ops/flydsl/kernels/mhc_hip_split3.py` and
`aiter/ops/flydsl/mhc_hip_split3.py`. Their accepted N1152/N1280 eager defaults
are unchanged. Other API-based kernels, the original native reference code
objects and the common tensor/stream helpers are retained.

## Archived evidence

The former R36 ASM_PS/ASM_NS32 measurements describe retired copied-ISA code.
They are historical experiments, not performance acceptance for an API-based
FlyDSL replacement. Raw CSV, code-object and IR artifacts remain outside Git at:

`dsv41_flash_infer_all_flydsl/kernel_all_shape_comparison_20261223/parallel5_plan_20261223_r0/results/task1_2_all124_gpu1_20261224_r36/`

`ALL124_COMPARISON_GPU1_R36.csv` SHA256:
`89d39bfe02b1c8f9d624771fd3d6bf40f452dc459e7804ce021de61eb2191a8e`.

Any future replacement must express its computation using the FlyDSL API,
preserve the corresponding main kernel contract and obtain new correctness,
default-path and contemporaneous performance evidence. Each scale's performance
is measured three times and reported as the median, for both FlyDSL and main.
