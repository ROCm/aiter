# gfx1250 Native FP8xFP4 Sparse MLA Reference Prototype

Standalone HIP C++ reference prototype and MI455X (`gfx1250`) benchmark exploring a native FP8xFP4 Sparse MLA path with **2 WGs/CU occupancy** and **zero BF16 fallback**.

> **Status**: Self-contained RFC reference under `op_tests/op_benchmarks/mla_gfx1250_fp8xfp4_ref/`. Does not modify any production build files or existing kernels.

## 1. Disassembly Finding on Shipped `mla_v41.co`

Disassembly of `fused_mla_a8w4_qh64_1tg_16mx4_64nx1_sparse_np_v41.co` (27,786 lines) shows that it dequantizes FP4 KV into BF16 and runs BF16 WMMA at 1 WG/CU:

- `128x v_cvt_scale_pk8_bf16_fp4` + `448x v_wmma_f32_16x16x32_bf16`
- `0x ds_load_tr4_b64`, `0x` TDM (`tensor_load_to_lds`)
- `1,020` VGPRs -> **`1 WG/CU`** occupancy on 256-CU MI455X
- Causes a **`+52.6%` 256-CU tail-wave cliff** between `N=240` (`17.19 us`) and `N=288` (`26.24 us`)

## 2. Prototype Mechanism (`mla_fp8xfp4_gfx1250.hip`)

- **Native sub-byte transpose & FP8xFP4 WMMA**: `384x ds_load_tr4_b64`, `256x ds_load_tr8_b64`, `200x v_wmma_scale16_f32_16x16x128_f8f6f4` (plus an experimental `16x 32x16x128_f4` variant)
- **Hardware TDM indirect gather**: `tensor_load_to_lds` with `m_gather_mode=1, m_pad_enable=1` and full 64-bit KV base addressing
- **Zero BF16 fallback**: `0x BF16 WMMA`, `0x BF16 cvt`
- **2x CU occupancy**: **`2 WGs/CU`** (`__launch_bounds__(128, 2)`, `77.8 KB` LDS)

## 3. MI455X Silicon Measurements (HIP-Graph)

| Metric | Shipped `mla_v41.co` | Native FP8xFP4 Prototype | Notes |
|---|---|---|---|
| ISA matrix & transpose | `128x v_cvt_scale_pk8_bf16_fp4` + `448x BF16 WMMA`, `0x ds_load_tr4_b64`, `0x TDM` | `384x ds_load_tr4_b64`, `256x ds_load_tr8_b64`, `200x v_wmma_scale16_f32_16x16x128_f8f6f4`, TDM gather, `0x BF16 WMMA/cvt` | Fully native FP8xFP4 silicon path |
| Occupancy & LDS | `1 WG/CU` (`1,020` VGPRs) | `2 WGs/CU` (`77.8 KB` LDS) | 2x CU occupancy |
| 256-CU tail-wave scaling (`N=240 -> 288`) | `17.19 -> 26.24 us` (`+52.6%` cliff) | Smooth `+4.6% .. +7.6%` scaling | Eliminates tail-wave cliff |
| HIP-Graph latency (`N=288..336`, `TopK=512`) | `26.24 - 37.2+ us` | `27.16 - 32.77 us` (`27.16-27.32 us` / `30.16-32.77 us` 2-WG/CU) | Up to **`1.23x` faster (`-19%`)**; `42.58 us` (`TopK=1024`), `74.59 us` (`TopK=2048`) |
| Accuracy (`cos_sim` vs FP32 ref) | `0.999612` (`4.48 GB` offset) | `0.999081` (`4.48 GB` `>4 GiB` row `17.5M`), `D=512: 0.999276`, `D=576: 0.999287`, `dropin_v41: 0.999159` | 64-bit KV offset verified |

### Design Notes & Integration Recommendations

1. **Precision recommendation**: The experimental `32x16_f4` PV variant drops cosine similarity to `0.991062` (`~0.9911`). We recommend keeping the **FP8xFP4 (`cos ~ 0.9992`)** path for production quality.
2. **Dispatch / Integration**: For `N <= 240`, shipped `mla_v41.co` ASM remains tighter (`17.19 us` at `N=240`) because it fits within a single 256-CU wave. Two clean paths forward:
   - Fold the **2-WG/CU + native FP8xFP4 (`ds_load_tr4_b64` + `v_wmma_scale16_f32_16x16x128_f8f6f4` + TDM gather)** techniques into the main ASM / FlyDSL Sparse MLA kernel, or
   - Dispatch to a 2-WG/CU native FP8xFP4 kernel at `N > 256` where `1 WG/CU` hits the 256-CU tail-wave cliff.

## 4. Build & Run (MI455X / `gfx1250`)

```bash
# Build shared library
hipcc -O3 -shared -fPIC --offload-arch=gfx1250 -std=c++20 \
    op_tests/op_benchmarks/mla_gfx1250_fp8xfp4_ref/mla_fp8xfp4_gfx1250.hip \
    -o op_tests/op_benchmarks/mla_gfx1250_fp8xfp4_ref/libmla_fp8xfp4_gfx1250.so

# Run 4 GiB offset check + accuracy verification + HIP-Graph benchmark sweep
python3 op_tests/op_benchmarks/mla_gfx1250_fp8xfp4_ref/bench_mla_fp8xfp4_gfx1250.py
```
