// SPDX-License-Identifier: MIT
// Host side of the gfx1201 folded-fp8 GEMM: a single ctypes-friendly entry that
// hides the split-K workspace plumbing.  The kernel itself lives in opus_gemm_gfx1201.cu and
// is compiled in RTC mode (-D__HIPCC_RTC__, no HIP runtime), so it exposes plain C symbols that
// this translation unit links against.
#include <hip/hip_runtime.h>

#include <cstddef>

// ctypes loads these by name, so they must stay visible even if the build hides symbols.
#define AITER_EXPORT extern "C" __attribute__((visibility("default")))

extern "C" int bs_gemm_launch(const void*, const void*, const void*, const void*, void*,
                              int, int, int, int, int, int, void*, int,
                              float*, int*, void*, int);
extern "C" void bs_gemm_reduce(const void*, void*, long, int, int, void*);
extern "C" int bs_gemm_recommend_split(int, int, int, int);
extern "C" int bs_gemm_recommend_wpack(int, int, int);
extern "C" int bs_gemm_recommend_cfg(int, int, int, int, int, int);
extern "C" int bs_fold_scale(const void*, const void*, void*, long, int, int, int, int, float*, void*);
extern "C" long bs_fold_grid(long);

// workspace: nullptr when split == 1, else an fp32 buffer of at least split*M*N floats.
// Returns the split-K count actually used (>=1), or negative on error.
AITER_EXPORT int gfx1201_gemm_a8w8_blockscale(
    const void* X, const void* W, const void* XS, const void* WS, void* Y,
    void* workspace, int M, int N, int K, int out_dtype, int cfg_id, void* stream,
    int split_k_hint)
{
    const int split = (split_k_hint > 0) ? split_k_hint
                                         : bs_gemm_recommend_split(M, N, K, cfg_id);
    if (split <= 1) {
        const int rc = bs_gemm_launch(X, W, XS, WS, Y, M, N, K, out_dtype, 0, cfg_id, stream,
                                      1, nullptr, nullptr, nullptr, 1);
        return rc == 0 ? 1 : rc;
    }
    if (workspace == nullptr) return -3;   // caller must size the fp32 partial buffer
        // split == 2: the last block of each tile reduces in-kernel, so no reduce kernel is
    // launched.  split >= 4 keeps the fp32 partials + separate reduce kernel: the in-kernel
    // loop has to walk every slice and measured slower there.
    // The in-kernel fixup (out_dtype 5) writes bf16 unconditionally, so only bf16 can use
    // it; fp16 goes through the fp32 partials + reduce kernel, which handles both.
    if (split == 2 && out_dtype == 1) {
        int rc = bs_gemm_launch(X, W, XS, WS, workspace, M, N, K, 5, 0, cfg_id, stream,
                                split, nullptr, nullptr, Y, 1);
        return rc != 0 ? rc : split;
    }
    int rc = bs_gemm_launch(X, W, XS, WS, workspace, M, N, K, 3, 0, cfg_id, stream,
                            split, nullptr, nullptr, nullptr, 1);
    if (rc != 0) return rc;
    bs_gemm_reduce(workspace, Y, (long)M * (long)N, split, out_dtype, stream);
    return split;
}

AITER_EXPORT int gfx1201_gemm_a8w8_blockscale_recommend_split(int M, int N, int K, int cfg_id) {
    return bs_gemm_recommend_split(M, N, K, cfg_id);
}
AITER_EXPORT int gfx1201_gemm_a8w8_blockscale_recommend_wpack(int M, int N, int K) {
    return bs_gemm_recommend_wpack(M, N, K);
}
// The tile the launcher resolves to for this shape, or negative on a rejected shape.  Used to fill
// kernelId in the tuned tables and, at runtime, to let the table short-circuit the heuristics.
AITER_EXPORT int gfx1201_gemm_a8w8_blockscale_recommend_cfg(int M, int N, int K, int cfg_id,
                                                            int split_k) {
    return bs_gemm_recommend_cfg(M, N, K, cfg_id, 0, split_k);
}

AITER_EXPORT long gfx1201_fold_grid(long nvec) { return bs_fold_grid(nvec); }

AITER_EXPORT int gfx1201_fold_scale(const void* t, const void* s, void* o, long rows, int K,
                                   int blk, int blk_rows, int nblk_k, float* amax,
                                   void* stream)
{
    return bs_fold_scale(t, s, o, rows, K, blk, blk_rows, nblk_k, amax, stream);
}

// trivial entry so the Python side can force the JIT build without a tensor-marshalling call
AITER_EXPORT int gfx1201_gemm_a8w8_blockscale_require_build(int x) { return x == 0 ? 0 : x; }
