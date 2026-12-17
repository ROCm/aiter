#include "mha_bwd.h"
#include "aiter_hip_common.h"
#include "asm_fmha_v3_bwd_configs.hpp"
#include <algorithm>
#include <cstdint>
#include <string>

namespace aiter {

std::tuple<int, int> get_padded_hdim(int hdim_q, int hdim_v, std::string arch_id)
{
    if(hdim_q == 192 && hdim_v == 128 && arch_id == "gfx950")
        return std::make_tuple(hdim_q, hdim_v);
        
    if(hdim_q == hdim_v)
    {
        if(hdim_q <= 64)
        {
            return std::make_tuple(64, 64);
        }
        else if(hdim_q <= 128)
        {
            return std::make_tuple(128, 128);
        }
        else if(hdim_q <= 192)
        {
            return std::make_tuple(192, 192);
        }
    }

    return std::make_tuple(hdim_q, hdim_v);
}

std::tuple<std::string, std::string, std::string> get_heuristic_kernel(std::string data_type,
                                                                       std::string arch_id,
                                                                       int seqlen_q,
                                                                       int seqlen_k,
                                                                       int hdim_q,
                                                                       int hdim_v,
                                                                       int mask_type,
                                                                       bool atomic32,
                                                                       int cvt,
                                                                       bool mode,
                                                                       bool det,
                                                                       CFG* pre_cfgs,
                                                                       CFG* cfgs,
                                                                       CFG* post_cfgs)
{
    auto [padded_hdim_q, padded_hdim_v] = get_padded_hdim(hdim_q, hdim_v, arch_id);
    int pddv                            = (padded_hdim_q != hdim_q) || (padded_hdim_v != hdim_v);
    int pssk;
    int ts_kv = 0;

    std::string preProcessingKernelName  = "";
    std::string dQdKdVKernelName         = "";
    std::string postProcessingKernelName = "";

    for(const auto& el : *pre_cfgs)
    {
        if(el.first.find(arch_id) != 0)
            continue;
        const auto& cfg = el.second;

        if((cfg.dtype == data_type) && (cfg.hdim_v == padded_hdim_v) && (cfg.mode == mode))
        {
            preProcessingKernelName = el.first;
            break;
        }
    }

    for(const auto& el : *cfgs)
    {
        if(el.first.find(arch_id) != 0)
        {
            continue;
        }
        const auto& cfg = el.second;

        if((cfg.dtype == data_type) && (cfg.hdim_q == padded_hdim_q) &&
           (cfg.hdim_v == padded_hdim_v) && (cfg.mask == mask_type) && (cfg.atomic32 == atomic32) &&
           ((cfg.bf16_cvt == 3) || (cfg.bf16_cvt == cvt)) &&
           (cfg.mode == mode) && (cfg.det == det))
        {
            int tmp_ts_kv = 0;
            if(ts_kv == 0)
            {
                ts_kv     = cfg.ts;
                tmp_ts_kv = ts_kv;
                if(cfg.atomic32 == 0 &&
                   ((arch_id == "gfx942") || (el.first.find("recompile") != std::string::npos)))
                {

                    tmp_ts_kv = 64;
                }
                pssk = (seqlen_q != seqlen_k) || (seqlen_k % tmp_ts_kv != 0);
            }
            if((cfg.pssk == pssk) && (cfg.pddv == pddv))
            {
                dQdKdVKernelName = el.first;
                break;
            }
            else if((cfg.pssk >= pssk) && (cfg.pddv >= pddv))
            {
                dQdKdVKernelName = el.first;
            }
        }
    }

    if(!post_cfgs)
    {
        return std::make_tuple(preProcessingKernelName, dQdKdVKernelName, postProcessingKernelName);
    }

    for(const auto& el : *post_cfgs)
    {
        if(el.first.find(arch_id) != 0)
            continue;
        const auto& cfg = el.second;

        if((cfg.hdim_q == padded_hdim_q) && (cfg.mode == mode) && (cfg.det == det) &&
           ((cfg.bf16_cvt == 3) || (cfg.bf16_cvt == cvt)))
        {
            if((cfg.dtype == data_type) || (atomic32 == 0))
            {
                postProcessingKernelName = el.first;
                break;
            }
        }
    }
    return std::make_tuple(preProcessingKernelName, dQdKdVKernelName, postProcessingKernelName);
}

float mha_bwd(mha_bwd_args a, const ck_tile::stream_config& s)
{
    float asm_ret = fmha_v3_bwd(a, s);
#if ONLY_FAV3
    return asm_ret;
#else // !ONLY_FAV3
    if(asm_ret != -1)
        return asm_ret;

    if(a.is_group_mode && (a.seqstart_q_ptr == nullptr || a.seqstart_k_ptr == nullptr))
    {
        AITER_LOG_ERROR("mha_bwd: group mode requires seqstart_q_ptr and seqstart_k_ptr");
        return -1;
    }

    if(a.is_group_mode && !a.pinned_host_alloc)
    {
        AITER_LOG_ERROR("mha_bwd: group mode requires pinned_host_alloc callback");
        return -1;
    }

    const fmha_bwd_traits traits{
        a.seqlen_q,
        a.seqlen_k,
        a.batch,
        a.max_seqlen_q,
        a.max_seqlen_k,
        a.hdim_q,
        a.hdim_v,
        a.nhead_q,
        a.nhead_k,
        a.data_type,
        a.is_group_mode,
        static_cast<mask_enum>(a.mask_type),
        static_cast<bias_enum>(a.bias_type),
        a.has_dbias,
        a.has_dropout,
        a.is_store_randval,
        a.is_deterministic,
    };

    fmha_bwd_launcher launcher(traits);
    void* workspace_ptr = a.workspace_alloc(launcher.workspace_size, /*zero_init=*/false);

    // Single call enqueues the full async workspace pipeline on the caller's
    // stream: dq_acc zero (if needed), D2H seqstart (group mode), pack on host,
    // H2D ws metadata. The pinned staging buffer is owned by `launcher` and
    // released by its destructor via a tail hipLaunchHostFunc on the stream.
    launcher.prepare_workspace_async(workspace_ptr,
                                     static_cast<const int*>(a.seqstart_q_ptr),
                                     static_cast<const int*>(a.seqstart_k_ptr),
                                     s,
                                     a.pinned_host_alloc);

    fmha_bwd_args ck_args{
        /* q_ptr              */ a.q_ptr,
        /* k_ptr              */ a.k_ptr,
        /* v_ptr              */ a.v_ptr,
        /* bias_ptr           */ a.bias_ptr,
        /* o_ptr              */ a.o_ptr,
        /* lse_ptr            */ a.lse_ptr,
        /* do_ptr             */ a.do_ptr,
        /* d_ptr              */ a.d_ptr,
        /* rand_val_ptr       */ a.rand_val_ptr,
        /* dq_ptr             */ a.dq_ptr,
        /* dk_ptr             */ a.dk_ptr,
        /* dv_ptr             */ a.dv_ptr,
        /* dbias_ptr          */ a.dbias_ptr,
        /* workspace_ptr      */ workspace_ptr,
        /* sink_ptr           */ a.sink_ptr,
        /* d_sink_ptr         */ a.d_sink_ptr,

        /* seqstart_q_ptr     */ a.seqstart_q_ptr,
        /* seqstart_k_ptr     */ a.seqstart_k_ptr,
        /* seqlen_q_ptr       */ a.seqlen_q_ptr,
        /* seqlen_k_ptr       */ a.seqlen_k_ptr,
        /* cu_seqlen_q_ptr    */ a.cu_seqlen_q_ptr,
        /* cu_seqlen_k_ptr    */ a.cu_seqlen_k_ptr,

        /* seqlen_q           */ a.seqlen_q,
        /* seqlen_k           */ a.seqlen_k,
        /* batch              */ a.batch,
        /* max_seqlen_q       */ a.max_seqlen_q,
        /* max_seqlen_k       */ a.max_seqlen_k,
        /* hdim_q             */ a.hdim_q,
        /* hdim_v             */ a.hdim_v,
        /* nhead_q            */ a.nhead_q,
        /* nhead_k            */ a.nhead_k,
        /* scale              */ a.scale,

        /* stride_q           */ a.stride_q,
        /* stride_k           */ a.stride_k,
        /* stride_v           */ a.stride_v,
        /* stride_bias        */ a.stride_bias,
        /* stride_o           */ a.stride_o,
        /* stride_randval     */ a.stride_randval,
        /* stride_do          */ a.stride_do,
        /* stride_dq          */ a.stride_dq,
        /* stride_dk          */ a.stride_dk,
        /* stride_dv          */ a.stride_dv,
        /* stride_dbias       */ a.stride_dbias,

        /* nhead_stride_q     */ a.nhead_stride_q,
        /* nhead_stride_k     */ a.nhead_stride_k,
        /* nhead_stride_v     */ a.nhead_stride_v,
        /* nhead_stride_bias  */ a.nhead_stride_bias,
        /* nhead_stride_o     */ a.nhead_stride_o,
        /* nhead_stride_randval*/ a.nhead_stride_randval,
        /* nhead_stride_do    */ a.nhead_stride_do,
        /* nhead_stride_lsed  */ a.nhead_stride_lsed,
        /* nhead_stride_dq    */ a.nhead_stride_dq,
        /* nhead_stride_dk    */ a.nhead_stride_dk,
        /* nhead_stride_dv    */ a.nhead_stride_dv,
        /* nhead_stride_dbias */ a.nhead_stride_dbias,

        /* batch_stride_q     */ a.batch_stride_q,
        /* batch_stride_k     */ a.batch_stride_k,
        /* batch_stride_v     */ a.batch_stride_v,
        /* batch_stride_bias  */ a.batch_stride_bias,
        /* batch_stride_o     */ a.batch_stride_o,
        /* batch_stride_randval*/ a.batch_stride_randval,
        /* batch_stride_do    */ a.batch_stride_do,
        /* batch_stride_lsed  */ a.batch_stride_lsed,
        /* batch_stride_dq    */ a.batch_stride_dq,
        /* batch_stride_dk    */ a.batch_stride_dk,
        /* batch_stride_dv    */ a.batch_stride_dv,
        /* batch_stride_dbias */ a.batch_stride_dbias,

        /* window_size_left   */ a.window_size_left,
        /* window_size_right  */ a.window_size_right,
        /* mask_type          */ a.mask_type,
        /* p_drop             */ a.p_drop,
        /* p_undrop           */ a.p_undrop,
        /* drop_seed_offset   */ a.drop_seed_offset,
    };

    return launcher.run(ck_args, s);
#endif
}

float fmha_v3_bwd(mha_bwd_args a, const ck_tile::stream_config& s)
{
    std::string arch_id = get_gpu_arch();
    if((!a.use_asm_v3) || (a.hdim_q % 8 != 0) || (a.hdim_v % 8 != 0) || (a.has_dbias) ||
       (a.bias_type != 0) || (a.has_dropout) || (a.is_deterministic && (arch_id != "gfx1250" && arch_id != "gfx1250-strict")) ||
       ((arch_id != "gfx942") && (arch_id != "gfx950") && (arch_id != "gfx1250")) ||
       (!is_gfx1250_asm_supported()))
    {
        return -1;
    }
    // The asm kernels take no sink, so d_sink would be left unwritten.
    if(a.sink_ptr != nullptr || a.d_sink_ptr != nullptr)
    {
        return -1;
    }
    // gfx942 hdim_q 192 (hdim_v 192 or 128): the hd192 / hd192_128 pssk kernels take precedence
    // over the a32 psskddv ones, which keep hdim_q in (128, 192).  These 7-GEMM (g7) kernels run
    // dK/dV workgroups (4 GEMMs, 128 keys each) and dQ workgroups (3 GEMMs, 128 queries each) in
    // one dispatch and write dq / dk / dv once, without atomics, so they are atomic32 = 0 rows
    // without dq_acc or post kernel.  They write dq with q's strides, whose batch stride only
    // matters in batch mode with batch > 1.  Other hdim_q 192 calls keep the requested kernels:
    // psskddv for a32 at hdim_v 192, none for a16, the g7 rows being the only atomic32 = 0
    // hdim_q 192 ones.
    const bool gfx942_g7_hd192 =
        arch_id == "gfx942" && a.hdim_q == 192 && (a.hdim_v == 192 || a.hdim_v == 128) &&
        a.stride_dq == a.stride_q && a.nhead_stride_dq == a.nhead_stride_q &&
        (a.is_group_mode || a.batch == 1 || a.batch_stride_dq == a.batch_stride_q);
    if(gfx942_g7_hd192)
    {
        a.v3_atomic_fp32 = false;
    }
    else if(arch_id == "gfx942" && a.hdim_q == 192 && !a.v3_atomic_fp32)
    {
        return -1;
    }

    // ASM mask type
    // 0: no mask
    // 1: top-left triangular
    // 2: bottom-right triangular
    // 3: window mask (top-left window on gfx950)
    // 4: bottom-right window mask (gfx950 only)
    // -1: unsupported (e.g., ck generic mask)
    auto asm_mask_type = [&]() {
        if(a.mask_type == static_cast<ck_tile::index_t>(mask_enum::no_mask))
        {
            return 0;
        }
        else if(a.mask_type == static_cast<ck_tile::index_t>(mask_enum::window_generic))
        {
            // CK generic mask isn't supported here
            return -1;
        }
        else
        {
            if(a.window_size_left == -1 && a.window_size_right == 0)
            {
                // Note: this case includes both top-left and bottom-right masks, but they share the same
                // kernel selection logic in bwd since the attention sink isn't supported in bwd yet
                return (a.mask_type == static_cast<ck_tile::index_t>(mask_enum::mask_top_left)) ? 1 : 2;
            }
            else if(a.window_size_left == -1 && a.window_size_right == -1)
            {
                return 0;
            }
            else if(arch_id == "gfx950" &&
                    a.mask_type == static_cast<ck_tile::index_t>(mask_enum::mask_bottom_right))
            {
                return 4;
            }
            else
            {
                return 3;
            }
        }
    };

    auto pre_cfgs    = &cfg_fmha_bwd_odo;
    auto dqdkdv_cfgs = &cfg_fmha_bwd_dqdkdv;
    auto post_cfgs   = [&]() {
        if(arch_id == "gfx950")
        {
            if(a.v3_atomic_fp32)
            {
                return &cfg_fmha_bwd_dq_convert;
            }
            else
            {
                return &cfg_fmha_bwd_dq_shuffle;
            }
        }
        else if (arch_id == "gfx942")
        {
            if(a.v3_atomic_fp32)
            {
                return &cfg_fmha_bwd_dq_convert;
            }
            else
            {
                return static_cast<CFG*>(nullptr);
            }
        } else {
            return &cfg_fmha_bwd_dq_convert; // gfx1250 only support atomic32=1
        }
    }();

    bool need_post_processing =
        ((arch_id == "gfx950") && (a.hdim_q != 64)) || (a.v3_atomic_fp32 == 1) || ((arch_id == "gfx1250" || arch_id == "gfx1250-strict"));

    int mt = asm_mask_type();

    if (mt == -1)
    {
        AITER_LOG_WARNING("fmha_v3_bwd: unsupported mask type for asm kernels.");
        return -1;
    }
    // gfx950 hd256: non-causal and bottom-right causal only
    if(arch_id == "gfx950" && a.hdim_q == 256 && mt != 0 && mt != 2)
    {
        return -1;
    }
    // On gfx942, the a16 (atomic32=0) hd64 / hd128 kernels have no mask_type=2 (bottom-right
    // causal), only mask_type=1 (top-left causal). When seqlen_q == seqlen_k the two masks
    // are mathematically equivalent, so we can safely convert 2 → 1 to hit the
    // existing a16 causal kernels. Group mode is left out: there a batch's seqlen_q and
    // seqlen_k can differ.
    // See config: hsa/gfx942/fmha_v3_bwd/fmha_bwd_dqdkdv.csv
    if(arch_id == "gfx942" && !a.v3_atomic_fp32 && mt == 2 && !a.is_group_mode &&
       a.seqlen_q == a.seqlen_k)
    {
        mt = 1;  // bottom-right → top-left (equivalent when sq == sk)
    }
    // gfx1250 only has bottom-right causal kernels, so the same equivalence runs the other way.
    // Group mode is left out: there a batch's seqlen_q and seqlen_k can differ.
    if((arch_id == "gfx1250" || arch_id == "gfx1250-strict") && mt == 1 && !a.is_group_mode && a.seqlen_q == a.seqlen_k)
    {
        mt = 2;  // top-left → bottom-right (equivalent when sq == sk)
    }

    // The historical bf16_cvt CSV column selects rounding for both dtypes.
    // Match the main and dQ kernels with the same mode.
    const int cvt = arch_id == "gfx942" && a.data_type == "fp16" ? a.v3_fp16_cvt
                                                                 : a.v3_bf16_cvt;
    auto [pre_kernel, dqdkdv_kernel, post_kernel] = get_heuristic_kernel(a.data_type,
                                                                         arch_id,
                                                                         a.seqlen_q,
                                                                         a.seqlen_k,
                                                                         a.hdim_q,
                                                                         a.hdim_v,
                                                                         mt,
                                                                         a.v3_atomic_fp32,
                                                                         cvt,
                                                                         a.is_group_mode,
                                                                         a.is_deterministic,
                                                                         pre_cfgs,
                                                                         dqdkdv_cfgs,
                                                                         post_cfgs);

    if((pre_kernel == "") || (dqdkdv_kernel == ""))
    {
        return -1;
    }
    if(need_post_processing && (post_kernel == ""))
    {
        // gfx1250 dqdkdv only ever writes dq_acc, so dq is unusable without dq_convert.
        if((arch_id == "gfx1250" || arch_id == "gfx1250-strict"))
        {
            return -1;
        }
        need_post_processing = false;
    }

    int ts_odo;
    int ts_kv;
    int ts_dq;
    size_t arg_size;

    AiterAsmKernel* impl_ptr_pre    = nullptr;
    AiterAsmKernel* impl_ptr_dqdkdv = nullptr;
    AiterAsmKernel* impl_ptr_post   = nullptr;
    static SynchronizedCache<std::string_view, AiterAsmKernel> impl_ptr_map;

    auto it_pre = pre_cfgs->find(pre_kernel);
    if(it_pre != pre_cfgs->end())
    {
        const auto& cfg     = it_pre->second;
        const char* name    = cfg.knl_name.c_str();
        const char* co_name = cfg.co_name.c_str();
        ts_odo              = cfg.ts;

        impl_ptr_pre =
            &impl_ptr_map.get_or_create(name, [&]() { return AiterAsmKernel(name, co_name); });
    }
    else
    {
        return -1;
    }

    auto it_dqdkdv = dqdkdv_cfgs->find(dqdkdv_kernel);
    if(it_dqdkdv != dqdkdv_cfgs->end())
    {
        const auto& cfg     = it_dqdkdv->second;
        const char* name    = cfg.knl_name.c_str();
        const char* co_name = cfg.co_name.c_str();
        ts_kv               = cfg.ts;

        impl_ptr_dqdkdv =
            &impl_ptr_map.get_or_create(name, [&]() { return AiterAsmKernel(name, co_name); });
    }
    else
    {
        return -1;
    }

    if(need_post_processing)
    {
        auto it_post = post_cfgs->find(post_kernel);
        if(it_post != post_cfgs->end())
        {
            const auto& cfg     = it_post->second;
            const char* name    = cfg.knl_name.c_str();
            const char* co_name = cfg.co_name.c_str();
            ts_dq               = cfg.ts;

            impl_ptr_post =
                &impl_ptr_map.get_or_create(name, [&]() { return AiterAsmKernel(name, co_name); });
        }
        else
        {
            return -1;
        }
    }

    if(a.v3_api_check)
        return 1;

    fmha_bwd_odo_args odo_args;

    odo_args.ptr_o           = a.o_ptr;
    odo_args.ptr_do          = a.do_ptr;
    odo_args.ptr_d           = a.d_ptr;
    odo_args.Hs_o            = a.nhead_stride_o * 2;
    odo_args.BAs_o           = a.batch_stride_o * 2;
    odo_args.Seqs_o          = a.stride_o * 2;
    odo_args.Hs_do           = a.nhead_stride_do * 2;
    odo_args.BAs_do          = a.batch_stride_do * 2;
    odo_args.Seqs_do         = a.stride_do * 2;
    odo_args.Hs_d            = a.nhead_stride_lsed * 4;
    odo_args.BAs_d           = a.batch_stride_lsed * 4;
    odo_args.Seqs_d          = 1 * 4;
    odo_args.seqlen_q        = a.seqlen_q;
    odo_args.head_dim        = a.hdim_v;
    odo_args.ptr_qseq_padded = a.seqstart_q_ptr;
    odo_args.ptr_qseq =
        (a.cu_seqlen_q_ptr && a.seqstart_q_ptr) ? a.cu_seqlen_q_ptr : a.seqstart_q_ptr;

    auto pre_kernel_launch = [&]() {
        arg_size = sizeof(odo_args);
        int bdx = ((arch_id == "gfx1250" || arch_id == "gfx1250-strict")) ? 128 : 256;
        int gdx = (a.max_seqlen_q + ts_odo - 1) / ts_odo;
        int gdy = a.nhead_q;
        int gdz = a.batch;

        impl_ptr_pre->launch_kernel({&odo_args, &arg_size, gdx, gdy, gdz, bdx, 1, 1, s.stream_id_});
    };

    // ASM dq_accum layout (a.seqlen_q is total_q in group mode):
    //   atomic_fp32 batch:  (1, batch, nhead_q, seqlen_q,             hdim_q)        [fp32]
    //   atomic16    batch:  (1, batch, nhead_q, ceil16(seqlen_q),     pad_hdim_q)    [q-dtype]
    //   atomic_fp32 group:  (1,        nhead_q, total_q,              hdim_q)        [fp32]
    //   atomic16    group:  (1, batch, nhead_q, ceil16(max_seqlen_q), 128)           [q-dtype]
    // gfx1250 dqdkdv derives its layout itself instead of taking strides, in whole 32-row tiles:
    //   gfx1250     batch:  (nsplit, batch, nhead_q, round32(seqlen_q),    hdim_q)  [fp32]
    //   gfx1250     group:  (nsplit,        nhead_q, total_q + 32 * batch, hdim_q)  [fp32]
    // Group mode addresses dq_acc by seqstart_q (the padded prefix sum) like the other tensors,
    // plus one 32-row tile of slack per batch for the swizzled trailing tile, so batch b starts at
    // row seqstart_q[b] + 32 * b. nsplit is 1 unless deterministic, where each dqdkdv workgroup
    // owns one plane and dq_convert folds them in order.
    void* dq_acc_ptr           = nullptr;
    size_t stride_dq_acc       = 0;
    size_t nhead_stride_dq_acc = 0;
    size_t batch_stride_dq_acc = 0;
    size_t dq_acc_element_size = 0;
    size_t dq_acc_rows         = 0;
    size_t dq_acc_plane        = 0; // bytes, also the stride between deterministic planes
    uint32_t nsplit            = 1;

    if(need_post_processing && (arch_id == "gfx1250" || arch_id == "gfx1250-strict"))
    {
        constexpr size_t kTileRows = 32;
        dq_acc_rows         = a.is_group_mode ? a.seqlen_q + kTileRows * a.batch
                                              : (a.seqlen_q + kTileRows - 1) / kTileRows * kTileRows;
        dq_acc_element_size = 4;
        stride_dq_acc       = a.hdim_q;
        nhead_stride_dq_acc = dq_acc_rows * a.hdim_q;
        batch_stride_dq_acc = a.is_group_mode ? 0 : a.nhead_q * nhead_stride_dq_acc;
        dq_acc_plane =
            (a.is_group_mode ? 1 : a.batch) * a.nhead_q * nhead_stride_dq_acc * dq_acc_element_size;

        // dqdkdv computes the bytes of one head plane in 32 bits.
        if(nhead_stride_dq_acc * dq_acc_element_size > UINT32_MAX)
        {
            AITER_LOG_WARNING("fmha_v3_bwd: dq_acc head plane of "
                              << nhead_stride_dq_acc * dq_acc_element_size
                              << " bytes exceeds the 32-bit range the kernel addresses it in");
            return -1;
        }
        if(a.is_deterministic)
        {
            // The shader reaches a plane through a 32-bit stride.
            if(dq_acc_plane > UINT32_MAX)
            {
                AITER_LOG_WARNING("fmha_v3_bwd: deterministic dq_acc plane of "
                                  << dq_acc_plane << " bytes exceeds the 32-bit plane stride");
                return -1;
            }
            const uint32_t kv_blocks = (a.max_seqlen_k + ts_kv - 1) / ts_kv;
            uint32_t want            = a.det_split;
            if(want == 0)
            {
                // Planes are the only parallelism left along kv, so aim at one workgroup per CU.
                const uint32_t wg_per_plane = a.batch * a.nhead_q;
                want = (get_num_cu_func() + wg_per_plane - 1) / wg_per_plane;
                // A causal dqdkdv saturates at half the planes while dq_convert still folds
                // every one of them, so a split capped by the kv blocks is halved. Below 16
                // planes the fold is at its launch floor and the cap is kept.
                if(mt != 0 && want >= kv_blocks && kv_blocks >= 16)
                    want = (kv_blocks + 1) / 2;
            }
            nsplit = std::clamp(want, 1u, std::max(kv_blocks, 1u));
        }

        // ASM kernel atomically accumulates into dq_accum; require zero-init.
        dq_acc_ptr = a.workspace_alloc(nsplit * dq_acc_plane, /*zero_init=*/true);
    }
    else if(need_post_processing)
    {
        dq_acc_element_size = a.v3_atomic_fp32 ? 4 : 2;

        const size_t a16_pad_seq  = (a.max_seqlen_q + 15) / 16 * 16;
        const size_t a16_pad_hdim = a.hdim_q == 192 ? 192 : 128;
        const size_t dq_acc_seq   = a.v3_atomic_fp32 ? a.seqlen_q : a16_pad_seq;
        const size_t dq_acc_hdim  = a.v3_atomic_fp32 ? a.hdim_q : a16_pad_hdim;

        const size_t per_batch_elems = static_cast<size_t>(a.nhead_q) * dq_acc_seq * dq_acc_hdim;
        const size_t effective_batch = (a.is_group_mode && a.v3_atomic_fp32) ? 1 : a.batch;

        stride_dq_acc             = dq_acc_hdim;
        nhead_stride_dq_acc       = dq_acc_seq * dq_acc_hdim;
        batch_stride_dq_acc       = (effective_batch == 1) ? 0 : per_batch_elems;
        const size_t dq_acc_bytes = effective_batch * per_batch_elems * dq_acc_element_size;

        // ASM kernel atomically accumulates into dq_accum; require zero-init.
        dq_acc_ptr = a.workspace_alloc(dq_acc_bytes, /*zero_init=*/true);
    }

    uint32_t gqa_ratio = a.nhead_q/a.nhead_k;
    uint32_t gqa_ratio_magic_const = gqa_ratio > 1 ? (uint32_t)(((1ULL << 32) + gqa_ratio - 1) / gqa_ratio) : 0;

    fmha_bwd_dqdkdv_args dqdkdv_args{};
    dqdkdv_args.ptr_dq     = need_post_processing ? dq_acc_ptr : a.dq_ptr;
    dqdkdv_args.ptr_dk     = a.dk_ptr;
    dqdkdv_args.ptr_dv     = a.dv_ptr;
    dqdkdv_args.ptr_q      = a.q_ptr;
    dqdkdv_args.ptr_k      = a.k_ptr;
    dqdkdv_args.ptr_v      = a.v_ptr;
    dqdkdv_args.ptr_do     = a.do_ptr;
    dqdkdv_args.ptr_lse    = a.lse_ptr;
    dqdkdv_args.ptr_d      = a.d_ptr;
    dqdkdv_args.scalar     = a.scale;
    dqdkdv_args.log2e      = ck_tile::log2e_v<float>;
    dqdkdv_args.ratio      = gqa_ratio;
    dqdkdv_args.seqlen_q   = a.seqlen_q;
    dqdkdv_args.seqlen_k   = a.is_group_mode ? a.max_seqlen_k : a.seqlen_k;
    dqdkdv_args.head_dim_q = a.hdim_q;
    dqdkdv_args.head_dim_v = a.hdim_v;
    dqdkdv_args.nhead_q    = a.nhead_q;
    dqdkdv_args.Ts         = ts_kv * a.stride_k * 2;
    dqdkdv_args.Hs_q       = a.nhead_stride_q * 2;
    dqdkdv_args.BAs_q      = a.batch_stride_q * 2;
    dqdkdv_args.Seqs_q     = a.stride_q * 2;
    dqdkdv_args.Hs_k       = a.nhead_stride_k * 2;
    dqdkdv_args.BAs_k      = a.batch_stride_k * 2;
    dqdkdv_args.Seqs_k     = a.stride_k * 2;
    dqdkdv_args.Hs_v       = a.nhead_stride_v * 2;
    dqdkdv_args.BAs_v      = a.batch_stride_v * 2;
    dqdkdv_args.Seqs_v     = a.stride_v * 2;
    dqdkdv_args.Hs_do      = a.nhead_stride_do * 2;
    dqdkdv_args.BAs_do     = a.batch_stride_do * 2;
    dqdkdv_args.Seqs_do    = a.stride_do * 2;
    dqdkdv_args.Hs_dk      = a.nhead_stride_dk * 2;
    dqdkdv_args.BAs_dk     = a.batch_stride_dk * 2;
    dqdkdv_args.Seqs_dk    = a.stride_dk * 2;
    dqdkdv_args.Hs_dv      = a.nhead_stride_dv * 2;
    dqdkdv_args.BAs_dv     = a.batch_stride_dv * 2;
    dqdkdv_args.Seqs_dv    = a.stride_dv * 2;
    dqdkdv_args.Hs_lsed    = a.nhead_stride_lsed * 4;
    dqdkdv_args.gqa_ratio_magic_const = gqa_ratio_magic_const;

    if(a.cu_seqlen_k_ptr && a.seqstart_k_ptr)
    {
        dqdkdv_args.ptr_kseq_padded = a.seqstart_k_ptr;
        dqdkdv_args.ptr_kseq        = a.cu_seqlen_k_ptr;
    }
    else
    {
        dqdkdv_args.ptr_kseq        = a.seqstart_k_ptr;
        dqdkdv_args.ptr_kseq_padded = a.seqstart_k_ptr;
    }

    if(a.cu_seqlen_q_ptr && a.seqstart_q_ptr)
    {
        dqdkdv_args.ptr_qseq_padded = a.seqstart_q_ptr;
        dqdkdv_args.ptr_qseq        = a.cu_seqlen_q_ptr;
    }
    else
    {
        dqdkdv_args.ptr_qseq        = a.seqstart_q_ptr;
        dqdkdv_args.ptr_qseq_padded = a.seqstart_q_ptr;
    }
    dqdkdv_args.max_seqlen_dq = a.v3_atomic_fp32 ? a.max_seqlen_q : (a.max_seqlen_q + 15) / 16 * 16;
    if((arch_id == "gfx1250" || arch_id == "gfx1250-strict"))
    {
        dqdkdv_args.max_seqlen_dq = dq_acc_rows;
        dqdkdv_args.nsplit        = a.is_deterministic ? nsplit : 0;
        dqdkdv_args.split_stride  = a.is_deterministic ? dq_acc_plane : 0;
    }

    if(arch_id == "gfx950" && (mt == 3 || mt == 4))
    {
        // the gfx950 window kernels take the FA style left/right (negative is unbounded) and
        // align the window to each batch themselves
        dqdkdv_args.mask_y = a.window_size_left;
        dqdkdv_args.mask_x = a.window_size_right;
    }
    else if(mt == 3)
    {
#if !ENABLE_CK
        bool is_top_left = (a.mask_type == static_cast<int>(mask_enum::mask_top_left) ||
                            a.mask_type == static_cast<int>(mask_enum::window_generic));
        auto [mask_y, mask_x] = compute_mask_coordinates(
            a.window_size_left, a.window_size_right, 0,
            a.seqlen_q, a.seqlen_k, is_top_left);
        dqdkdv_args.mask_y = mask_y;
        dqdkdv_args.mask_x = mask_x;
#else
        auto sink_size    = 0;
        auto generic_mask = ck_tile::make_generic_attention_mask_coordinates_from_lr_window(
            a.window_size_left,
            a.window_size_right,
            sink_size,
            a.seqlen_q,
            a.seqlen_k,
            (a.mask_type == static_cast<ck_tile::index_t>(mask_enum::mask_top_left) ||
             a.mask_type == static_cast<ck_tile::index_t>(mask_enum::window_generic)));
        dqdkdv_args.mask_y = generic_mask.at(ck_tile::number<0>{});
        dqdkdv_args.mask_x = generic_mask.at(ck_tile::number<1>{});
#endif
    }

    if(gfx942_g7_hd192 && a.is_group_mode)
    { // the g7 kernels size their job lists from seqlen_q / seqlen_k
        dqdkdv_args.seqlen_q = a.max_seqlen_q;
        dqdkdv_args.seqlen_k = a.max_seqlen_k;
    }

    auto dqdkdv_kernel_launch = [&]() {
        arg_size = sizeof(dqdkdv_args);
        int bdx = ((arch_id == "gfx1250" || arch_id == "gfx1250-strict")) ? 128 : (a.hdim_q == 256 ? 512 : 256);
        int gdx = (a.max_seqlen_k + ts_kv - 1) / ts_kv;
        if (arch_id == "gfx950" && a.hdim_q == 256) {
            int gdx_q = (a.max_seqlen_q + ts_kv - 1) / ts_kv;
            gdx = std::max(gdx, gdx_q);
        }
        int gdy = a.nhead_q;
        int gdz = a.batch;

        if(a.is_deterministic)
        { // each workgroup walks its own share of the kv blocks
            gdx = nsplit;
        }
        else if(((mt == 1) || (mt == 2)) && !(arch_id == "gfx950" && a.hdim_q == 256))
        { // mask kb
            gdx = (gdx + 1) / 2;
        }
        if(gfx942_g7_hd192)
        { // ceil(max_seqlen_k / 128) dK/dV + ceil(max_seqlen_q / 128) dQ ranks per (head, batch).
          // Rank-major (nhead_q, batch, ranks) hands the longest jobs out first.  Once one batch
          // alone fills the GPU, batch-major (nhead_q * ranks, batch, 1) keeps the running
          // workgroups on a few sequences whose Q / K / V / dO stay in L2 / MALL.  The kernel
          // reads either as head = x % nhead_q, rank = z + x / nhead_q (fp32, exact below 2^22).
            const int ranks =
                (a.max_seqlen_k + ts_kv - 1) / ts_kv + (a.max_seqlen_q + ts_kv - 1) / ts_kv;
            const bool batch_major = a.batch > 1 &&
                                     4 * a.nhead_q * ranks >= 5 * get_num_cu_func() &&
                                     a.nhead_q * ranks < (1 << 22);
            gdx = batch_major ? a.nhead_q * ranks : a.nhead_q;
            gdy = a.batch;
            gdz = batch_major ? 1 : ranks;
        }
        if(arch_id == "gfx1250" || arch_id == "gfx1250-strict")
        { // The batch-mode kernels deal their workgroups out to the XCDs: they map the launch
          // index to a work item and split it back with gdx and nhead_q, so gdy has to stay
          // nhead_q. mask_x = 0 keeps launch order; the other gfx1250 kernels read neither slot.
            dqdkdv_args.mask_x = gdx;
            dqdkdv_args.mask_y = gdx * gdy * gdz;
        }

        impl_ptr_dqdkdv->launch_kernel(
            {&dqdkdv_args, &arg_size, gdx, gdy, gdz, bdx, 1, 1, s.stream_id_});
    };

    if(!need_post_processing)
    {
        return ck_tile::launch_kernel(
            s,
            [=](const ck_tile::stream_config& s_) { pre_kernel_launch(); },
            [=](const ck_tile::stream_config& s_) { dqdkdv_kernel_launch(); });
    }

    fmha_bwd_post_kernel_args post_args{};

    post_args.ptr_dq_acc      = dq_acc_ptr;
    post_args.ptr_dq          = a.dq_ptr;
    post_args.Hs_dq_acc       = nhead_stride_dq_acc * dq_acc_element_size;
    post_args.BAs_dq_acc      = batch_stride_dq_acc * dq_acc_element_size;
    post_args.Seqs_dq_acc     = stride_dq_acc * dq_acc_element_size;
    post_args.Hs_dq           = static_cast<uint64_t>(a.nhead_stride_dq) * 2;
    post_args.BAs_dq          = static_cast<uint64_t>(a.batch_stride_dq) * 2;
    post_args.Seqs_dq         = a.stride_dq * 2;
    post_args.seqlen_q        = a.seqlen_q;
    post_args.head_dim        = a.hdim_q;
    post_args.ptr_qseq_padded = a.seqstart_q_ptr;
    post_args.ptr_qseq =
        (a.cu_seqlen_q_ptr && a.seqstart_q_ptr) ? a.cu_seqlen_q_ptr : a.seqstart_q_ptr;
    if((arch_id == "gfx1250" || arch_id == "gfx1250-strict"))
    {
        post_args.max_seqlen_dq = a.max_seqlen_q;
        post_args.nsplit        = a.is_deterministic ? nsplit : 0;
        post_args.split_stride  = a.is_deterministic ? dq_acc_plane : 0;
    }

    auto post_kernel_launch = [&]() {
        arg_size = sizeof(post_args);
        int bdx = ((arch_id == "gfx1250" || arch_id == "gfx1250-strict")) ? 128 : 256;
        int gdx = (a.max_seqlen_q + ts_dq - 1) / ts_dq;
        int gdy = a.nhead_q;
        int gdz = a.batch;

        impl_ptr_post->launch_kernel(
            {&post_args, &arg_size, gdx, gdy, gdz, bdx, 1, 1, s.stream_id_});
    };
    return ck_tile::launch_kernel(
        s,
        [=](const ck_tile::stream_config& s_) { pre_kernel_launch(); },
        [=](const ck_tile::stream_config& s_) { dqdkdv_kernel_launch(); },
        [=](const ck_tile::stream_config& s_) { post_kernel_launch(); });
}

} // namespace aiter
