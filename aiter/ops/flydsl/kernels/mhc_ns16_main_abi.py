# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Complete NS16 main ASM29 contract compiled independently by FlyDSL.

The source preserves the native projection, delayed post, collapse, RMS,
Sinkhorn and optional MXFP8 work in one GPU entry. Native CO is never loaded by
this module. Mnemonics reproduce the historical shipped kernels; the high
VGPR banks, TDM descriptors and cluster publication have no equivalent single
typed FlyDSL operation. See the source manifest and CDNA5 ISA sections 5.6.6,
7.12 and 10 for the required complete schedule and resource/ABI audit.
"""
from functools import cache
import re
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr.typing import T
from ._mhc_ns16_contract_source import BODY, NATIVE_SOURCE_MANIFEST

MAIN_FIELDS = ('residual', 'sublayer', 'post_mix', 'comb_mix', 'pre_mix', 'fn_packed', 'tokens', 'split_arg', 'residual_out', 'post_out', 'comb_out', 'layer_input', 'next_pre', 'hc_scale', 'hc_base', 'norm_weight', 'partials', 'counters', 'hidden_arg', 'rms_eps', 'pre_eps', 'sinkhorn_eps', 'post_mult', 'norm_eps', 'sinkhorn_repeat', 'tail_token0', 'quant_out', 'quant_scale', 'scale_row_major')
MAIN_FIELD_KINDS = ('pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'int32_t', 'int32_t', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'int32_t', 'float', 'float', 'float', 'float', 'float', 'int32_t', 'int32_t', 'pointer', 'pointer', 'uint8_t')
NATIVE_LDS_BYTES = 295680
NATIVE_VGPRS = 912
CONSTRAINTS = '=&{s[0:1]},=&{v0},=&{s[2:3]},=&{s[4:5]},=&{s[6:7]},=&{s[8:9]},=&{s[10:11]},=&{s[12:13]},=&{s14},=&{s15},=&{s[16:17]},=&{s[18:19]},=&{s[20:21]},=&{s[22:23]},=&{s[24:25]},=&{s[26:27]},=&{s[28:29]},=&{s[30:31]},=&{s102},=&{V[908:911]},0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,~{v4},~{v5},~{v6},~{v7},~{s32},~{s33},~{s34},~{s35},~{s36},~{s37},~{s38},~{s39},~{s40},~{s41},~{s42},~{s43},~{s44},~{s45},~{s46},~{s47},~{s48},~{s49},~{s50},~{s51},~{s52},~{s53},~{s54},~{s55},~{s56},~{s57},~{s58},~{s59},~{s60},~{s61},~{s62},~{s63},~{s64},~{s65},~{s66},~{s67},~{s68},~{s69},~{s70},~{s71},~{s72},~{s73},~{s74},~{s75},~{s76},~{s77},~{s78},~{s79},~{s80},~{s81},~{s82},~{s83},~{s84},~{s85},~{s86},~{s87},~{s88},~{s89},~{s90},~{s91},~{s92},~{s93},~{s94},~{s95},~{s96},~{s97},~{s98},~{s99},~{s100},~{s101},~{s103},~{s104},~{s105},~{v1},~{v2},~{v3},~{v8},~{v9},~{v10},~{v11},~{v12},~{v13},~{v14},~{v15},~{v16},~{v17},~{v18},~{v19},~{v20},~{v21},~{v22},~{v23},~{v24},~{v25},~{v26},~{v27},~{v28},~{v29},~{v30},~{v31},~{v32},~{v33},~{v34},~{v35},~{v36},~{v37},~{v38},~{v39},~{v40},~{v41},~{v42},~{v43},~{v44},~{v45},~{v46},~{v47},~{v48},~{v49},~{v50},~{v51},~{v52},~{v53},~{v54},~{v55},~{v56},~{v57},~{v58},~{v59},~{v60},~{v61},~{v62},~{v63},~{v64},~{v65},~{v66},~{v67},~{v68},~{v69},~{v70},~{v71},~{v72},~{v73},~{v74},~{v75},~{v76},~{v77},~{v78},~{v79},~{v80},~{v81},~{v82},~{v83},~{v84},~{v85},~{v86},~{v87},~{v88},~{v89},~{v90},~{v91},~{v92},~{v93},~{v94},~{v95},~{v96},~{v97},~{v98},~{v99},~{v100},~{v101},~{v102},~{v103},~{v104},~{v105},~{v106},~{v107},~{v108},~{v109},~{v110},~{v111},~{v112},~{v113},~{v114},~{v115},~{v116},~{v117},~{v118},~{v119},~{v120},~{v121},~{v122},~{v123},~{v124},~{v125},~{v126},~{v127},~{v128},~{v129},~{v130},~{v131},~{v132},~{v133},~{v134},~{v135},~{v136},~{v137},~{v138},~{v139},~{v140},~{v141},~{v142},~{v143},~{v144},~{v145},~{v146},~{v147},~{v148},~{v149},~{v150},~{v151},~{v152},~{v153},~{v154},~{v155},~{v156},~{v157},~{v158},~{v159},~{v160},~{v161},~{v162},~{v163},~{v164},~{v165},~{v166},~{v167},~{v168},~{v169},~{v170},~{v171},~{v172},~{v173},~{v174},~{v175},~{v176},~{v177},~{v178},~{v179},~{v180},~{v181},~{v182},~{v183},~{v184},~{v185},~{v186},~{v187},~{v188},~{v189},~{v190},~{v191},~{v192},~{v193},~{v194},~{v195},~{v196},~{v197},~{v198},~{v199},~{v200},~{v201},~{v202},~{v203},~{v204},~{v205},~{v206},~{v207},~{v208},~{v209},~{v210},~{v211},~{v212},~{v213},~{v214},~{v215},~{v216},~{v217},~{v218},~{v219},~{v220},~{v221},~{v222},~{v223},~{v224},~{v225},~{v226},~{v227},~{v228},~{v229},~{v230},~{v231},~{v232},~{v233},~{v234},~{v235},~{v236},~{v237},~{v238},~{v239},~{v240},~{v241},~{v242},~{v243},~{v244},~{v245},~{v246},~{v247},~{v248},~{v249},~{v250},~{v251},~{v252},~{v253},~{v254},~{v255},~{scc},~{vcc},~{exec},~{memory}'
RESULT_TYPE = '!llvm.struct<(i64, i32, i64, i64, i64, i64, i64, i64, i32, i32, i64, i64, i64, i64, i64, i64, i64, i64, i32, vector<4xi32>)>'

def _pointer_bits(value):
    return fx.Int64(fx.ptrtoint(value)).ir_value()

def _kernarg_pointer():
    # The original SMEM loads consume the tail of the same raw29 payload.
    value = llvm.call_intrinsic(ir.Type.parse('!llvm.ptr<4>'),
                                'llvm.amdgcn.kernarg.segment.ptr', [], [], [])
    return llvm.PtrToIntOp(T.i64, value).result

def _native_function_attributes():
    owner = ir.InsertionPoint.current.block.owner
    assert owner.operation.name == 'gpu.func'
    assert len(owner.regions[0].blocks[0].arguments) == 29
    owner.attributes['arg_attrs'] = ir.ArrayAttr.get([
        ir.DictAttr.get({'llvm.inreg': ir.UnitAttr.get()}) if i < 16 else ir.DictAttr.get({})
        for i in range(29)])
    owner.attributes['llvm.denormal_fpenv'] = ir.Attribute.parse(
        '#llvm.denormal_fpenv<default_output_mode = preservesign, '
        'default_input_mode = preservesign, float_output_mode = preservesign, '
        'float_input_mode = preservesign>')
    # The high fixed ASM output requires the explicit gfx1250 subarchitecture.
    # Preserve every other target option and the stock compiler pipeline.
    gpu_module = owner.operation.parent
    assert gpu_module.name == 'gpu.module'
    targets = []
    for attribute in ir.ArrayAttr(gpu_module.attributes['targets']):
        text = str(attribute)
        assert text.startswith('#rocdl.target<') and 'gfx1250' in text
        assert 'triple =' not in text, text
        text = text.replace('<', '<triple = "amdgpu12.50-amd-amdhsa", ', 1)
        targets.append(ir.Attribute.parse(text))
    gpu_module.attributes['targets'] = ir.ArrayAttr.get(targets)

@cache
def build_ns16_main_abi(device, mxfp8, has_post):
    key = ('mxfp8' if mxfp8 else 'bf16', bool(has_post))
    assert key in BODY
    source = BODY[key]
    # Preserve every executable instruction size and relative branch. Only
    # S_PREFETCH_INST address/length immediates are bounded to useful code.
    # CDNA5 ISA 15.6 defines 128-byte aligned, 1..32-line instruction prefetch.
    lines = source.splitlines()
    terminal = next(i for i, line in enumerate(lines)
                    if line.strip() == "s_endpgm")
    assert all(line.strip() in ("s_nop 0", "s_code_end")
               for line in lines[terminal + 1:])
    expected = {("bf16", True): (2997, 20372),
                ("mxfp8", False): (2478, 15452),
                ("mxfp8", True): (3303, 22152)}
    instruction_count, code_bytes = expected[key]
    assert terminal + 1 == instruction_count
    # Include the mandated 256-byte post-shader margin in the fetch envelope.
    fetch_limit = ((code_bytes + 256 + 127) // 128) * 128
    prefetches = [i for i, line in enumerate(lines[:terminal + 1])
                  if line.startswith("s_prefetch_inst ")]
    assert len(prefetches) == 7
    for ordinal, index in enumerate(prefetches):
        match = re.fullmatch(r"s_prefetch_inst s\[80:81\], (-?0x[0-9a-f]+), null, (\d+)", lines[index])
        assert match, lines[index]
        native_start = ordinal * 4096
        native_length = (int(match[2]) + 1) * 128
        assert native_length == (4096 if ordinal < 6 else 2048)
        bounded_start = min(native_start, fetch_limit - 128)
        bounded_bytes = min(native_length, fetch_limit - bounded_start)
        assert bounded_start % 128 == bounded_bytes % 128 == 0
        offset = int(match[1], 0) + bounded_start - native_start
        offset_text = ("-0x%x" % -offset) if offset < 0 else ("0x%x" % offset)
        lines[index] = "s_prefetch_inst s[80:81], %s, null, %d" % (offset_text, bounded_bytes // 128 - 1)
    # 512-byte allocation padding also covers the alignment-dependent 316-byte
    # terminal lookahead. Actual emitted prefetch is checked before GPU launch.
    source = "\n".join(lines[:terminal + 1] + ["s_code_end"] * 128) + "\n"
    # Keep native instruction prefetch addresses on a 128-byte boundary.
    # Skip only alignment padding after the required entry mitigation.
    # BF16-post starts directly after the intact stock/state prologue.
    # Its prefetch may include the allocated entry line before the body.
    if key != ('bf16', True):
        source = 's_branch .L_p046_native_body\n.p2align 7\n.L_p046_native_body:\n' + source
    # The complete body immediately follows the required stock prologue.
    # Keep its relative branches and all synchronization unchanged.

    @fx.struct
    class Staging:
        arena: fx.Array[fx.Uint8, NATIVE_LDS_BYTES, 256]

    @flyc.kernel(known_block_size=(128, 1, 1))
    def mhc_ns16_main_raw29(
        residual: fx.Pointer, sublayer: fx.Pointer, post_mix: fx.Pointer,
        comb_mix: fx.Pointer, pre_mix: fx.Pointer, fn_packed: fx.Pointer,
        tokens: fx.Int32, split_arg: fx.Int32, residual_out: fx.Pointer,
        post_out: fx.Pointer, comb_out: fx.Pointer, layer_input: fx.Pointer,
        next_pre: fx.Pointer, hc_scale: fx.Pointer, hc_base: fx.Pointer,
        norm_weight: fx.Pointer, partials: fx.Pointer, counters: fx.Pointer,
        hidden_arg: fx.Int32, rms_eps: fx.Float32, pre_eps: fx.Float32,
        sinkhorn_eps: fx.Float32, post_mult: fx.Float32, norm_eps: fx.Float32,
        sinkhorn_repeat: fx.Int32, tail_token0: fx.Int32,
        quant_out: fx.Pointer, quant_scale: fx.Pointer, scale_row_major: fx.Uint8,
    ):
        _native_function_attributes()
        raw = _kernarg_pointer()
        thread_x = fx.Int32(fx.thread_idx.x).ir_value()
        storage = fx.SharedAllocator().allocate(Staging)
        arena = storage.arena.peek().view(fx.make_layout(NATIVE_LDS_BYTES, 1))
        address = llvm.PtrToIntOp(T.i32, fx.to_llvm_ptr(fx.get_iter(arena))).result
        llvm.inline_asm(ir.Type.parse(RESULT_TYPE), [
            raw, thread_x,
            _pointer_bits(residual), _pointer_bits(sublayer), _pointer_bits(post_mix),
            _pointer_bits(comb_mix), _pointer_bits(pre_mix), _pointer_bits(fn_packed),
            tokens.ir_value(), split_arg.ir_value(), _pointer_bits(residual_out),
            _pointer_bits(post_out), _pointer_bits(comb_out), _pointer_bits(layer_input),
            _pointer_bits(next_pre), _pointer_bits(hc_scale), _pointer_bits(hc_base),
            _pointer_bits(norm_weight), address,
        ], 's_wait_idle\ns_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 0\n'
           's_nop 0\ns_set_vgpr_msb 0\n' + source, CONSTRAINTS, has_side_effects=True)

    @flyc.jit
    def launch(
        residual: fx.Pointer, sublayer: fx.Pointer, post_mix: fx.Pointer,
        comb_mix: fx.Pointer, pre_mix: fx.Pointer, fn_packed: fx.Pointer,
        tokens: fx.Int32, split_arg: fx.Int32, residual_out: fx.Pointer,
        post_out: fx.Pointer, comb_out: fx.Pointer, layer_input: fx.Pointer,
        next_pre: fx.Pointer, hc_scale: fx.Pointer, hc_base: fx.Pointer,
        norm_weight: fx.Pointer, partials: fx.Pointer, counters: fx.Pointer,
        hidden_arg: fx.Int32, rms_eps: fx.Float32, pre_eps: fx.Float32,
        sinkhorn_eps: fx.Float32, post_mult: fx.Float32, norm_eps: fx.Float32,
        sinkhorn_repeat: fx.Int32, tail_token0: fx.Int32,
        quant_out: fx.Pointer, quant_scale: fx.Pointer, scale_row_major: fx.Uint8,
        stream: fx.Stream,
    ):
        mhc_ns16_main_raw29(
            residual, sublayer, post_mix, comb_mix, pre_mix, fn_packed,
            tokens, split_arg, residual_out, post_out, comb_out, layer_input,
            next_pre, hc_scale, hc_base, norm_weight, partials, counters,
            hidden_arg, rms_eps, pre_eps, sinkhorn_eps, post_mult, norm_eps,
            sinkhorn_repeat, tail_token0, quant_out, quant_scale, scale_row_major,
        ).launch(grid=(((tokens + 15) // 16) * 16, 1, 1),
                 block=(128, 1, 1), cluster=(16, 1, 1), stream=stream)

    launch.main_logical_fields = 29
    launch.native_source_manifest = NATIVE_SOURCE_MANIFEST[key]
    launch.native_lds_bytes = NATIVE_LDS_BYTES
    launch.native_geometry = 'ns16/block128/cluster16/global-token-partials'
    return launch
