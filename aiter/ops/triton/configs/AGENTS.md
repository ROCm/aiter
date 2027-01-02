# Triton kernel configs

These rules apply to every tuned JSON file in `aiter/ops/triton/configs/`
and to the loaders that read them (`aiter/ops/triton/utils/config_utils.py`
and the `utils/*_config_utils.py` modules). Read them before you add, move,
rename or tune a config file.

## Rules

1. Put tuning values in JSON. Do not put them in Python: no `setdefault`, no
   inline dicts, no arch-specific constants and no fallback configs. Do not
   put them in CSV files. If a value is missing, fix the JSON.
2. Read configs only through a loader in `utils/`. The loaders use
   `resolve_config_dir()` and `load_config_json()`. Do not use
   `json.load(open(...))`, function-attribute caches or paths built by hand
   (`f"{AITER_TRITON_CONFIGS_PATH}/..."`).
3. Use the one layout below. There are no other config folders and no
   fallback search. The only addition is a `<cu_num>cu/` tree for a family
   tuned on a CU count other than the arch's default (see
   [CU trees](#cu-trees)).
4. Do not put the arch in a file name. The default file is `DEFAULT.json`.
5. Move or rename files in a pure `git mv` commit. Change the contents in the
   next commit.
6. Each family has its own key scheme. GEMM files use only `M_LEQ_<x>` keys
   and `"any"` for M buckets. Do not mix GEMM keys, MOE `bm...` keys, conv
   shape keys and MHC `C_` keys.
7. Put `kpack` only in gfx942 configs. On gfx950, Triton gives a warning and
   sets `kpack = 1`, and Triton will remove the parameter. gfx1250 does not
   support it. On RDNA (gfx11xx, gfx120x), it has no effect.
8. Do not add `.gitkeep` files. Make a `<d_type>/` folder only when you add
   files to it.
9. Put only config values in the JSON files. Do not add comments or notes,
   for example `"_comment"` or `"_note"` keys. Put the explanation in the code
   that reads the config, or in the PR description.

## Layout

```text
configs/<arch>/<backend>/<op>/<d_type>/DEFAULT.json
configs/<arch>/<backend>/<op>/<d_type>/<CONFIG_NAME>-<suffix>.json
```

| Part | Values |
| ---- | ------ |
| `<arch>` | `gfx942`, `gfx950`, `gfx1100`, `gfx1101`, `gfx1150`, `gfx1151`, `gfx1200`, `gfx1201`, `gfx1250` |
| `<backend>` | `triton` or `gluon` |
| `<op>` | `gemm`, `moe`, `conv`, `mhc`, `attention`, `gmm`, `fusions`, `quant`, `normalization` |
| `<d_type>` | `config_name.lower().replace("-", "_")`: `GEMM-AFP4WFP4` → `gemm_afp4wfp4` |

Examples:

```text
configs/gfx950/triton/gemm/gemm_afp4wfp4/DEFAULT.json
configs/gfx950/triton/gemm/gemm_afp4wfp4/GEMM-AFP4WFP4-N=8192-K=8192.json
configs/gfx1250/gluon/moe/a8w4/DEFAULT.json
configs/gfx942/triton/mhc/mhc_fused_sinkhorn/MHC_FUSED_SINKHORN-C=128.json
```

Two config names must not give the same `<d_type>`: `GEMM-FOO-BAR` and
`GEMM-FOO_BAR` use the same folder.

### CU trees

The plain `<arch>/` folders hold the configs of the CU count the arch was
tuned on. A family tuned on another CU count, for example a 96-CU
partition, goes in its own tree under the arch, with its own
`DEFAULT.json`. The tree has the layout of the plain folder:

```text
configs/<arch>/<cu_num>cu/<backend>/<op>/<d_type>/DEFAULT.json
configs/<arch>/<cu_num>cu/<backend>/<op>/<d_type>/<CONFIG_NAME>-<suffix>.json
configs/gfx1250/96cu/gluon/gemm/gemm_a16w16/GEMM-A16W16-N=7168-K=256.json
configs/gfx1250/96cu/gluon/moe/a8w4/DEFAULT.json
```

- `resolve_config_dir()` returns the CU tree when `get_config_cu_num()`
  matches a tree that has a `DEFAULT.json`, else the plain folder. Every
  loader goes through it, so every family can have a CU tree.
  `get_config_cu_num()` is `chip_info.get_cu_num()`: the `CU_NUM` env
  override, else the device. No CU count means the default: an unreadable
  count, a missing tree and a GEMM sweep without `--cu-dir` all mean the
  plain folder.
- A CU tree is complete on its own. A loader reads it like the plain folder:
  `DEFAULT.json`, then the specialized files. No file is read across trees:
  a shape without a file in the CU tree gets the CU tree's `DEFAULT.json`,
  not the plain shape file. A `<cu_num>cu/` folder without `DEFAULT.json` is
  not a tree and is ignored.
- Never make a tree for the count the plain folder was tuned on. That
  count reads the plain folder.
- To start a tree, copy the family's `DEFAULT.json` into it, byte identical,
  and say so in the commit message. For a GEMM family, then tune with
  `sweep_configs.py --cu-dir` on a partition with that CU count; the install
  writes only into that tree. Replace the copy with measured values.

## Loaders

| Module | Functions |
| ------ | --------- |
| `utils/config_utils.py` | `resolve_config_dir`, `load_config_json`, `select_leq_config`, `get_config_cu_num` |
| `utils/gemm_config_utils.py` | `get_gemm_config`, `compute_splitk_params`, `clamp_num_buffers`, `add_default_gemm_config_params`, `pick_gemm_num_stages` |
| `utils/moe_config_utils.py` | `get_moe_dispatch` |
| `utils/conv_config_utils.py` | `get_conv_config` and the shape-key helpers |
| `utils/mhc_config_utils.py` | `get_mhc_config`, `get_mhc_post_config` and the other MHC loaders |
| `utils/tuned_config_utils.py` | `get_tuned_kernel_config`, `autotune_configs` |
| `utils/quant_config_utils.py` | `get_quant_config` (Gluon quant) |
| `utils/normalization_config_utils.py` | `get_normalization_config` |
| `utils/unified_attention_utils.py` | `get_unified_attention_config` (see [Unified attention](#unified-attention)) |

Each function has one home. Do not add re-exports or forwarding wrappers.
Attention and GMM kernels read their `DEFAULT.json` with
`resolve_config_dir()` and `load_config_json()` directly. A GMM variant can
have a `"dispatch"` list of rules
(`{"config", "min_K", "min_N", "min_avg_rows_per_group"}`). The first rule
that matches selects the config. The gated delta rule
`chunk_fwd_kernel_o_opt_vk` entry has a `"dispatch"` list of exact-shape rules
(`{"H", "Hg", "K", "V", "BT", "min_programs", "config"}`), read once at the
first launch. With autotuning off, a launch whose shape
equals a rule uses its `config` (`BK`, `BV`, `num_warps`, `num_stages`) and
skips the autotuner, unless it has fewer than `min_programs` (optional) tile
programs (`NT * B * H`). Other launches keep the autotuned kernel. With
`GATED_DELTA_RULE_TRITON_AUTOTUNE=1` the rule configs are only extra autotune
candidates.

- `resolve_config_dir(op, config_name, backend="triton", arch=None, cu_num=DEVICE_CU_NUM)`
  builds the folder path: the `<cu_num>cu/` tree of the device's CU count
  when that tree has a `DEFAULT.json`, else the plain folder. Beyond that
  one probe it does not search and does not check that files exist. It
  checks each argument and fails with `AssertionError` on a bad value. The
  caller sets `backend`: Gluon code passes `"gluon"`. Use `arch=` only for
  the two allowed fallbacks: MHC uses gfx942 and Triton `fused_clamp_act_mul`
  uses gfx950. `cu_num=None` is the plain folder; an `int` is that count's
  tree. Only the tuning scripts pass `cu_num`.
- `get_config_cu_num()` returns the device's CU count, or `None` when it
  cannot be read. It reads the count once per process; `CU_NUM` overrides it.
- `load_config_json(fpath, required=True)` raises `FileNotFoundError` with the
  path when a required file is missing. With `required=False` it returns
  `None`. The result is cached per path, also when the file is missing:
  restart the process or call `load_config_json.cache_clear()` after you add a
  file. Copy the returned dict before you change it.
- `select_leq_config(configs, value, prefix="N_LEQ_")` returns a copy of the
  entry with the smallest bound that is not less than `value`, or `any`. For
  more than one axis, use `axes=("M", "N")` and keys such as
  `M_LEQ_32.N_LEQ_1024`.

## GEMM

```python
get_gemm_config(config_name, M, N=None, K=None, bounds=None,
                specialized_filename=None, backend="triton", B=None)
    -> (config, is_tuned)
```

1. `resolve_config_dir()` picks the tree: the `<arch>/<cu_num>cu/` tree of
   the device's CU count when that tree has a `DEFAULT.json`, else
   `<arch>/<backend>/gemm/<d_type>/`. It reads that tree's `DEFAULT.json`.
   This file must exist.
2. It uses a specialized file of the same tree if one matches: `<CONFIG_NAME>-B=..-N=..-K=..`,
   then `<CONFIG_NAME>-N=..-K=..`, or `<CONFIG_NAME>-<specialized_filename>`.
   A specialized file with `"DEFAULT_FALLBACK": true` gets the buckets that
   it does not have from `DEFAULT.json`.
3. In the file it tries the `M_LEQ_<x>` keys in increasing order, then
   `"any"`.

`is_tuned` is `True` only when the bucket that matched comes from the
specialized file. It is `False` for `"any"` and for a bucket from
`DEFAULT.json`. Keep it in the return value. The config is a new copy, so you
can change it.

Keep `_get_config()` thin. Set the `backend` default to `"triton"`, never
`None`:

```python
def _get_config(M: int, N: int, K: int, backend: str = "triton"):
    return get_gemm_config("GEMM-A16W16", M, N, K, backend=backend)
```

For split-K kernels, also call `compute_splitk_params(config, K)`.

File format:

```json
{
  "M_LEQ_64":   { "...": "..." },
  "M_LEQ_4096": { "...": "..." },
  "any":        { "...": "..." }
}
```

- The bounds are `STANDARD_M_BOUNDS = (1, 4, 8, ..., 8192)`. A file can set
  its own `M_BOUNDS` list. A `bounds=` argument has priority.
- Include `"any"`, unless the bounds cover all values of M.
- Use only `M_LEQ_<x>` keys and `"any"` for M buckets. Do not use the old
  `"small"` and `"large"` keys.
- `DEFAULT.json` sets the keys of the family: the keys that the kernel reads.
  Each entry has these keys. For most Triton GEMM families they are
  `BLOCK_SIZE_M`, `BLOCK_SIZE_N`, `BLOCK_SIZE_K`, `GROUP_SIZE_M`,
  `num_warps`, `num_stages`, `waves_per_eu`, `matrix_instr_nonkdim`,
  `cache_modifier` and `NUM_KSPLIT`. The tuning scripts tune only the keys
  in `DEFAULT.json`.
- The tuning scripts write a specialized file with `"DEFAULT_FALLBACK": true`
  and the tuned buckets. Its `"any"` is a copy of the largest bucket
  (`M_LEQ_8192` for the standard bounds). A file without that bucket gets a
  copy of the `"any"` of `DEFAULT.json`.
- You can use `cache_modifier` on all archs, also on gfx1250.

Names:

| Kind | Example |
| ---- | ------- |
| Default | `gemm_a16w16/DEFAULT.json` |
| N and K | `gemm_a16w16/GEMM-A16W16-N=256-K=7168.json` |
| Batched | `batched_gemm_a16w16/BATCHED_GEMM-A16W16-B=4-N=1024-K=4096.json` |
| Custom suffix | `fused_gemm_afp4wfp4_a16w16/FUSED-GEMM-AFP4WFP4-A16W16-N4=512-N16=256-K=7168.json` |

Name patterns: `GEMM-A{x}W{y}`, `BATCHED_GEMM-A{x}W{y}`, `FUSED-GEMM-{op}`,
`FF-A{x}W{y}-fused`, with the suffixes `_PRESHUFFLED` and `_BLOCKSCALE`.

In AFP4WFP4 file names, `K` is the logical K (`2 * K_bytes`). The wrapper
doubles K before it calls `get_gemm_config()`.

## MOE

`get_moe_dispatch(config_name, arch, backend)` is the only MOE config reader.
It reads `<arch>/<backend>/moe/<d_type>/DEFAULT.json`. It returns `{}` when
there is no file. Do not change the returned dict.

| Family | Backend | Keys | Entry keys |
| ------ | ------- | ---- | ---------- |
| `A8W4` | `triton` | `bm<block_m>_n<N>_k<K>` | `BLOCK_SIZE_N`, `BLOCK_SIZE_K`, `num_warps`, `num_stages`, `waves_per_eu`, `matrix_instr_nonkdim` |
| `A8W4` | `gluon` | `bm<block_m>_n<N>_k<K>_<bucket>`, then `bm<block_m>_any` | `block_n`, `block_k`, `num_buffers`, `num_warps`, `persistent_iters` |
| `A4W4` | `gluon` | `bm<block_m>_n<N>_k<K>_<bucket>`, then `bm<block_m>_any` | `block_n`, `block_k`, `num_buffers`, `num_warps` |
| `MOE-MXFP4-BI` | `gluon` | one key per kernel: `block_m`, `route`, `gemm`, `gu_bm<block_m>`, `w2_bm<block_m>`, `combine`, `tree8` | `block_n`, `block_k`, `num_buffers`, `n_first`, `w_swz`, `mma_k`, `zero_rows`, `num_warps`, `num_stages` and the kernel's tile sizes (`bh`, `br`, `bn`, `bs`, `blk`); `block_m`: `block_m_small`, `block_m_large`, `rows_small`, `token_block` |
| `MOE-LORA` | `triton` | one key per kernel: `expand`, `shrink` | `BLOCK_SIZE_N` (`expand`) or `BLOCK_SIZE_K` (`shrink`), `num_warps`, `num_stages`, `waves_per_eu` |

- `block_m` is the key. Do not put `BLOCK_SIZE_M` or `block_m` in an entry.
- `<bucket>` comes from `m2bucket()`: `tiny` (M ≤ 8), `small` (M ≤ 32),
  `medium` (M ≤ 128), `medium2` (M ≤ 256), `large` (M ≤ 512) and `xlarge`
  (M > 512). Give each new Gluon shape all six buckets. A missing bucket
  falls back to `bm<block_m>_any`.
- Each Gluon file has a `bm<block_m>_any` entry for each `block_m`.

## Conv

`get_conv_config(config_name, shape_key=None, M=None, variants=())` reads
`<arch>/triton/conv/<d_type>/DEFAULT.json`. It uses the first match of:
`shapes_<variant>[shape_key]`, `shapes[shape_key]`, `M_LEQ_<n>`, `"any"`.
Make shape keys with `format_shape_key()` or `format_prepack_shape_key()`
(and the `_3d` versions). Do not write them by hand.

## MHC

`get_mhc_config(config_name, M, C, mode)` reads `<arch>/triton/mhc/<d_type>/`.
`mode` must be `"sinkhorn"`. `<d_type>` is `f"{config_name}_{mode.upper()}"`
in lowercase (`mhc_fused_sinkhorn`).

- It selects the largest `-C=<value>` file that is not more than C.
- In that file, it selects the largest `M_LEQ_<x>` that is not more than M,
  else `"any"`.
- An arch without an MHC folder uses the gfx942 files. Do not copy this
  fallback to other families.

`get_mhc_post_config(M, C)` reads `mhc_post/DEFAULT.json`.

## PA decode

`_get_dispatch_config(kv_dtype)` and `_get_launch_config(kernel, kv_blk_sz)`
read `<arch>/triton/attention/pa_decode/DEFAULT.json`. Both return `None` when
the arch has no file or no entry. `launch` has no built-in values in Python:
an arch that runs the GQA decode kernel needs the `v1_w_dot` entry.

| Table | Key | Meaning |
| ----- | --- | ------- |
| `dispatch.<bf16 or fp16>` | `v1_max_partitions` | Use the v1 kernel up to this number of 1024-token partitions. |
| | `v1_min_programs`, `v1_busy_max_partitions` | With this many programs (batch x KV heads), v1 is also allowed up to the second value. |
| | `split_target_programs` | Aim for this many programs when the GQA kernel splits a sequence. |
| | `split_sizes` | Partition sizes to try, in tokens. A size must be a multiple of the page size. 1024 means do not split. |
| | `split_max_partitions` | Largest number of partitions for one sequence. |
| | `split_max_programs` | A grid with this many programs or more is not split. |
| | `split_short_seq`, `split_short_min_programs` | A sequence shorter than the first value on a grid with at least the second value is not split. |
| | `tdm_num_warps` | gfx1250 only. A call with unit K/V scales, no ALiBi, page 128, head size 56, 64 or 128 and a group of at most 16 runs the Gluon TDM kernel with this many warps, one of 1, 2, 4 or 8. `null` or no key turns it off. |
| | `tdm_split_target_programs`, `tdm_split_sizes`, `tdm_split_max_partitions` | The Gluon kernel cuts a sequence into partitions when the grid has fewer programs than the first value. It takes the largest size in the list (tokens, a multiple of 128) that reaches the target within the partition cap, else the smallest size. Partials go through the v2 reduce kernel. `null` or no key keeps sequences whole. |
| `launch.<v1_w_dot, v2_w_dot, v1_wo_dot or v2_wo_dot>` | `BLK_LEQ_<x>`, `any` | `num_warps`, `num_stages` and `waves_per_eu` for page sizes up to `<x>`, else `any`. `w_dot` kernels run GQA, `wo_dot` kernels run MHA. `USE_TENSOR_DESC` (`w_dot` only, default `false`) loads K/V pages through a tensor descriptor. The wrapper ignores it when the cache strides or base pointers are not 16-byte aligned. |

- A `split_*` key is optional. Without `split_target_programs` the kernel does
  not split.
- A part with another CU count has its own tree, `gfx1250/96cu/` for a 96-CU
  part (see [CU trees](#cu-trees)). The tree is read whole, so it repeats every
  key of the plain `DEFAULT.json` and changes only the ones that differ.
- `USE_TENSOR_DESC` is on for page sizes above 16 on gfx1250 only. It was 14 to
  41% faster there and up to 9% slower for page 16. Measure before turning it
  on for another arch. A CU tree repeats the key to keep it.
- Do not set `num_stages` to 3 or more on gfx1250. It can hang the GPU.
- Keep `num_stages` at 1 in the gfx1250 PA decode `launch` table. A value of 2
  gave a GPU memory fault in the page-16 GQA kernels on a 96-CU (DPX) part.

## Unified attention

`get_unified_attention_config(op, params, backend)` in
`utils/unified_attention_utils.py` reads
`<arch>/<backend>/attention/unified_attention/DEFAULT.json`. The file has one
table for each op (`attn_2d`, `attn_3d`, `reduce`, `kv_split`) and a
`"schema"` that gives the axes of each table, in order.

- The gfx950 and gfx942 Triton files also have `attn_2d_deterministic`. Deterministic
  prefill (`deterministic=True`, `max_seqlen_q > 1`) uses it in place of
  `attn_2d`. It has only an `"any"` entry, because every batch must use the
  same config. Do not tune it per shape.

- A key has only the axes that it needs, joined by `.`, for example
  `D_LEQ_128.Q_LEQ_1.DT_fp8_fp8`. Each table has an `"any"` entry.
- The loader tries the axes in the `"schema"` order, so the leftmost axis
  has the highest precedence. On a number axis it tries `EQ`, then `LEQ`
  bounds from low to high, then `GEQ` bounds from high to low, then `any`.
- The dtype axis is `DT_<q>_<k>`: the query dtype, then the K cache dtype.
  The tags are `bf16` (also for fp16), `fp8` and `nvfp4`.
- A V cache with a dtype that is not the K cache dtype (A8K4V8: NVFP4 K,
  fp8 V) has a three-dtype key, `DT_<q>_<k>_<v>`, for example
  `DT_fp8_nvfp4_fp8`.
- The dtype fallback order is: `DT_<q>_<k>_<v>` (only when the V dtype is
  not the K dtype), `DT_<q>_<k>`, `DT_<q>_any`, `DT_any_<k>`, `any`. So an
  A8K4V8 call without a `DT_fp8_nvfp4_fp8` entry uses the A8W4
  `DT_fp8_nvfp4` entry.
- Do not use `any` in a three-dtype key. Do not write a three-dtype key with
  the same V and K tags: the loader never tries it.
- The length-aware KV split (bf16 Q, fp8 KV, head size 64, gfx950) supports up
  to 4 query heads per KV head (`G_LEQ_4`). Larger groups keep the uniform split.
  It reads `SPLIT_PROGRAMS_PER_CU`, `SPLIT_SEGMENTS_PER_CU`,
  `SPLIT_DECODE_UNIFORM_MAX_KV`, `SPLIT_SEQ_BLOCK_MIN` and
  `SPLIT_SEQ_BLOCK_MAX` in the `kv_split` entry,
  `SPLIT_RUNS_PER_XCD` in the `attn_3d` entry and `SPLIT_SEGMENT_BLOCK_MIN` in
  the `reduce` entry. A missing key, a sliding window, a query longer than one
  block, or a batch whose segment count overflows keeps the uniform split.
- Decode keeps the uniform split through `SPLIT_DECODE_UNIFORM_MAX_KV` tokens.
  Use the smaller of `max_seqlen_k` and the capacity of one block-table row.
  A single sequence or a split that cannot give a sequence more segments also
  keeps the uniform split. The optional `attn_work` hint can rule out a split
  when the total is short or all rows fill the bound. Do not read GPU lengths
  on the host. A graph can reuse the same bounds with different lengths.
- With a loose bound, decode groups adjacent requests on the GPU. The group
  size is twice the segment cap divided by the uniform segment count. If just
  one row exceeds half the cutoff and it exceeds the full cutoff, each row
  lends half its workgroups to that row. The other rows use their remaining
  halves. Otherwise the group keeps the uniform split. Pad only the last group.
- `SPLIT_DECODE_NUM_WARPS` and `SPLIT_DECODE_REDUCE_WARPS` set the workgroup
  sizes for this schedule. Use `SPLIT_DECODE_NUM_STAGES` through
  `SPLIT_DECODE_PIPELINE_MAX_SEGMENTS` uniform segments per request. For more
  segments, keep the pipeline depth from `attn_3d`.
- For short decode (`SKLT`: `max_seqlen_k < 2048`), the gfx950 `reduce` entry
  uses one wave through `SMALL_SPLIT_MAX` segments.

## KDA batch invariant

`kda_bi_fwd` reads `<arch>/gluon/attention/kda_bi/DEFAULT.json` with
`resolve_config_dir()` and `load_config_json()`. The file has one entry per
kernel, with no shape keys:

- `intra`: `num_warps`.
- `state` and `out`: `num_warps` and `bv`, the V block.
- `state_grid`: `bv_choices` and `min_programs`. The state pass uses the widest
  `bv` in `bv_choices` that still gives `min_programs` programs, else the
  smallest one.
- `seq_chunks` and `chunk_table`: `num_warps` and `block`, for the chunk table
  kernels.

The bits do not depend on `bv`, `block` or the `state_grid` values (a test
checks every `bv`), so these can be retuned. `intra`'s `num_warps` and the
kernels' layouts cannot change without a new `BI_CONTRACT_VERSION`.

`kda_bi_decode` reads `<arch>/gluon/attention/kda_bi_decode/DEFAULT.json`
the same way: `step` (`max_requests_one_launch`: the largest request count
that runs the one-launch kernel; `bv` of that kernel), `out` (`bv` of the
multi-launch output kernel) and `fill` (`num_warps`). The kernels take
`num_warps` from the `kda_bi` file, because the shared helpers' layouts
depend on it. Neither the launch split nor `bv` changes the bits.

## Autotune

- Give every `@triton.autotune` its list through
  `autotune_configs(family, configs, default_config=None)`. It returns one
  config, so nothing benchmarks at launch. With `<FAMILY>_TRITON_AUTOTUNE=1`
  it returns all candidates.
- `get_tuned_kernel_config(op, config_name, kernel_name, fallback)` reads the
  pinned tile for the running arch from `DEFAULT.json`. The `fallback` must
  work on all archs.

## Add a config

1. Select the config name. Make sure that its `<d_type>` is not already used.
2. Add `<arch>/<backend>/<op>/<d_type>/DEFAULT.json`.
3. Add specialized files next to it, with the `<CONFIG_NAME>-` prefix, for
   example `GEMM-A16W16-N=256-K=7168.json`. For GEMM, run the tuning scripts
   in `utils/_triton/tuning/`. They write the file into this folder, or with
   `--cu-dir` into the `<cu_num>cu/` tree of the device's CU count.
4. Move tuning values that are still in Python into the JSON.
5. Test on the target arch. Make sure that the config loads, that `is_tuned`
   is `True` for each tuned M and that the results do not change. For GEMM,
   `verify_configs.py --expect-tuned` checks `is_tuned`.

## Seed a new arch

When an arch has no file for a family, copy the file from the nearest
measured arch. The copy must be byte identical. Say it in the commit message.
The allowed seeds are gfx950 → gfx1250 and gfx1151 → gfx1150, Triton only.
The seed from gfx1101 to gfx1200 and gfx1201 is also allowed, for Triton MHA
only.
Never seed a Gluon folder. Never seed into gfx950. Replace seeds with
measured values.

gfx1250-strict is the one exception. It has its own tree and reads no
other arch's tables. Its Triton and Gluon tables were copied from gfx1250,
keeping only the generic entries the loaders need; tables keyed by kernel
variant are exact copies. `configs/gfx1250-strict/README.md` lists the rules
for each family. Replace these tables with measured values.

## Not configs

`configs/gemm/aot/` and `configs/paged_mqa_logits/aot/` are runtime caches of
compiled kernels. Do not commit them.
