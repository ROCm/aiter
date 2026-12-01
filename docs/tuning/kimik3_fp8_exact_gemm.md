# Kimi-K3 FP8 tuning configuration archive

This records the accepted gfx1250 tuning configurations in PR #8246. It does
**not activate them**: this change adds data and documentation only. The current
runtime selectors, kernels and safety checks remain unchanged.

## Contents and provenance

- [`kimik3_fp8_exact_gemm.csv`](../../aiter/configs/kimik3_fp8_exact_gemm.csv)
  contains all 165 exact entries accepted for
  [PR #8978](https://github.com/ROCm/aiter/pull/8978): 162 retuned choices and
  three `c997_default` compatibility entries (`mla_q_b` M256 and `ffn_down`
  M120/M128). There are 145 E8M0 and 20 per-token/per-channel (PTPC) entries.
- [`kimik3_fp8_c997_mapping.csv`](kimik3_fp8_c997_mapping.csv) records the full
  675-point review grid: 15 FP8 shapes, each with 45 M values through 16384.
  The recommendations are 162 retuned and 513 default choices. The three
  compatibility entries are included in those 513 defaults; the remaining
  510 points have no exact-table entry.

The measured source is
[`c99781c9c1314b3363ee39e5f253a084728b486d`](https://github.com/ROCm/aiter/commit/c99781c9c1314b3363ee39e5f253a084728b486d),
from [PR #8778](https://github.com/ROCm/aiter/pull/8778). The CSV is byte-for-byte
identical to the accepted table in #8978 at `bbce9a519bc77660bf9c807824e9cf1a84d0f1e4`.
It is keyed by actual `(scheme, gfx, cu_num, M, N, K)`, not a padded-M bucket.
This archive targets gfx1250 with 256 CUs, FP8 E4M3 inputs, BF16 output,
row-major activations/output and 16x16 shuffled weights. E8M0 uses 1x128
activation scales stored as column-major bytes and 128x128 weight scales stored
row-major; PTPC uses FP32 Mx1 and Nx1 scales.

The mapping's `c997_*` columns describe that historical source. They are not an
assertion about #8246's current defaults, and must not replace its existing
bucket tables. `candidate_origin_commit` identifies the candidate's origin,
not a separate claim that its performance was measured on that commit.

## Requirements before activation

All 165 entries need an exact-M selector that reads this table and respects the
dtype/layout/device contract. #8978 contains such an integration on
`k3-455-dev`; it is a reference for a later adaptation to this PR's target
branch, not evidence that #8246 already reads the table. This change intentionally
adds no runtime hook or capability gate.

Several entries also need the corresponding #8778 / `c99781c9` kernel support:

| Configuration group | Requirement |
| --- | --- |
| `mla_qkv_a` M5120/6144/7168/8192/12288; `kda_in_proj` M640/704/960/8192/10240/11264/13312/14336 | Bounded-N compute tiles: 13 entries with a partial final N tile. |
| `ffn_down` M120 | Underfilled compute tile support (`tile_m=128`) and non-16-byte-aligned A-scale loads (scale stride M120). The old wrapper accepting the launch is insufficient. This is a `c997_default` compatibility entry, not a claimed new tuning win. |

Separately, #8778 expands the non-power-of-two tuning catalog: 20 entries use
15 names absent from #8246's original catalog. All 165 names parse with the
existing backend, so this catalog gap is an enumeration/search dependency,
not by itself a missing kernel capability. The 20 catalog additions occur at
`shexp_down` M384; `o_proj` M80;
`dspark_down` M192/320; `ffn_down` M768/1536; `kda_f_b` M315/320/640/768;
`dspark_q_b` M80/96/192/384; `mla_gate` M320;
`dspark_gate_up` M192/576/640/704; and `kda_in_proj` M768.

Of the 145 E8M0 entries, 13 are rejected by the old N-divisibility launch guard;
132 pass that guard, including the unsafe underfilled M120 case above. The
remaining 151 entries have no identified hard functionality gap in this static
audit; this is not GPU validation of those configurations on the current head.

Before enabling these entries, carry the required wrapper/kernel support while
retaining the newer safety fixes in #8246, including the large split-K output
stripe guard and specialization-key distinctions. Do not infer that the other
entries are runtime-validated merely because their names exist in the catalog.
Measurements made on `c99781c9` also include that source's implementation and
prefetch behavior; this archive makes no new performance claim for #8246.

## Validation for this change

CPU validation checks the 165 unique keys, provenance counts, split-K/name
agreement and exact equality with the accepted #8978 table. All 675 mapping
rows are checked against its accepted fixture, including each recommended
effective kernel and the 510 points without an override.

No GPU experiment or runtime activation is part of this data-only update.
Numerical correctness, graph/cache behavior and performance on any later
integrated #8246 head still require validation.
