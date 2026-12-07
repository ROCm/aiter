# Checks and A/B timing of the prefill AttnRes mesh epilogue (SILOTIGER-1278), TP8

Driver: `tune_mesh_attn_res.py` (modes `ab`, `planted`, `compile`; the knob search that picked the
defaults ran outside this PR). `aiter/ops/flydsl/attn_res_mesh.py` (the
`FlyQuickAllReduceAttnRes` facade) and `refens.py` (the 1278 ensemble reference)
are copied unchanged from `~/work_1278/mesh` (sha1 b7a864c9 / 46578698).

Problem: TP8 on one MI355X node, hidden 7168, nvb 8 (bank_nb 9), bf16,
write_bank off, out_norm on — the shape and facade options of the TP8 prefill
harness `~/scratch/ar_sweep/mini_e2e_tp8/pf_mini2.py ARM=fused`.

## Phase 1: inventory of the existing levers at TP8 / H=7168

| knob | where | values at this shape | in the space |
|---|---|---|---|
| `super_tile` | mesh kernel, compile time; facade pin | 1, 8 (`SUPER_TILES`) | yes |
| `grid_cap` (persistent grid; launch grid = min(tiles, grid)) | mesh kernel compile time (wire slots, flags) + launch | 1..256 (1 WG/CU cap: a 14-wave WG is the only one a CU holds; more would deadlock) | yes, 32..256 step 32 |
| `block` (threads per WG) | epilogue / facade pin | 896 native (atoms_per_row 1); 1024 only padded (h_pad 8192, +14% wire); 512/256/128 need wide rows (padded 8192), which `MeshAttnResEpilogue` does not take (no `wide_rows`) -> build error | yes, {896, 1024} |
| `atoms_per_row`, `rows_per_tile` | derived from block (`rows_per_tile = 8 // atoms_per_row`) | 1 / 8 at block 896 and 1024 | no (not independent at TP8) |
| `reread` (bank re-read for the mix vs held in VGPRs) | epilogue, compile time | False, True (default True at row 896, nvb 8) | yes |
| `inbox_memory` | IPC inbox memory type, compile time (cache bits) | uncached (auto on xGMI), finegrained | yes |
| `batch_publishes` | host: ST>1 rung selection + grid | False (default for uncached), True | yes, gated on super_tile=8 |
| `rs_codec`/`ag_codec` | wire codec | int4 (production) | no: changes the numerics (semantic, not a schedule knob) |
| `divisor` | codec scale | default | no: numerics |
| `low_latency` | facade | no AttnRes build | no |
| `waves_per_eu` hint | `_compile_hints` = ceil(block/64/4) = 4 | forced by the 1-WG/CU residency | no |

Space: 192 distinct configs. Baseline (the "current default") = pf_mini2's
fused arm: super_tile 1, grid 256, block 896, reread on, uncached. The shipped
ladder with no pins (super_tile 8, grid 256, batch_publishes off) is measured
next to it as `ladder_default`.

Spills: the baseline build spills by design (the module doc: 57-59 VGPRs at
block 896 with reread), so `reject_spill=False`; spill counts are recorded
per config from the ISA dump (`vgpr_spill`) instead of rejecting.
