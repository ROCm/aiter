# Kernel-family authoring skill plan

Living plan for [SILOTIGER-1860](SILOTIGER-1860-description.md). The ticket description is the requirement. This file is the working breakdown. Check a box when the item is done, and add a dated note under that phase when a choice or a result should be remembered. Check the phase box only when every item in it is done.

Skill work happens in the `kernel-skills` checkout. AITER kernel changes, if the worked example needs them, happen in this repo.

## Fixed decisions

### Where ticket code runs

Code written or run for this ticket runs in `flydsl_venv` and is launched through the gpuq client in [gpuq.md](gpuq.md).

- The interpreter is `/workspaces/aiter/flydsl_venv/bin/python`, the AITER checkout's venv. It reports FlyDSL 0.5.5, matching the pin in `requirements.txt`. Use it for Python, tests, and kernel launches.
- Run `gpuq --guide` before the first job of a session and follow it. Where that guide differs from `gpuq.md`, the guide wins. Run it again when a job prints a newer `gpuq rules:` stamp.
- Set `GPUQ_USER` to the person who owns the job.
- One GPU unless the task asks for more: `gpuq --num-gpus=1 --time=<duration> <command>`. `--time` is required. `<command>` is the `flydsl_venv` command that runs the kernel.
- Do not install or restart the gpuq daemon. Do not restart or recreate the container to pick up a newer client unless the container owner asks.

### Skill and dependency direction

- The skill is `kernel-family-authoring`, at `plugins/tuning/skills/kernel-family-authoring/` in the `tuning` plugin, beside `knob-search-tuning`.
- `SKILL.md` is the procedure. The template lives in `references/`. The skill links to the FlyDSL API and tuning docs instead of restating them.
- The skill `description` is selected both when starting a new kernel family and when a search needs a new component, a new base, or a structural lever.
- The only link between the skills runs from `kernel-family-authoring` to `knob-search-tuning`. Before a structural component, the new skill points at Phase 1 of `knob-search-tuning`. When a new component is a new base for an in-progress search, it points at Phase 6 round 4: re-sweep, and do not carry the previous winning set across the base change. `knob-search-tuning` is not edited and gains no reference to the new skill.
- The worked example in the skill is one existing AITER FlyDSL kernel family. The evaluation comparison is a separate set of families, chosen in its own phase below.

### What this ticket does not change

- AITER is not edited to link to the skill, and `aiter/ops/flydsl/AGENTS.md` is not edited. The skill may link to that file when an AITER checkout contains it, and skip it otherwise.
- If an AITER integration happens later, only the AITER-specific parts move. The generic guide stays in `kernel-family-authoring`. Upstream of kernel-agnostic parts to FlyDSL is optional and is not this ticket.
- The search engine is `aiter.utility.tuning_search`. Take the framework from the checked-out `samaario/kernel-family-authoring` branch, which sits on top of `users/vpietila/tuning-search-framework` (tip `d6e2ae6dc9`, checked as an ancestor on 2026-12-10). Do not switch to or merge the other branch for this ticket. Merging the framework into AITER main is a prerequisite of a later AITER pull request that runs the example, not of this skill change. Whether that merge counts as changing AITER's tuning infrastructure stays open for that later route.
- If the worked example runs in AITER, it targets FlyDSL 0.5.5 as pinned in `requirements.txt` and passes its op test. FlyDSL docs and skills are read from the `v0.5.5` tag.
- rocKE-only machinery is not ported: the paired Python and C++ generators and their LLVM-IR checks, stored reference outputs, the `library` / `platform` layering rule, the hipDNN request contract, the SDPA routing appendix, and the CTest tier rules.
- Out of scope: enabling FlyDSL autotune inside Attlas, changing AITER's tuning infrastructure or config CSV format, shipping full kernel families to AITER main, editing `knob-search-tuning`, and copying the whole skill into AITER.

## Phases

### Phase 1 — Skill procedure

- [x] Add `plugins/tuning/skills/kernel-family-authoring/SKILL.md`.
- [x] State the component architecture: replaceable components, tunable knobs, and a builder that maps a configuration to a kernel.
- [x] Point at Phase 1 of `knob-search-tuning` before a structural component, and at Phase 6 round 4 when a new component is a new base.
- [x] Write the `description` so it matches starting a family and adding a component, a new base, or a structural lever.
- [x] Confirm `knob-search-tuning` has no new reference to this skill.

Notes:

- 2026-12-10: `SKILL.md` is 99 lines, and its description is 507 characters. `python3 tools/validate.py` passes in `kernel-skills`. The skill is uncommitted on `users/samaario/kernel-family-authoring`, which was already checked out. The skill's "Bundled references" section points at `references/`, which Phase 2 creates. The branch must not land before Phase 2 is done.

### Phase 2 — Template, bindings, and checklist

- [x] Add the family template under `references/` so a new family can start from it. (`references/family-template.md`)
- [x] Encode the FlyDSL bindings from the ticket: `@flyc.jit` entry point, `fx.Constexpr` levers, a per-family validator, default-off knobs, a knob catalog linked to `kernel_tuning_guide.md`, offline search of the full family, production dispatch of the selected subset through the existing CSV format, and every constexpr that changes the binary in the AOT key and `specialization_key`. (`references/flydsl-bindings.md`)
- [x] Point correctness and measurement at `knob-search-tuning`: `check` before timing, an AITER op test against a torch reference, interleaved `measure_batch`, A/A checks, and paired ratios. (`references/family-template.md` section 6 and `references/checklist.md`)
- [x] Add the definition-of-done checklist for a new kernel family, a new knob, and a performance change. The performance row points at `knob-search-tuning`. (`references/checklist.md`)

Notes:

- 2026-12-10: Verified at the FlyDSL `v0.5.5` tag: the five docs and kernels the bindings cite, `flyc.jit`, `flyc.kernel`, `fx.Constexpr`, `flydsl.autotune` with `Config` and `autotune`, and `docs/layout_system_guide.md`. Verified in AITER: the policy symbols, `aiter/ops/flydsl/AGENTS.md`, and the `tuning_search` names.
- 2026-12-10: The AITER checkout is on `samaario/kernel-family-authoring`, which is the framework source for this ticket. It sits on top of `users/vpietila/tuning-search-framework`, and the `tuning_search` files are present on it. This is now a fixed decision above.
- 2026-12-10: `kernel-skills` changes are not staged. `SKILL.md` is modified after its staged version. The branch must not land before Phase 3 settles the worked example.

### Phase 3 — Worked example

The skill contains this example. It is one family, and it is not one of the slots filled in Phase 4.

- [x] Choose the one existing AITER FlyDSL kernel family and record it here.
- [x] Show its knobs as `fx.Constexpr` parameters, the validator, the `tuning_search` search space and backend (`check` before timing), and how the production subset is published. (`references/worked-example-gemm-a16w16.md`, sections 2 to 6)
- [x] Write the case-study note next to that example. (Same file, sections 7 to 9: results, lessons, what was not done.)
- [x] If the example needs kernel changes, put those in a separate AITER pull request and keep the write-up in the skill. (No kernel changes. Only the new driver goes in the separate AITER pull request.)
- [x] If the example runs, run it from `flydsl_venv` through gpuq, on FlyDSL 0.5.5, and record that its op test passed. (See the run record below.)

Choice: the A16W16 GEMM family on gfx950, base path only (`gemm_a16w16` in `aiter/ops/flydsl/kernels/gemm_a16w16_gfx950.py`, full-tile and half-tile-interleaved kernels). Chosen 2026-12-10 because it already has the template's parts: a frozen `fx.Constexpr` configuration (`GemmA16W16Gfx950Param`), a validator (`make_gemm_a16w16_param_and_validate`), a pruner and enumerator in `gemm_a16w16_policy.py`, and a launcher whose cache key carries the whole configuration. The ring, band, skinny, and gfx1250 variants are out of the example. Consequence for Phase 4: no a16w16 GEMM family may be an evaluation family, so the GEMM slot there needs a different GEMM, such as an a8w8 variant.

Working notes:

- The driver is a new AITER file, `op_tests/tune_flydsl_gemm_a16w16.py`. It is the first `tune_*.py` driver in the repo, so the skill's "copy an existing driver" advice has nothing to copy yet. It is staged here but belongs in the separate AITER pull request.
- `--baseline tuned` (the default) uses the row of the op test's `_TUNED` table for the shape. `--baseline default` uses `gemm_a16w16`'s own defaults. The defaults gave 2.9x, 1.7x, and 1.02x for 256, 1024, and 4096 M. Against the tuned rows the wider grid gave 1.18x, 1.07x, and 1.015x. `_TUNED` stands in for the dispatcher pick. A production run baselines against its tuned CSV rows.
- Search space (2026-12-10 correction): `--space production` (the default) searches exactly the FT/HTI candidates of `get_flydsl_a16w16_configs`: 3,762 at M = 256, 1,222 at M = 1024, 2 at 4096. `--space driver` is the wider grid of 104,976 combinations used for the first results. The wider grid set `b_non_temporal` and `group_m=8`, which production never generates at these shapes. The first run therefore searched beyond production's catalog.
- `FLYDSL_GPU_ARCH=gfx950` lets the validator run with no device access, so space and validity checks run outside a gpuq lease.

Run record (2026-12-10), all from `/workspaces/aiter/flydsl_venv/bin/python`, FlyDSL 0.5.5, one gfx950 GPU per lease through `gpuq`. Compile ran inside the leases until the compile split; from the exhaustive step on, the leases hold measurement only:

- Self-test: four planted output faults, all caught (NaN, zeroed tile, constant offset, 3% scale). Re-run after the black and ruff pass: still passes.
- Wider grid (`--space driver`), `hill`, 64 evaluations, tuned baseline. Seed 0: 256x4096x4096 1.18x (p 0.006), 1024x4096x4096 1.07x (p 0.002), 4096x4096x4096 1.015x (p 0.077). Seed 1: 1.22x, 1.10x, 1.00x (p 1.0).
- Production candidates (`--space production`), tuned baseline. `hill`, 64 evaluations, seed 0: 256x4096x4096 1.03x (p 0.04), 1024x4096x4096 1.02x (p 0.07). Seed 1: 256x4096x4096 1.04x (p 0.0009), 1024x4096x4096 1.00 (tuned row won). 4096x4096x4096: exhaustive over its 2 candidates, seed 0, the tuned row won; the other candidate measured 0.122 ms against 0.116 ms in the search trace.
- Reading: most of the wider grid's gain at M = 256 and 1024 came from levers production never sets there. Under production's own candidates the gain is about 3 to 4% at M = 256, and it is not significant at M = 1024.
- Correction (2026-12-10): the wider-grid runs and the 192-candidate pilot compiled inside their gpuq leases. The earlier note "GPU phases only" was wrong for those runs.
- Compile split: `--dump-candidates` (a 1-minute device query) wrote 3,762 candidates at M = 256 and 1,222 at M = 1024. `--prebuild` (CPU only, `aiter.aot.flydsl.dry_run`) compiled all 4,984 candidate launches at both the search shape and the edge shape, with 0 failures, in about 21 minutes. Built entries are shared where kernel keys coincide.
- Hit check: 100 candidates at M = 256 on the GPU logged 0 `built` lines and 0 missing-entry warnings.
- Exhaustive, production set, seed 0. M = 256: all 3,762 candidates, 319 s on the GPU, 0 compiles on the GPU, winner 128x128x64, 3 stages, split-K 4, 4x4x1 waves: 1.11x over the tuned row (p 0.0007). Three finalists measured 0.0379 to 0.0382 ms, against 0.0411 ms for the tuned row. M = 1024: all 1,222 candidates, 49 s, 0 compiles, speedup 1.007 (p 0.095): no significant gain.
- Held-out check (`--verify-config`, 40 interleaved reps, input seed 1, fresh inputs): the M = 256 winner against the tuned row. M = 256: 1.09x (p 1e-28), which replicates the 1.11x from seed 0. M = 128 (held out): 1.02x (p 2e-10). M = 512 (held out): 0.91x, the winner is slower. M = 1024 (held out): 0.67x, the winner is slower. The eight verify configs were prebuilt on the CPU; the GPU run logged 0 builds.
- Consequence: the M = 256 winner is not safe to publish as a row keyed by shape unless routing never sends it to M ≥ 512. Routing is not yet checked.
- Two measurement leases were held for approval, because the auto-review read them as compiling inside the lease. They do not: the candidates were prebuilt, and the logs show 0 builds.
- Op test with the tuned rows: passed, error 0.
- Winners round-trip through `flydsl_hgemm_kernel_name` and `get_flydsl_hgemm_kernel_params`, for both spaces. Nothing was written to a CSV. The 4096x4096x4096 name in the example uses the tuned row's `group_m=4`, checked against the table.
- Driver passes `black` and `ruff check` from the venv. Not yet checked with the CI-pinned ruff 0.16.0.
- Open gaps, listed in the example: no resource or spill read, no A/A, no recompiled copy, no route table, no planted faults in kernel source, a single 40-rep run per shape. The route table decides whether the M = 256 winner can be published at all.
- Route check (2026-12-10), on the merged production table. The runtime reads `bf16_tuned_gemm.csv` merged with every `model_configs/*bf16_tuned_gemm*` file, so the lookup and the search baseline must use that table. The check ran on CPU, with `get_padded_m` replaced by a Python mirror of `getPaddedM`. For N = K = 4096, gfx950, bf16, no bias, 256 CUs, production has rows at M = 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 2048, 4096, 8192. Injecting the M = 256 winner at its key changes the served config for 112 M values: 129 to 176 and 193 to 256. Those M have no row of their own and pad to 256. M = 177 to 192 stay on native torch. M = 512 and 1024 are not routed to the 256 row, so their held-out slowdowns do not affect a 256-keyed row. Output: `op_tests/dump_data/tuning/flydsl_gemm_a16w16_prod/route_check.json`.
- Baseline correction. Production's M = 256 row is `t64x64x64x5_ks1_w2x4x1_gm0_pft`, not the `_TUNED` row, and it serves the same 112 M values. In the search trace it measured 0.04156 ms against 0.03795 ms for the winner (ratio 1.095, a single search measurement, not paired). The 1.11x and 1.09x figures are against `_TUNED` (0.0411 ms). Production's M = 1024 row is `t128x128x64x4_ks1_w4x4x1_gm0_pft`, measured 0.06152 ms in the search. Not re-measured as a paired comparison yet. The 4096 rows agree.
- Paired check against production's row (`--baseline production`, input seed 1, 40 interleaved reps, one GPU lease). The six routed M values, speedup of the winner over production, with p: 129 1.064 (5e-37), 160 1.099 (2e-28), 176 1.146 (6e-39), 200 1.060 (4e-23), 240 1.046 (9e-21), 256 1.071 (1e-25). Both configs were prebuilt on the CPU (4 launches, 0 failed), so the lease measured only. Output: `verify_vs_production_seed1.json`. Not covered: the other 106 routed M values, a second seed, and a single run per M. Also not covered: resource or spill reads, and an A/A control.
- Full routed sweep (same settings, all 112 routed M, one GPU lease, 0 builds). Speedup over production's row: median 1.066, min 1.002 (M = 225, p 0.84), max 1.149 (M = 170). Range 129 to 176: median 1.084; range 193 to 256: median 1.056. Five shapes are not significant at p < 0.01: M = 142, 145, 195, 196, 225. No routed M is slower than production. Output: `verify_vs_production_all_seed1.json`. The earlier six-shape run gave 1.064 at M = 129 and this run gave 1.049, so single-run values move by about 1 to 2 points. Not covered: a second seed, and resource or spill reads.
- Row prepared, not committed. The M = 256 row replaces the existing row in `aiter/configs/model_configs/qwen3_5_397b_bf16_tuned_gemm.csv` (line 60). That is one row per shape across the family (rule 3 of `aiter-config-shape`); no duplicate was added. Columns: `solidx` 132 (this checkout's catalog index; the table's old 2767 does not match this catalog, where production's row is 3208), `splitK` 4, `us` 19.494, `err_ratio` 0.011684, `tflops` 440.65, `bw` 1936.43. The `us` value is the mean of two winner rounds timed with the tuner's `run_perftest` (10 warmup, 101 iterations) in one session. Production's row measured 21.51 and 21.36 us in the same session, ratio about 1.10. The old table's 20.152 us matches the tuner harness, so the driver's harness (about 2x slower in absolute terms) is not the column's harness. Checks: the collision and CSV tests pass (56 tests); the real merged table serves the winner at exactly the 112 routed M values; M = 177 stays native. Row file: `op_tests/dump_data/tuning/flydsl_gemm_a16w16_prod/new_row_256.csv`.
- Routed sweep (same protocol, all 112 routed M: 129 to 176 and 193 to 256, seed 1, 40 reps). Speedup of the winner over production: min 1.033 (M 235), median 1.083, max 1.172 (M 164). 111 of 112 shapes have p below 0.05. Two shapes need a closer look: M 218 (1.065, p 0.0023) and M 226 (1.070 by median, p 0.83). The paired test does not confirm 226 even though its median ratio is 1.07, which points to a few outlier reps. Output: `verify_routed_sweep_seed1.json` and `.log`. Next: a second seed for all 112 and a look at 226's raw reps.
- Second seed (input seed 2, same protocol, all 112 routed M). Speedup min 1.009 (M 213), median 1.076, max 1.166. No shape is slower. 111 of 112 have p below 0.05; M 251 is 1.101 with p 0.16. M 226 is 1.096 with p 2.8e-24, so seed 1's p 0.83 was an outlier run. M 218 is 1.035 with p 1.4e-20 and M 235 is 1.040 with p 3.5e-15. Output: `verify_routed_sweep_seed2.json` and `.log`. Open: M 213 is the closest to 1.0 (1.009 on seed 2; 1.068 on seed 1), and M 251 is not significant on seed 2.
- Closer look at M 213 and M 251 (200 reps, seeds 1 and 2, one lease). M 213: 1.055 (p 3e-91) on seed 1 and 1.053 (p 2e-104) on seed 2. M 251: 1.066 (p 2e-51) on seed 1 and 1.109 (p 3e-152) on seed 2. The 40-rep p of 0.16 at M 251 was a power problem, not a reversal. Output: `verify_213_251_reps200_seed{1,2}.json` and `verify_213_251_reps200.log`. Both shapes hold the margin at 200 reps; the 1.009 at M 213 on seed 2 was the noisiest single run.
- Host note. The production lookup calls the C++ `get_padded_m`, which lives in `module_gemm_common`. That module does not link on this host (`-lamdhip64` not found), so the driver uses `padded_m_mirror`, a Python copy of `getPaddedM`. A first lease attempt failed inside that build, before any measurement.
- Staged, not committed: the new reference and the `SKILL.md` edit in `kernel-skills`, and the driver and this plan in `aiter`. The driver belongs in the separate AITER pull request. The staged copies are refreshed to match this record.

### Phase 4 — Select the evaluation families

This phase only chooses the families. Running the comparison is Phase 5. Pick 2 or 3 families from tickets already completed, ideally with different bottlenecks, such as one GEMM and one memory-bound op. Record the ticket, the bottleneck, and why the family is in the set.

- [ ] Survey completed tickets for candidate families.
- [ ] Select the set and record it in the table.
- [ ] Confirm the set is separate from the Phase 3 family.

| Family | Completed ticket | Bottleneck | Why this family |
| --- | --- | --- | --- |
| | | | |

### Phase 5 — Evaluation

Start only after Phase 3 and Phase 4 are checked. Same starting point, model, GPU, and time and token budget for both arms. Latency uses `knob-search-tuning`'s measurement rules.

- [ ] Arm A: current FlyDSL and AITER skills, without `kernel-family-authoring`.
- [ ] Arm B: the same plus `kernel-family-authoring`.
- [ ] For each selected family, record op-test pass, latency against the current AITER kernel, iterations and tokens to reach the result, and whether the result is reviewable as an AITER pull request.
- [ ] Report losses.
- [ ] Record a keep, revise, or drop recommendation.

Runs go through `flydsl_venv` and gpuq. Notes:

### Phase 6 — Land the skill

- [ ] Mention `kernel-family-authoring` on the `tuning` entry in `catalog.yaml`.
- [ ] Run `python3 tools/generate.py` and `python3 tools/validate.py` in `kernel-skills`.
- [ ] Open the `kernel-skills` pull request with the skill, the template, the checklist, and the worked example.
- [ ] Re-read the diff and confirm `knob-search-tuning` is untouched.
