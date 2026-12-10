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

- The driver is a new AITER file, `op_tests/tune_flydsl_gemm_a16w16.py`. It is the first `tune_*.py` driver in the repo, so the skill's "copy an existing driver" advice has nothing to copy yet. It stays untracked here and goes in the separate AITER pull request.
- `--baseline tuned` (the default) uses the row of the op test's `_TUNED` table for the shape. `--baseline default` uses `gemm_a16w16`'s own defaults. The defaults gave 2.9x, 1.7x, and 1.02x for 256, 1024, and 4096 M. The tuned rows gave 1.18x, 1.07x, and 1.015x. `_TUNED` stands in for the dispatcher pick. A production run baselines against its tuned CSV rows.
- `FLYDSL_GPU_ARCH=gfx950` lets the validator run with no device access, so space and validity checks run outside a gpuq lease.

Run record (2026-12-10), all from `/workspaces/aiter/flydsl_venv/bin/python`, FlyDSL 0.5.5, one gfx950 GPU per lease through `gpuq`, GPU phases only:

- Self-test: four planted output faults, all caught (NaN, zeroed tile, constant offset, 3% scale). Re-run after the black and ruff pass: still passes.
- Search, `hill`, 64 evaluations per problem, tuned baseline. Seed 0: 256x4096x4096 1.18x (p 0.006), 1024x4096x4096 1.07x (p 0.002), 4096x4096x4096 1.015x (p 0.077). Seed 1: 1.22x, 1.10x, 1.00x (p 1.0).
- Op test with the tuned rows: passed, error 0.
- Winners round-trip through `flydsl_hgemm_kernel_name` and `get_flydsl_hgemm_kernel_params`. Nothing was written to a CSV.
- Driver passes `black` and `ruff check` from the venv. Not yet checked with the CI-pinned ruff 0.16.0.
- Open gaps, listed in the example: no resource or spill read, no A/A, no recompiled copy, no held-out set, no route table, no planted faults in kernel source.
- Staged, not committed (2026-12-10): the new reference and the `SKILL.md` edit in `kernel-skills`, and the driver and this plan in `aiter`. The driver belongs in the separate AITER pull request.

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
