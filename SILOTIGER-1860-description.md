Don't grow `knob-search-tuning`. Add a companion skill, `kernel-family-authoring`, that comes before tuning. It covers the component architecture, a template in `references/`, and a worked example on one existing family. Dependencies run one way, from `kernel-family-authoring` to `knob-search-tuning`. If the Aiter-integration route goes ahead, only the Aiter-specific parts need to move there.

## Background

rocKE's `KERNEL_AUTHORING.md` (rocm-libraries, `dnn-providers/hip-kernel-provider/rocke/`) teaches authors and agents to build a kernel family rather than a single kernel. Each kernel is a spec-driven builder whose tunable levers are knobs from day one, so the space can be searched before anyone concludes a gap is structural. Porting that discipline to FlyDSL is a way to try the approach on AITER kernels. FlyDSL's layout algebra should make the geometry side (tile sizes, thread and value layouts) easier than in rocKE.

FlyDSL already documents the API (`docs/kernel_authoring_guide.md`, the `flydsl-kernel-authoring` skill), the tuning levers (`docs/kernel_tuning_guide.md`), and autotuning (`docs/autotune_guide.md`, `flydsl.autotune`, available in the AITER-pinned FlyDSL 0.5.5; `autotune.py` is identical in 0.5.3 and 0.5.5). What is missing is the kernel-family discipline and a definition of done. Exhausting the levers that already exist is Phase 1 of `knob-search-tuning`. The new skill points there before a structural change, and does not restate that procedure.

## Skill

Add `kernel-family-authoring` in the `tuning` plugin, at `plugins/tuning/skills/kernel-family-authoring/`, beside `knob-search-tuning`. It is the procedure for authoring a kernel as a configurable family, and it comes before search-driven tuning. It links to the existing FlyDSL API and tuning docs instead of restating them.

The skill covers:

- The component architecture: a kernel family with multiple replaceable components and tunable knobs, and a builder that maps a configuration to a kernel.
- A template in `references/` that a new family can start from.
- A definition-of-done checklist for a new kernel family, a new knob, and a performance change. The performance row points at `knob-search-tuning`.
- A worked example that applies the template to one existing AITER FlyDSL kernel family. The skill contains the example: knobs as `fx.Constexpr` parameters, the validator, the `aiter.utility.tuning_search` search space and backend (`check` before timing), how the production subset is published, and a case-study note. Kernel changes that example needs may be a separate AITER pull request.

Write the skill `description` so it is selected both when starting a new kernel family and when a search needs a new component, a new base, or a structural lever. Keep `SKILL.md` to the procedure. The template lives in `references/`.

Before adding a structural component, the skill points at Phase 1 of `knob-search-tuning`, which exhausts the existing levers.

### FlyDSL bindings

| rocKE | FlyDSL / AITER |
| --- | --- |
| Spec dataclass + `build_*()` builder, no one-off scripts | `@flyc.jit` entry point whose structural levers are `fx.Constexpr` parameters |
| `__post_init__` rejects illegal knob combinations, which makes the cartesian sweep safe | A validator per family (pattern: `make_gemm_a16w16_param_and_validate`, `GemmConfigPruner` in `aiter/ops/flydsl/gemm_a16w16_policy.py`); geometry expressed and checked through layout algebra |
| New knob is default-off and leaves default output unchanged | New `Constexpr` defaults to today's behavior; existing op tests unchanged |
| Step 0: exhaustive lever sweep before any algorithm change | Point at Phase 1 of `knob-search-tuning` before adding a structural component. The search itself is that skill: a `SearchSpace` of `Param`s, hill climbing with lookback |
| Knob catalog | A knob catalog per FlyDSL family, cross-linked to `kernel_tuning_guide.md` |
| Correctness before speed; fp32-reference pruning of candidates | The tuning backend's `check` rejects numerically wrong candidates before timing; an AITER op test against a torch reference (`aiter-op-test`) |
| Sweep-only variants are `opt_in` (searchable, never auto-picked) | The full family stays searchable offline. Production dispatch and config CSVs expose only the selected subset, using the existing CSV format |
| Launcher cache key carries every input that changes the binary | Every constexpr that changes the binary is part of the AOT key and the `_run_compiled` `specialization_key` (`flydsl-aot-export`, `aiter/ops/flydsl/AGENTS.md`) |
| Replayable case study | The case-study note lives with the worked example in the skill |
| Same-session measurement | `knob-search-tuning`'s measurement rules: interleaved `measure_batch`, A/A checks, and paired ratios |

### What not to port

rocKE-only machinery stays behind: its paired Python and C++ code generators and the identical LLVM IR they must emit (including the per-LLVM-version checks), the stored reference outputs that get re-approved when output changes, the rule that `library` code may depend on `platform` but not the reverse, the hipDNN graph-node request contract (`KERNEL_AUTHORING` sections E and F), the SDPA routing appendix (H), and the CTest tier rules and `run_checks.py`.

## Dependencies

The only link is from `kernel-family-authoring` to `knob-search-tuning`. The new skill points at `knob-search-tuning` for the search. When a new component is a new base for an in-progress search, it hands off to Phase 6 round 4 of `knob-search-tuning`: re-sweep, and do not carry the previous winning set across the base change. Leave `knob-search-tuning` without a reference to `kernel-family-authoring`, including from Phase 1 and Phase 2.

The search engine is `aiter.utility.tuning_search`, on the unmerged branch `users/vpietila/tuning-search-framework`. Merging that branch is a prerequisite of a later AITER pull request that runs the example, not part of this skill change. Whether that merge counts as changing AITER's tuning infrastructure stays open for that later route.

## Aiter

If the Aiter-integration route goes ahead, only the Aiter-specific parts need to move there. The generic family guide stays in `kernel-family-authoring`. A later upstream of kernel-agnostic parts to FlyDSL is optional and is not part of this ticket.

This ticket does not edit AITER to link to the skill, and it does not edit `aiter/ops/flydsl/AGENTS.md`. The skill may link to that file when an AITER checkout contains it, and skip it otherwise.

If the worked example runs in AITER, it targets the pinned FlyDSL 0.5.5 (`requirements.txt`) and passes its op test. FlyDSL docs and skills are read from the `v0.5.5` tag, because the wheel ships no docs.

## Evaluation

The worked example in the skill stays one family. Separately, compare the guide on 2–3 kernel families from tickets already completed (list them in the report), ideally with different bottlenecks, such as one GEMM and one memory-bound op.

- Arm A: an agent with the current FlyDSL and AITER skills. Arm B: the same plus `kernel-family-authoring`. Same starting point, model, GPU, and time and token budget.
- Compare op-test pass, latency against the current AITER kernel under `knob-search-tuning`'s measurement rules, iterations and tokens to reach the result, and whether the result is reviewable as an AITER pull request.
- Report losses, and a keep, revise, or drop recommendation.

## Out of scope

- Turning on the FlyDSL autotune path in Attlas's agent loop. It is present and disabled.
- Changing AITER's tuning infrastructure or config CSV format.
- Shipping full kernel families to AITER main. How much of a family to upstream is decided separately.
- Editing `knob-search-tuning` for this work.
- Copying the whole skill into AITER.

## Done

- `plugins/tuning/skills/kernel-family-authoring/SKILL.md` exists, with the template under `references/`, the definition-of-done checklist, and the worked example of one existing AITER FlyDSL kernel family inside the skill.
- The skill `description` matches starting a family and adding a component, a new base, or a structural lever.
- `knob-search-tuning` has no link to `kernel-family-authoring`.
- The `tuning` entry in `catalog.yaml` mentions the new skill, and `python3 tools/generate.py` and `python3 tools/validate.py` have been run.
- The skill lands through a `kernel-skills` pull request.
- The evaluation report covers at least two kernel families.

## References

- rocKE: `KERNEL_AUTHORING.md`, `platform/dsl_docs/architecture/authoring_model.md`, `platform/dsl_docs/optimization/optimization_runbook.md` (Step 0, The Loop, section 12.1 Knob Catalog)
- FlyDSL: `docs/kernel_authoring_guide.md`, `docs/kernel_tuning_guide.md`, `docs/autotune_guide.md`, `kernels/norm/rmsnorm_autotune.py`, `kernels/norm/softmax_autotune.py`
- AITER: `aiter/ops/flydsl/AGENTS.md`, `aiter/ops/flydsl/gemm_a16w16_policy.py`, `aiter/ops/flydsl/pa_decode_tuning.py` (the only current AITER user of `flydsl.autotune`), skills `flydsl-kernel-authoring`, `flydsl-aot-export`, `aiter-op-test`, `aiter-config-shape`
- Existing skill: `kernel-skills`, `plugins/tuning/skills/knob-search-tuning/SKILL.md`
- Search engine: `aiter.utility.tuning_search`, on the unmerged branch `users/vpietila/tuning-search-framework`
