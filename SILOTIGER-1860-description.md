Don't grow `knob-search-tuning`. Add a companion skill, `kernel-family-authoring`, that comes before tuning. It covers the component architecture, a template in `references/`, and a worked example on one existing family. Dependencies run one way, from `kernel-family-authoring` to `knob-search-tuning`. If the Aiter-integration route goes ahead, only the Aiter-specific parts need to move there.

## Skill

Add `kernel-family-authoring` in the `tuning` plugin, at `plugins/tuning/skills/kernel-family-authoring/`, beside `knob-search-tuning`. It is the procedure for authoring a kernel as a configurable family, and it comes before search-driven tuning.

The skill covers:

- The component architecture: a kernel family with multiple replaceable components and tunable knobs, and a builder that maps a configuration to a kernel.
- A template in `references/` that a new family can start from.
- A worked example that applies the template to one existing kernel family.

Write the skill `description` so it is selected both when starting a new kernel family and when a search needs a new component, a new base, or a structural lever. Keep `SKILL.md` to the procedure. The template lives in `references/`.

## Dependencies

The only link is from `kernel-family-authoring` to `knob-search-tuning`. The new skill points at `knob-search-tuning` for the search. When a new component is a new base for an in-progress search, it hands off to Phase 6 round 4 of `knob-search-tuning`: re-sweep, and do not carry the previous winning set across the base change. Leave `knob-search-tuning` without a reference to `kernel-family-authoring`, including from Phase 1 and Phase 2.

## Aiter

If the Aiter-integration route goes ahead, only the Aiter-specific parts need to move there. The generic family guide stays in `kernel-family-authoring`.

## Done

- `plugins/tuning/skills/kernel-family-authoring/SKILL.md` exists, with the template under `references/`, and the worked example is one existing kernel family.
- The skill `description` matches starting a family and adding a component, a new base, or a structural lever.
- `knob-search-tuning` has no link to `kernel-family-authoring`.
- The `tuning` entry in `catalog.yaml` mentions the new skill, and `python3 tools/generate.py` and `python3 tools/validate.py` have been run.
