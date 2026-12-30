# Where this skill's judgement comes from

`SKILL.md` is the **review procedure**: what each step fetches, what each gate requires,
what the finders and the readers are asked. It does not invent the standard it applies;
the two documents here hold it, and both are cited rather than replaced.

- **`maintainer-lens.md`** — the maintainer's lens: what aiter's maintainers have asked
  for on aiter PRs and what earlier reviews missed (its §3.4 host-time threshold is the
  bar K6 and `REVIEW.md` point at).
- **`rule-catalog.md`** — the team rule catalog. `_rules_data.py` shares its A–G, M, T,
  P and HK taxonomy and rule ids; `triage.py`'s FAMILIES table, not the catalog, decides
  which rules a diff derives.

This lives here rather than in `SKILL.md` because `SKILL.md` is injected into every review
prompt; provenance a reviewer reads once does not need to cost attention on every run.
