# Prompt templates

Placeholders: `{{PR}}` `{{SKILL}}` `{{PROJ}}`, `{{HEAD}}` the head commit, `{{PY}}` the
Python render.sh checked, `{{RUN}}` the run, `{{NAME}}` the finder or
seat the prompt is rendered for, `{{FINDER}}` its directory, and `{{WORK}}` the directory
it works in (SKILL.md Step 0, Step 7.7). Each is rendered by name, never by a path:

- `finder.md` -- a finder, `render.sh finder <WORK> finder-a` (or `finder-b`): a fresh
  agent that runs Steps 1–7.6a and writes `card.json`, `steps.json` and
  `findings.jsonl` in its directory. `{{WORK}}` is the run.
- `refuter.md` -- the Step 7.7 reader, `render.sh refuter <WORK> reader-<k>`: a fresh
  agent in its own seat, writes `ballot.jsonl` there. `{{WORK}}` is its seat.

Each points the agent at SKILL.md rather than restating it, so the standard has one copy.
