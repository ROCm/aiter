"""Guard against prompt / SKILL.md drift.

prompts/worker.md and prompts/refuter.md quote SKILL.md verbatim (the Step 8 Output rules and
the Step 7.7 text). If SKILL.md changes and the copies do not, they drift silently and the
agents start working from a stale standard. This check extracts each quoted block from SKILL.md
(between unique start/end anchors) and asserts it appears verbatim in the prompt. A changed block or moved anchor exits non-zero.
"""

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent


def _skill_md():
    """SKILL.md sits next to this file; do not ask git where the repo root is.

    `git rev-parse --show-toplevel` returns an empty string outside a checkout, and
    Path("", ".claude", ...) is then a RELATIVE path resolved against the caller's cwd.
    So the drift check died with FileNotFoundError on a clean `git archive HEAD` export
    -- which is what this PR's own description tells a reviewer to verify from, and the
    one place the check absolutely has to work. It passed everywhere it was tried
    because every trial was inside a git checkout.
    """
    return (HERE / "SKILL.md").read_text(encoding="utf-8")


CHECKS = [
    (
        "prompts/refuter.md",
        "## Step 7.7 — Independent refutation",
        "`rules.md` § Refutation has why.",
    ),
    (
        "prompts/worker.md",
        "**Output rules (strictly enforced):**",
        '- `⚠️ The benchmark may not include setup cost` — no "Author must" conclusion',
    ),
    (
        "prompts/worker.md",
        "## Step 7.8 — Design Assessment",
        "and an over-bar PR carries a split.",
    ),
]


def extract(text, start, end):
    i = text.find(start)
    if i < 0:
        return None
    j = text.find(end, i)
    if j < 0:
        return None
    return text[i : j + len(end)]


def main():
    skill = _skill_md()
    bad = 0
    for prompt, start, end in CHECKS:
        block = extract(skill, start, end)
        prompt_text = (HERE / prompt).read_text(encoding="utf-8")
        if block is None:
            print(f"❌ {prompt}: SKILL.md anchors not found — {start!r} .. {end!r}")
            bad += 1
        elif block in prompt_text:
            print(f"✅ {prompt}: quoted block matches SKILL.md verbatim ({len(block)} chars)")
        else:
            print(f"❌ {prompt}: quoted block DRIFTED from SKILL.md — re-copy the section verbatim")
            bad += 1
    print(f"{'OK' if bad == 0 else 'DRIFT'}: {bad} drift(s)")
    return bad


if __name__ == "__main__":
    sys.exit(main())
