"""Hint: rows a PR adds or removes on one side of a tuned/untuned CSV pair only.

Usage: tuning_coverage.py <repo> <base> <head>. A tuned CSV pairs with the one
untuned CSV in its folder whose name has the same tokens (`x_bf16_tuned_gemm` ~
`x_untuned_gemm_bf16`). The key is the untuned columns the tuned file also has,
minus tuner outputs. Only rows the PR changed are compared; legacy drift, moves
between files and runtime-merged or shared inputs are not modelled, so every line
is a question for the reviewer to check against the diff, not a verdict.
"""

import csv
import io
import json
import re
import subprocess
import sys
from pathlib import PurePosixPath as P

OUT = {
    "gfx",
    "cu_num",
    "kernelid",
    "kernelname",
    "kernelname1",
    "kernelname2",
    "solidx",
    "us",
    "us1",
    "us2",
    "tflops",
    "bw",
    "err_ratio",
    "errratio",
    "err1",
    "err2",
    "splitk",
    "libtype",
    "ksplit",
    "block_m",
    "run_1stage",
}
ALIAS = {
    "quanttype.per_128x128": "quanttype.per_1x128",  # the MoE tuner rewrites these
    "torch.float8_e4m3fnuz": "torch.float8_e4m3fn",
}
SKIP = ("paged_mqa_logits", "chunk_gdn_h_opt")  # tuned rows re-encode the input key
TUNED, UNTUNED = (
    re.compile(rf"(?i)(^|[_-]){w}(?=[_-]|$)") for w in ("tuned", "untuned")
)
SAMPLE = 10


def git(repo, *args):
    return subprocess.run(
        ["git", "-C", repo, *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    ).stdout


def canon(v):
    v = v.strip()
    try:
        return str(int(v))
    except ValueError:
        pass
    try:
        f = float(v)
        return str(int(f)) if f.is_integer() else repr(f)
    except ValueError:
        low = v.lower()  # pandas rewrites True/TRUE; no key differs only by case
        return ALIAS.get(low, low)


def tokens(path, marker):
    stem = marker.sub(r"\1", P(path).stem).lower()
    return P(path).parent, tuple(sorted(t for t in re.split(r"[_-]+", stem) if t))


def main(repo, base, head):
    base = git(repo, "merge-base", base, head).strip()
    diff = git(repo, "diff", "--no-ext-diff", "--no-renames", "--name-only", base, head)
    changed = {f for f in diff.split("\n") if f.lower().endswith(".csv")}
    files = changed | {
        f
        for f in git(repo, "ls-tree", "-r", "--name-only", head).split("\n")
        if f.lower().endswith(".csv")
    }

    def rows(rev, path):
        try:
            text = git(repo, "cat-file", "blob", f"{rev}:{path}").removeprefix("\ufeff")
        except subprocess.CalledProcessError:
            return [], []  # absent at this revision
        reader = csv.DictReader(io.StringIO(text))
        return [h.strip() for h in reader.fieldnames or []], [
            (reader.line_num, r) for r in reader
        ]

    untuned = {}
    for f in files:
        if UNTUNED.search(P(f).stem):
            untuned.setdefault(tokens(f, UNTUNED), []).append(f)
    out = []
    for t in sorted(f for f in files if TUNED.search(P(f).stem)):
        cands = untuned.get(tokens(t, TUNED), [])
        if t not in changed and not (len(cands) == 1 and cands[0] in changed):
            continue
        if any(s in t.lower() for s in SKIP):
            out.append(f"NOT_CHECKED {t}: tuned rows re-encode the input key")
            continue
        if len(cands) != 1:
            which = (
                f"several untuned CSVs match ({', '.join(sorted(cands))})"
                if cands
                else "no untuned CSV matches the name"
            )
            new = not cands and not rows(base, t)[0] and rows(head, t)[1]
            tag = "NEW_TUNED_WITHOUT_UNTUNED" if new else "UNPAIRED"
            out.append(f"{tag} {t}: {which}; not checked")
            continue
        u = cands[0]
        (uh, ub), (uh2, uhd), (th, tb), (th2, thd) = (
            rows(rev, p) for p, rev in ((u, base), (u, head), (t, base), (t, head))
        )
        cols = [
            c
            for c in (uh2 or uh)
            if c.lower() not in OUT
            and c in (th2 or th)
            and any((r.get(c) or "").strip() for _, r in ub + uhd)
        ]
        if not cols:
            out.append(f"NOT_CHECKED {t} <-> {u}: no shared input column")
            continue

        def keyed(rs, path, key_cols=cols):
            found = {}
            for line, r in rs:
                k = tuple(canon(r.get(c) or "") for c in key_cols)
                cells = json.dumps({c: r.get(c) for c in key_cols})
                found.setdefault(k, (line, f"{path}:{line}: {cells}"))
            return found

        TB, TH = keyed(tb, f"{t}@base"), keyed(thd, t)
        UB, UH = keyed(ub, f"{u}@base"), keyed(uhd, u)
        for tag, src, ks in (
            ("TUNED_NOT_IN_UNTUNED", TH, TH.keys() - TB.keys() - UH.keys()),
            ("UNTUNED_NOT_IN_TUNED", UH, UH.keys() - UB.keys() - TH.keys()),
            ("TUNED_REMOVED_UNTUNED_KEPT", TB, (TB.keys() - TH.keys()) & UH.keys()),
            ("UNTUNED_REMOVED_TUNED_KEPT", UB, (UB.keys() - UH.keys()) & TH.keys()),
        ):
            if ks:
                out.append(
                    f"{tag} {t} <-> {u} [key: {', '.join(cols)}]: {len(ks)} workloads"
                )
                out += [
                    f"  {src[k][1]}"
                    for k in sorted(ks, key=lambda k: src[k][0])[:SAMPLE]
                ]
                if len(ks) > SAMPLE:
                    out.append(f"  ... {len(ks) - SAMPLE} more")
    print(
        "\n".join(out) or "No tuned/untuned row mismatches in the CSVs this PR changes."
    )


if __name__ == "__main__":
    try:
        main(*sys.argv[1:4])
    except Exception as exc:  # noqa: BLE001 -- fetch.sh records the skip
        print(
            f"SKIPPED: tuning coverage could not run ({type(exc).__name__}: {exc}); "
            "review these CSVs manually"
        )
        sys.exit(1)
