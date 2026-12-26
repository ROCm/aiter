#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# Substitute the placeholders in prompts/<template>.md with this run's actual values, to stdout.
#   render.sh finder  <WORK> <finder>   (a finder, Steps 1-7.6a: finder-a or finder-b)
#   render.sh refuter <WORK> <seat>     (a Step 7.7 reader, in the seat `seat` made)
# The run is named, and the finder or seat in it by name, never by a path: which
# directory that is, is _panel.py's to say, by the rule every step uses (finder_dirs,
# seat_dir). The PR number is read from the run's pr_meta.json: nothing is typed by
# hand (hand entry errs).
set -euo pipefail
USAGE="usage: render.sh finder <WORK> <finder> | render.sh refuter <WORK> <seat>"
T="${1:?$USAGE}"
# `CDPATH=`: a relative name is the caller's directory, never one CDPATH finds.
RUN="$(CDPATH='' cd -- "${2:?$USAGE}" && pwd -P)"
NAME="${3:?$USAGE}"
HERE="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# The skill's Python is 3.10 or later; the prompt names that interpreter ({{PY}}), so an
# agent whose own `python3` is older runs the one checked here.
python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' || {
  echo "review-pr needs Python 3.10 or later as python3" >&2; exit 1; }
case "$T" in
  refuter|finder) ;;
  *) echo "$USAGE" >&2; exit 1 ;;
esac
# The directory the prompt is for: a finder's in the run, or a reader's seat.
DIR=$(python3 - "$HERE" "$T" "$RUN" "$NAME" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import _panel
step, run, name = sys.argv[2:5]
try:
    # A prompt is rendered at the stage of the step its agent runs before stopping:
    # a finder's `check`, a reader's `check-ballot` (_panel.STEP_STAGES).
    unfit = _panel.unfit_work("check" if step == "finder" else "check-ballot", run)
    if unfit:
        raise _panel.PanelError(unfit)
    if step == "finder":
        (where,) = _panel.finder_dirs([name], run)
    else:
        where = _panel.seat_dir(run, name)
except _panel.PanelError as exc:
    sys.exit(f"render.sh {step} {name}: {exc}")
print(where)
PY
)
TPL="$HERE/prompts/$T.md"
[ -f "$TPL" ] || { echo "no such template: $TPL" >&2; exit 1; }

# Substitution in python: no shell word-splitting of a value. {{SKILL}} is this skill's
# own checkout, the code running; {{PROJ}} the repository under review, as fetch.sh
# recorded it (scope.json `root`), wherever the skill itself lives. A reader's {{WORK}}
# is its seat, which holds every fact it reads; a finder's is the run.
TPL="$TPL" RUN="$RUN" DIR="$DIR" NAME="$NAME" T="$T" HERE="$HERE" python3 <<'PY'
import json,os,re,sys
R=os.environ['RUN']
d=json.load(open(os.path.join(R,'pr_meta.json'),encoding='utf-8'))
P=json.load(open(os.path.join(R,'scope.json'),encoding='utf-8')).get('root') or ''
if not P: sys.exit('no repository root in scope.json -- run fetch.sh first')
vals={
 'PR':     str(d.get('number') or ''),
 # The head the review reads, as git names it: `git -C {{PROJ}} show {{HEAD}}:<path>`.
 'HEAD':   str(d.get('headRefOid') or ''),
 # The interpreter checked above: the one every command of the prompt runs.
 'PY':     sys.executable,
 'RUN':    R,
 'WORK':   os.environ['DIR'] if os.environ['T'] == 'refuter' else R,
 'PROJ':   P,
 'SKILL':  os.environ['HERE'],
 # The finder's directory, or the reader's seat, and its name (SKILL.md Step 0, 7.7).
 'FINDER': os.environ['DIR'],
 'NAME':   os.environ['NAME'],
}
if not vals['PR']:    sys.exit('no PR number in pr_meta.json')
if not vals['HEAD']:  sys.exit('no headRefOid in pr_meta.json')
t=open(os.environ['TPL'],encoding='utf-8').read()
for k,v in vals.items(): t=t.replace('{{%s}}'%k, v)
un=sorted(set(re.findall(r'\{\{[A-Z]+\}\}', t)))
if un: print('warning: unsubstituted placeholders: '+' '.join(un), file=sys.stderr)
sys.stdout.write(t)
PY
