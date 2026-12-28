# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The process a warm-up runs its replay in (``aot_warm_up._replay``)::

    python aot_warm_up_child.py <sys.path> <parent pid> <module> [argument ...]

It imports ``module`` and calls its ``main()`` (every replay module has
one), unlike ``python -m``, which would run a second copy of it as
``__main__``, apart from the module its hooks are resolved in. ``sys.path``
is the parent's, joined with ``os.pathsep``, so that the replay imports the
aiter, FlyDSL and torch its parent did: ``python -m`` would look in the
working directory first, where another checkout may be, and nowhere a path
the parent added at run time points; another FlyDSL would file the entries
under another fingerprint. And it ends with its parent from the start, not
only once the replay has imported aiter and asked for that itself
(``common.die_with_parent``): a parent killed in between would leave a replay
running that nothing waits for.

This file imports nothing of aiter: it runs before the path is set.
"""

import ctypes
import importlib
import os
import signal
import sys

_PR_SET_PDEATHSIG = 1  # <linux/prctl.h>


def main() -> None:
    paths, parent, module = sys.argv[1:4]
    del sys.argv[1:4]
    try:
        ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_PDEATHSIG, signal.SIGTERM)
    except (AttributeError, OSError):
        pass  # not Linux
    if os.getppid() != int(parent):
        sys.exit("the process that started this warm-up has ended")
    sys.path[:] = paths.split(os.pathsep)
    sys.argv[0] = module
    importlib.import_module(module).main()


if __name__ == "__main__":
    main()
