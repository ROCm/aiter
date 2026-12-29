# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A MessageQueue reclaimed by GC must not hang its process.

`close()` (also run by `__del__`) used to rely on `ctx.destroy()` to close the
queue's sockets. destroy() finds them through pyzmq's weakrefs, and GC clears
weakrefs to cyclic garbage before running `__del__`, so when the queue was
reclaimed from a reference cycle, destroy() skipped the open XPUB socket and
`zmq_ctx_term()` blocked forever.
"""

import selectors
import subprocess
import sys

from conftest import requires_built_aiter

requires_built_aiter()

# A writer queue (one local reader that never connects) in a reference cycle,
# then reclaimed by GC. "ready" comes first, so a slow `import aiter` is not
# mistaken for the hang.
_CHILD = """
import gc
from aiter.dist.shm_broadcast import MessageQueue

queue = MessageQueue(1, 1)
queue.cycle = queue
print("ready", flush=True)
del queue
gc.collect()
"""


def test_a_queue_collected_from_a_cycle_does_not_hang():
    proc = subprocess.Popen(
        [sys.executable, "-c", _CHILD], stdout=subprocess.PIPE, text=True
    )
    try:
        # Bounded too: a child stuck before "ready" must not hang the run.
        with selectors.DefaultSelector() as sel:
            sel.register(proc.stdout, selectors.EVENT_READ)
            assert sel.select(300), "child did not start within 300s"
        assert proc.stdout.readline().strip() == "ready", "child failed to start"
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            raise AssertionError("the process hung in MessageQueue.__del__") from None
    finally:
        proc.kill()
        proc.wait()
    assert proc.returncode == 0
