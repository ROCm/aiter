# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The runtime refusing a call: an error of its own type.

Host code that picks a kernel raises one of these where the call as it is
(this token count, this shape, this output buffer) is one it does not
serve. Each is also the built-in error such a refusal was before, so a
caller that catches ``ValueError`` or ``NotImplementedError`` still does.

The FlyDSL call replay (``aiter/aot/flydsl/call_replay.py``) replays an
entry call at every token count, and tells a refusal (the token count
requests no kernel) from a failure of the replay itself by this type and
nothing else: an error of any other type fails the replay. A check that
refuses a call by its token count, or by a size that follows from it,
therefore raises one of these.
"""

from __future__ import annotations


class Unsupported(Exception):
    """The runtime does not serve this call."""


class UnsupportedValue(Unsupported, ValueError):
    pass


class UnsupportedRuntime(Unsupported, RuntimeError):
    pass


class UnsupportedOperation(Unsupported, NotImplementedError):
    pass


class UnsupportedAssertion(Unsupported, AssertionError):
    pass
