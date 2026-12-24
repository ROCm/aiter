"""One exact seven-row permutation, preserving the complete native body."""

import hashlib


ORIGINAL_ASM_SHA256 = "b88478adb1afa7ff42b9771ab86498d83d76a6068bbe5c4761ec40c9171e92aa"
CANDIDATE_ASM_SHA256 = "bf44790bd04497504e744bd5c981b83ea25e75f05c1bc8f0f331cae6cab32a11"
FIRST = 243
STOP = 250
PERMUTATION = (3, 4, 5, 6, 0, 1, 2)
ORIGINAL_ROWS = (
    "s_wait_dscnt 0x0",
    "s_barrier_signal -1",
    "s_barrier_wait 0xffff",
    "s_wait_alu depctr_vm_vsrc(0)",
    "s_clause 0x1",
    "global_load_b64 v[226:227], v97, s[12:13]",
    "global_load_b64 v[228:229], v97, s[14:15]",
)


def reorder_native_metadata(body):
    assert hashlib.sha256(body.encode("utf-8")).hexdigest() == ORIGINAL_ASM_SHA256
    rows = body.splitlines(keepends=True)
    assert len(rows) == 6497
    assert tuple(row.strip() for row in rows[FIRST:STOP]) == ORIGINAL_ROWS
    result = "".join(rows[:FIRST] + [rows[FIRST + i] for i in PERMUTATION] + rows[STOP:])
    assert hashlib.sha256(result.encode("utf-8")).hexdigest() == CANDIDATE_ASM_SHA256
    return result
