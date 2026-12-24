"""CI validation only, not for merge: run the 2D prefill gate tests and a few power-of-2 controls."""

import pytest

NEW = "test_unified_attn_prefill_non_pow2_queries_per_kv_gfx1250"
CONTROL = "test_triton_unified_attn"
CONTROL_PARAMS = {
    "backend": "gluon",
    "head_size": 128,
    "sliding_window": None,
    "soft_cap": None,
    "num_blocks": 2048,
    "shuffled_kv_cache": False,
    "seq_lens": [(512, 512)],
}


def _keep(item):
    name = getattr(item, "originalname", None)
    if name == NEW:
        return True
    if name != CONTROL:
        return False
    p = item.callspec.params
    return str(p["q_dtype"]) == str(p["kv_dtype"]) == "torch.bfloat16" and all(
        p[k] == v for k, v in CONTROL_PARAMS.items()
    )


def pytest_collection_modifyitems(items):
    items[:] = [i for i in items if _keep(i)]


def pytest_sessionfinish(session, exitstatus):
    # the CI collects each file on its own and stops at a file without tests
    if (
        session.config.option.collectonly
        and exitstatus == pytest.ExitCode.NO_TESTS_COLLECTED
    ):
        session.exitstatus = pytest.ExitCode.OK
