# SPDX-License-Identifier: MIT
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.

import subprocess
import sys
import warnings

import pytest
import torch
from scipy import stats

from aiter.ops import sampling  # noqa: F401

torch.set_default_device("cuda")


def _to_tensor_scalar_tuple(x):
    if isinstance(x, torch.Tensor):
        return (x, 0)
    else:
        return (None, x)


@pytest.mark.parametrize("batch_size", [1, 19, 99, 989])
@pytest.mark.parametrize("vocab_size", [111, 500, 32000, 128256])
@pytest.mark.parametrize("p", [0.1, 0.5, 0.9])
def test_top_p_sampling(batch_size, vocab_size, p):
    torch.manual_seed(42)
    eps = 1e-4
    pre_norm_prob = torch.rand(batch_size, vocab_size).to(0)
    normalized_prob = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)
    sorted_prob, indices = torch.sort(normalized_prob, descending=False)
    cdf = torch.cumsum(sorted_prob, dim=-1)
    mask = torch.zeros(batch_size, vocab_size, dtype=torch.int32).to(0)
    mask.scatter_add_(1, indices, (cdf > (1 - p) - eps).int())

    num_trials = 1000
    for _ in range(num_trials):
        samples = torch.ops.aiter.top_p_sampling_from_probs(
            normalized_prob, None, *_to_tensor_scalar_tuple(p), deterministic=True
        )
        assert torch.all(samples < vocab_size) and torch.all(samples >= 0)
        assert torch.all(mask[torch.arange(batch_size), samples] == 1)


@pytest.mark.parametrize("batch_size", [1, 19, 99, 989])
@pytest.mark.parametrize("vocab_size", [111, 500, 32000, 128256])
@pytest.mark.parametrize("k", [10, 100, 500])
def test_top_k_renorm_probs(batch_size, vocab_size, k):
    if k > vocab_size:
        pytest.skip("k should be less than vocab_size")
    torch.manual_seed(42)
    pre_norm_prob = torch.rand(batch_size, vocab_size).to(0)
    normalized_prob = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)
    sorted_prob, _ = torch.sort(normalized_prob, descending=True)
    pivot = sorted_prob[:, k - 1]
    mask = (normalized_prob >= pivot.unsqueeze(-1)).int()
    renorm_prob_ground_truth = normalized_prob.clone()
    renorm_prob_ground_truth[mask == 0] = 0
    renorm_prob_ground_truth = renorm_prob_ground_truth / renorm_prob_ground_truth.sum(
        dim=-1, keepdim=True
    )

    renorm_prob = torch.ops.aiter.top_k_renorm_probs(
        normalized_prob, *_to_tensor_scalar_tuple(k)
    )
    for i in range(batch_size):
        torch.testing.assert_close(
            renorm_prob_ground_truth[i],
            renorm_prob[i],
            rtol=1e-3,
            atol=1e-3,
        )


@pytest.mark.parametrize("batch_size", [2, 19, 99])
@pytest.mark.parametrize("vocab_size", [500, 32000, 128256])
def test_top_k_renorm_probs_per_row_k(batch_size, vocab_size):
    """Per-row top-k tensor: small k, k > 50, and disabled (k == vocab_size).

    Exercise per-row k independently of the scalar placeholder, including
    values above the historical host-side default of 50.
    """
    torch.manual_seed(42)
    pre_norm_prob = torch.rand(batch_size, vocab_size).to(0)
    normalized_prob = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)

    choices = [10, 100, vocab_size]
    k_arr = torch.tensor(
        [choices[i % len(choices)] for i in range(batch_size)], dtype=torch.int32
    )

    sorted_prob, _ = torch.sort(normalized_prob, descending=True)
    renorm_prob_ground_truth = normalized_prob.clone()
    for i in range(batch_size):
        k = int(k_arr[i])
        if k < vocab_size:
            pivot = sorted_prob[i, k - 1]
            renorm_prob_ground_truth[i][normalized_prob[i] < pivot] = 0
    renorm_prob_ground_truth = renorm_prob_ground_truth / renorm_prob_ground_truth.sum(
        dim=-1, keepdim=True
    )

    renorm_prob = torch.ops.aiter.top_k_renorm_probs(
        normalized_prob, *_to_tensor_scalar_tuple(k_arr)
    )
    for i in range(batch_size):
        torch.testing.assert_close(
            renorm_prob_ground_truth[i],
            renorm_prob[i],
            rtol=1e-3,
            atol=1e-3,
        )


@pytest.mark.parametrize("disabled_k", [-1, 0])
@pytest.mark.parametrize("mode", ["scalar", "uniform_tensor", "mixed_tensor"])
@pytest.mark.parametrize("vocab_size", [17, 500, 128256])
def test_top_k_renorm_probs_disabled(disabled_k, mode, vocab_size):
    """Disabled rows preserve the distribution and remain safe to sample."""
    torch.manual_seed(42)
    ks = [disabled_k] * 6
    if mode == "mixed_tensor":
        ks = [disabled_k, 10, 100, vocab_size, vocab_size + 1, disabled_k]
    probs = torch.randn(len(ks), vocab_size).softmax(dim=-1)
    original_probs = probs.clone()
    k_arr = None if mode == "scalar" else torch.tensor(ks, dtype=torch.int32)
    original_k = None if k_arr is None else k_arr.clone()
    # A tensor must take precedence over even a positive scalar placeholder.
    k_scalar = disabled_k if k_arr is None else 1

    result = torch.ops.aiter.top_k_renorm_probs(probs, k_arr, k_scalar)
    expected = probs.clone()
    for row, k in enumerate(ks):
        if 0 < k < vocab_size:
            pivot = probs[row].topk(k).values[-1]
            expected[row].masked_fill_(probs[row] < pivot, 0)
    expected /= expected.sum(dim=-1, keepdim=True)

    assert torch.isfinite(result).all()
    assert (result >= 0).all()
    torch.testing.assert_close(result.sum(dim=-1), torch.ones(len(ks)))
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-7)
    assert torch.equal(result > 0, expected > 0)
    torch.testing.assert_close(probs, original_probs, rtol=0, atol=0)
    if k_arr is not None:
        assert torch.equal(k_arr, original_k)

    # Check probabilities first so a regression cannot poison the GPU context
    # with the downstream multinomial assertion seen in ATOM #3967.
    samples = torch.multinomial(result, num_samples=32, replacement=True)
    assert (expected.gather(1, samples) > 0).all()


_RADIX_ROWSTART_SRC = """
#include "sampling.cuh"
extern "C" void {{func_name}}(void* in, void* row_starts, void* row_ends,
                              void* out, void* out_idx, void* pivot, void* norm,
                              int len, int k, void* stream) {
    auto s = reinterpret_cast<hipStream_t>(stream);
    size_t buf_size = 0;
    radix_topk::standalone_stable_radix_10bits<float, int, true>(
        nullptr, buf_size, (float*)in, 1, (int64_t)len, (int*)row_starts,
        (int*)row_ends, k, (float*)out, (int*)out_idx, true, s);
    void* buf = nullptr;
    (void)hipMalloc(&buf, buf_size);
    radix_topk::standalone_stable_radix_10bits<float, int, true>(
        buf, buf_size, (float*)in, 1, (int64_t)len, (int*)row_starts,
        (int*)row_ends, k, (float*)out, (int*)out_idx, true, s, 0,
        (float*)pivot, (float*)norm, nullptr);
    (void)hipStreamSynchronize(s);
    (void)hipFree(buf);
}
"""


# No public op passes rowStarts to radix_topk_one_block_kernel, so call it via a shim.
@pytest.mark.parametrize(
    "length,k,row_start,row_end",
    [(4096, 8, 1000, 1005), (1024, 3, 512, 1024)],  # copy path, radix path
)
def test_radix_topk_row_start(length, k, row_start, row_end):
    from jinja2 import Template

    from csrc.cpp_itfs.torch_utils import torch_to_c_types
    from csrc.cpp_itfs.utils import AITER_CORE_DIR, compile_template_op

    d = f"{AITER_CORE_DIR}/csrc/cpp_itfs"
    func = compile_template_op(
        Template(_RADIX_ROWSTART_SRC),
        "test_radix_topk_row_start",
        [f"{d}/utils.h", f"{d}/sampling/sampling.cuh", f"{d}/sampling/vec_dtypes.cuh"],
    )

    torch.manual_seed(0)
    probs = (torch.randperm(length) + 1).float().unsqueeze(0) / length
    starts = torch.tensor([row_start], dtype=torch.int32)
    ends = torch.tensor([row_end], dtype=torch.int32)
    out = torch.empty(1, k)
    out_idx = torch.empty(1, k, dtype=torch.int32)
    pivot = torch.empty(1)
    norm = torch.empty(1)
    func(
        *torch_to_c_types(
            probs,
            starts,
            ends,
            out,
            out_idx,
            pivot,
            norm,
            length,
            k,
            torch.cuda.current_stream(),
        )
    )

    n = min(k, row_end - row_start)
    ref_vals, ref_idx = probs[0, row_start:row_end].topk(n)
    got_idx = out_idx[0, :n].long()
    assert torch.equal(got_idx.sort().values, (ref_idx + row_start).sort().values)
    assert torch.equal(out[0, :n], probs[0, got_idx])
    torch.testing.assert_close(norm[0], 1.0 / ref_vals.sum(), rtol=1e-4, atol=0)
    ref_pivot = ref_vals[-1].item() if row_end - row_start > k else 0.0
    assert pivot[0].item() == ref_pivot


# Runs in a child process: the workspace is a function-local `static`, malloc'd
# once per process, so a process that already called this op is a spent trial.
_MIXED_TOP_K_BATCH = """
import torch
from aiter.ops import sampling  # noqa: F401

torch.set_default_device("cuda")

vocab_size = {vocab_size}
probs = torch.rand(2, vocab_size)
probs = probs / probs.sum(dim=-1, keepdim=True)

# One request setting top_k, one leaving it disabled: the mixture vLLM
# produces when both land in the same sampler batch.
top_k_arr = torch.tensor([50, vocab_size], dtype=torch.int32)
out = torch.ops.aiter.top_k_renorm_probs(probs, top_k_arr, 0)
torch.cuda.synchronize()
assert torch.isfinite(out).all()
"""


def test_top_k_renorm_probs_mixed_batch_does_not_fault():
    """Regression guard for the out-of-bounds workspace write.

    The overrun runs off the end, past everything that is read back, so the
    values stay correct and there is nothing to assert but survival. The vocab
    is oversized on purpose: at ~160K the ~640 KB overrun usually hides in the
    allocator's 2 MB slack, while 1M puts it ~4 MB out. MI355X: 5/5 fresh
    processes abort before the fix, 6/6 pass after.
    """
    proc = subprocess.run(
        [sys.executable, "-c", _MIXED_TOP_K_BATCH.format(vocab_size=1 << 20)],
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert proc.returncode == 0, (
        f"top_k_renorm_probs faulted on a mixed top-k batch, k = [50, {1 << 20}]\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


@pytest.mark.parametrize("batch_size", [1, 19, 99, 989])
@pytest.mark.parametrize("vocab_size", [111, 500, 32000, 128256])
@pytest.mark.parametrize("p", [0.1, 0.5])
@pytest.mark.parametrize("k", [1, 10, 50])
def test_top_k_top_p_joint_sampling_from_probs(batch_size, vocab_size, p, k):
    torch.manual_seed(42)
    # if p == 0.1:
    #     k = int(vocab_size * 0.5)
    # elif p == 0.5:
    #     k = int(vocab_size * 0.1)
    # else:
    #     raise ValueError("p not recognized")
    eps = 1e-4
    pre_norm_prob = torch.rand(batch_size, vocab_size)
    normalized_prob = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)
    # top-p mask
    sorted_prob, indices = torch.sort(normalized_prob, descending=False)
    cdf = torch.cumsum(sorted_prob, dim=-1)
    mask_top_p = torch.zeros(batch_size, vocab_size, dtype=torch.int32)
    mask_top_p.scatter_add_(1, indices, (cdf > (1 - p) - eps).int())
    # top-k mask
    sorted_prob, _ = torch.sort(normalized_prob, descending=True)
    pivot = sorted_prob[:, k - 1]
    mask_top_k = (normalized_prob >= pivot.unsqueeze(-1)).int()
    # overall mask
    mask = torch.minimum(mask_top_p, mask_top_k)
    top_p_tensor = torch.full((batch_size,), p)
    top_k_tensor = torch.full((batch_size,), k)

    num_trials = 1000
    for _ in range(num_trials):
        samples = torch.ops.aiter.top_k_top_p_sampling_from_probs(
            normalized_prob,
            None,
            *_to_tensor_scalar_tuple(top_k_tensor),
            *_to_tensor_scalar_tuple(top_p_tensor),
            deterministic=True,
        )
        assert torch.all(samples < vocab_size) and torch.all(samples >= 0)
        assert torch.all(mask[torch.arange(batch_size), samples] == 1), normalized_prob[
            torch.arange(batch_size), samples
        ]


@pytest.mark.parametrize("disabled_k", [-1, 0])
@pytest.mark.parametrize("mode", ["scalar", "uniform_tensor", "mixed_tensor"])
@pytest.mark.parametrize("vocab_size", [17, 500, 128256])
@pytest.mark.parametrize("p", [0.5, 1.0])
def test_top_k_top_p_sampling_disabled_top_k(disabled_k, mode, vocab_size, p):
    """k <= 0 disables top-k, as in top_k_renorm_probs.

    With the same RNG state, a disabled row must draw exactly the token that
    k == vocab_size (which keeps every candidate) draws.
    """
    torch.manual_seed(42)
    ks = [disabled_k] * 6
    if mode == "mixed_tensor":
        ks = [disabled_k, 1, 10, vocab_size, vocab_size + 1, disabled_k]
    probs = torch.randn(len(ks), vocab_size).softmax(dim=-1)
    ref_ks = [vocab_size if k <= 0 else k for k in ks]
    if mode == "scalar":
        args, ref_args = (None, disabled_k), (None, vocab_size)
    else:
        # A tensor must take precedence over a positive scalar placeholder.
        args = (torch.tensor(ks, dtype=torch.int32), 1)
        ref_args = (torch.tensor(ref_ks, dtype=torch.int32), 1)

    for seed in range(20):
        torch.manual_seed(seed)
        samples = torch.ops.aiter.top_k_top_p_sampling_from_probs(
            probs, None, *args, None, p, deterministic=True
        )
        torch.manual_seed(seed)
        expected = torch.ops.aiter.top_k_top_p_sampling_from_probs(
            probs, None, *ref_args, None, p, deterministic=True
        )
        assert torch.equal(samples, expected), (seed, samples, expected)


def _create_controlled_probs(scenario: str, vocab_size: int = 1000):
    """
    Create probability distributions with well-separated values where
    floating-point calculation errors cannot affect the top-k/top-p boundary.

    Returns: (probs, k, p, expected_valid_tokens)
    """
    probs = torch.zeros(vocab_size)

    if scenario == "dominant":
        # Single dominant token - should always be selected
        probs[0] = 0.92
        probs[1:10] = 0.008  # 9 * 0.008 = 0.072
        probs[10:] = 0.008 / (vocab_size - 10)  # Remaining ~0.008
        probs = probs / probs.sum()  # Normalize
        k, p = 10, 0.9
        # Token 0 alone has prob > 0.9, so it's the only valid token under top-p
        expected_valid = {0}

    elif scenario == "topk_sep":
        # Clear top-k separation: top-10 have 0.09 each, rest have tiny probs
        probs[:10] = 0.09  # Sum = 0.9
        probs[10:] = 0.1 / (vocab_size - 10)  # Sum = 0.1
        probs = probs / probs.sum()
        k, p = 10, 1.0
        # Only top-k matters (p=1.0), gap is 0.09 vs ~0.0001
        expected_valid = set(range(10))

    elif scenario == "topp_boundary":
        # Clear top-p boundary: cumsum reaches p at a well-defined point
        probs[0] = 0.50
        probs[1] = 0.31
        probs[2] = 0.10
        probs[3] = 0.05
        probs[4:] = 0.04 / (vocab_size - 4)
        probs = probs / probs.sum()
        k, p = 100, 0.8
        # Cumsum: 0.50, 0.81, 0.91, 0.96, ...
        # Top-p=0.8 includes tokens 0,1 (cumsum exceeds 0.8 at token 1)
        expected_valid = {0, 1}

    elif scenario == "both_active":
        # Both constraints active: top-k limits more than top-p
        probs[:5] = 0.15  # Sum = 0.75
        probs[5:10] = 0.04  # Sum = 0.20
        probs[10:] = 0.05 / (vocab_size - 10)  # Sum = 0.05
        probs = probs / probs.sum()
        k, p = 5, 0.95
        # Top-k=5 limits to tokens 0-4
        # Top-p=0.95 would allow tokens 0-9, but k=5 is stricter
        # Gap between token 4 (0.15) and token 5 (0.04) is clear
        expected_valid = set(range(5))

    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    return probs, k, p, expected_valid


@pytest.mark.parametrize(
    "scenario", ["dominant", "topk_sep", "topp_boundary", "both_active"]
)
@pytest.mark.parametrize("batch_size", [1, 10, 100])
def test_top_k_top_p_deterministic_controlled(scenario, batch_size):
    """
    Test with controlled probability distributions where
    floating-point calculation errors cannot affect the outcome.
    """
    torch.manual_seed(42)

    probs_single, k, p, expected_valid = _create_controlled_probs(scenario)

    # Expand to batch
    probs = probs_single.unsqueeze(0).expand(batch_size, -1).contiguous()

    num_trials = 100
    for trial in range(num_trials):
        samples = torch.ops.aiter.top_k_top_p_sampling_from_probs(
            probs,
            None,
            *_to_tensor_scalar_tuple(k),
            *_to_tensor_scalar_tuple(p),
            deterministic=True,
        )

        # Verify all samples are within expected valid set
        for b in range(batch_size):
            sample_val = samples[b].item()
            assert sample_val in expected_valid, (
                f"Scenario '{scenario}', trial {trial}, batch {b}: "
                f"sampled token {sample_val} not in expected valid set {expected_valid}"
            )


# Statistical Equivalence Test - Verify the sampling distribution matches the expected theoretical
# distribution using chi-squared goodness-of-fit test.


def _compute_expected_distribution(probs, k, p, eps=1e-4):
    """
    Compute the theoretical probability distribution that the kernel should
    sample from after applying top-k and top-p filtering.

    Args:
        probs: [batch_size, vocab_size] - normalized input probabilities
        k: top-k parameter
        p: top-p parameter
        eps: tolerance for boundary comparison (matches kernel behavior)

    Returns:
        [batch_size, vocab_size] - expected sampling probabilities (normalized)
    """
    batch_size, vocab_size = probs.shape
    expected = torch.zeros_like(probs)

    for b in range(batch_size):
        # Step 1: Find top-k mask (tokens with prob >= k-th highest)
        sorted_probs_desc, _ = torch.sort(probs[b], descending=True)
        pivot_k = sorted_probs_desc[k - 1]
        mask_topk = probs[b] >= pivot_k

        # Step 2: Find top-p mask (tokens in cumulative sum up to p)
        sorted_probs_asc, indices_asc = torch.sort(probs[b], descending=False)
        cdf = torch.cumsum(sorted_probs_asc, dim=0)
        # Tokens where CDF > (1-p) - eps are in the top-p set
        in_topp_sorted = cdf > (1 - p) - eps
        mask_topp = torch.zeros(vocab_size, dtype=torch.bool, device=probs.device)
        mask_topp[indices_asc] = in_topp_sorted

        # Step 3: Valid set = intersection of top-k AND top-p
        valid_mask = mask_topk & mask_topp

        # Step 4: Normalize probabilities among valid tokens
        valid_probs = probs[b] * valid_mask.float()
        prob_sum = valid_probs.sum()
        if prob_sum > 0:
            expected[b] = valid_probs / prob_sum

    return expected


def _compute_frequencies(samples, vocab_size, batch_size):
    """
    Count how often each token was sampled.

    Args:
        samples: list of [batch_size] tensors (num_samples total)
        vocab_size: size of vocabulary
        batch_size: batch dimension

    Returns:
        [batch_size, vocab_size] - observed frequencies (counts)
    """
    # Stack all samples: [num_samples, batch_size]
    stacked = torch.stack(samples, dim=0).cpu()

    freq = torch.zeros(batch_size, vocab_size)
    for b in range(batch_size):
        freq[b] = torch.bincount(stacked[:, b], minlength=vocab_size).float()

    return freq


@pytest.mark.parametrize("batch_size", [1, 10, 50])
@pytest.mark.parametrize("vocab_size", [100, 1000, 10000])
@pytest.mark.parametrize("k,p", [(10, 0.9), (50, 0.5), (100, 0.95), (5, 0.3)])
def test_top_k_top_p_statistical_distribution(batch_size, vocab_size, k, p):
    """
    Verify the sampling distribution matches the expected theoretical
    distribution using chi-squared goodness-of-fit test.

    NOTE: This is a statistical test that can occasionally show warnings due to
    random chance even when the kernel is correct. The chi-squared test with a
    p-value threshold of 0.001 means approximately 0.1% of test runs may trigger
    a warning by chance per batch. With multiple batches tested, the probability
    of at least one warning increases.

    This test emits warnings instead of failing to avoid breaking CI due to
    statistical noise. If warnings appear consistently across multiple runs,
    it indicates a real distribution bug in the kernel that should be investigated.
    """
    if k > vocab_size:
        pytest.skip("k > vocab_size")

    num_samples = 50000

    # 1. Generate random normalized probabilities
    pre_norm_prob = torch.rand(batch_size, vocab_size)
    probs = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)

    # 2. Compute expected distribution on CPU
    expected_probs = _compute_expected_distribution(probs.cpu(), k, p)

    # 3. Run kernel many times, collect samples
    samples = []
    for _ in range(num_samples):
        sample = torch.ops.aiter.top_k_top_p_sampling_from_probs(
            probs,
            None,
            *_to_tensor_scalar_tuple(k),
            *_to_tensor_scalar_tuple(p),
            deterministic=True,
        )
        samples.append(sample)

    # 4. Compute observed frequencies
    observed_freq = _compute_frequencies(samples, vocab_size, batch_size)

    # 5. Chi-squared goodness-of-fit test for each batch element
    min_expected_count = 5  # Chi-squared requires expected count >= 5 per bin
    for b in range(batch_size):
        # Compute expected counts for all tokens
        expected_counts_all = expected_probs[b] * num_samples

        # Filter to bins with sufficient expected counts (chi-squared requirement)
        sufficient_mask = expected_counts_all >= min_expected_count
        num_sufficient = sufficient_mask.sum().item()

        if num_sufficient <= 1:
            # Not enough bins with sufficient counts to test
            continue

        observed = observed_freq[b][sufficient_mask].cpu().numpy()
        expected_counts = expected_counts_all[sufficient_mask].cpu().numpy()

        # Chi-squared test: H0 = observed matches expected distribution
        chi2, p_value = stats.chisquare(observed, f_exp=expected_counts)

        if p_value <= 0.001:
            warnings.warn(
                f"Statistical distribution warning for batch {b}: chi2={chi2:.2f}, "
                f"p_value={p_value:.6f} (threshold: 0.001), num_bins={num_sufficient}. "
                f"This is a statistical test - occasional warnings (~0.1% of batches) "
                f"are expected due to random chance. Consistent warnings across "
                f"multiple runs indicate a real issue. "
                f"Test params: batch_size={batch_size}, vocab_size={vocab_size}, k={k}, p={p}",
                UserWarning,
                stacklevel=2,
            )


# ---------------------------------------------------------------------------
# Regression: HSA OOB caused by uninitialized `temp_storage.last_valid_id`.
#
# When every thread in a block fails the predicate `x > low` on the first
# iteration of the kernel's do-while loop (e.g. an all-zero or all-NaN probs
# row), `max_valid` from the BlockReduce is -1, so the guarded write
# `temp_storage.last_valid_id = max_valid` is skipped.  The recovery path
# `sampled_id = temp_storage.last_valid_id` then reads uninitialized shared
# memory and the subsequent `probs[row_idx * d + sampled_id]` faults at a
# page boundary.  Reproduced as a page-aligned `Memory access fault by GPU`
# inside TopKTopPSamplingFromProbKernel on Qwen3.6-A3B-FP8 (vocab=248320).
#
# These tests must produce only in-range token ids (and not segfault) for
# both kernels (TopP-only and joint TopK+TopP).
# ---------------------------------------------------------------------------


def _make_degenerate_probs(batch_size, vocab_size, mode):
    """Build a probs tensor whose first row triggers the all-fail-predicate
    path; remaining rows are valid normalized distributions.

    "zero" / "nan" are the OOB-triggering rows: the predicate `x > low` is
    satisfied by NO thread on the first iter (`0 > 0` / `NaN > 0` are both
    false), so `max_valid` stays -1, the guarded write to `last_valid_id` is
    skipped, and the unfixed kernel reads uninitialized smem -> OOB.
    """
    probs = torch.rand(batch_size, vocab_size, device="cuda")
    probs = probs / probs.sum(dim=-1, keepdim=True)
    if mode == "zero":
        probs[0] = 0.0
    elif mode == "nan":
        probs[0] = float("nan")
    else:
        raise ValueError(mode)
    return probs


@pytest.mark.parametrize("batch_size", [1, 8])
# Include 248320 (Qwen3.6 — original crash) and 128256 (Llama-3) which both
# satisfy vocab %% (BLOCK_THREADS * VEC_SIZE) != 0, where the last block has
# fewer active threads and the bug surfaces most reliably.
@pytest.mark.parametrize("vocab_size", [32000, 128256, 248320])
@pytest.mark.parametrize("mode", ["zero", "nan"])
def test_top_p_sampling_degenerate_row(batch_size, vocab_size, mode):
    """Regression: TopPSamplingFromProbKernel must not OOB on degenerate rows."""
    probs = _make_degenerate_probs(batch_size, vocab_size, mode)
    p = 0.95
    for _ in range(50):
        samples = torch.ops.aiter.top_p_sampling_from_probs(
            probs, None, *_to_tensor_scalar_tuple(p), deterministic=True
        )
        assert torch.all(samples >= 0) and torch.all(samples < vocab_size), (
            f"OOB id from TopPSamplingFromProbKernel "
            f"(mode={mode}, vocab={vocab_size}): {samples.tolist()}"
        )


@pytest.mark.parametrize("batch_size", [1, 8])
@pytest.mark.parametrize("vocab_size", [32000, 128256, 248320])
@pytest.mark.parametrize("mode", ["zero", "nan"])
@pytest.mark.parametrize("k,p", [(20, 0.95), (1, 1.0), (50, 0.5)])
def test_top_k_top_p_sampling_degenerate_row(batch_size, vocab_size, mode, k, p):
    """Regression: TopKTopPSamplingFromProbKernel must not OOB on degenerate rows."""
    probs = _make_degenerate_probs(batch_size, vocab_size, mode)
    for _ in range(50):
        samples = torch.ops.aiter.top_k_top_p_sampling_from_probs(
            probs,
            None,
            *_to_tensor_scalar_tuple(k),
            *_to_tensor_scalar_tuple(p),
            deterministic=True,
        )
        assert torch.all(samples >= 0) and torch.all(samples < vocab_size), (
            f"OOB id from TopKTopPSamplingFromProbKernel "
            f"(mode={mode}, vocab={vocab_size}, k={k}, p={p}): {samples.tolist()}"
        )


# ---------------------------------------------------------------------------
# "top-k first" fast path (aiter port of flashinfer PR #3461).
#
# For a SCALAR top_k (maybe_top_k_arr=None) that is modest (<=256) over a large
# vocab (>=65536), `top_k_top_p_sampling_from_probs` routes through a Python fast
# path: parallel top-k -> renorm over the k survivors -> top-p over k elements
# -> gather back to the global index. It must stay distribution-equivalent to
# the fused full-vocab kernel.
#
# NOTE: the existing joint tests pass top_k as a TENSOR, which does NOT trigger
# the fast path. These tests pass top_k as a Python int to exercise it.
# ---------------------------------------------------------------------------


def _joint_mask(normalized_prob, k, p, eps=1e-4):
    """aiter joint semantics: top-k count mask AND top-p ORIGINAL-mass mask."""
    batch_size, vocab_size = normalized_prob.shape
    # top-p mask (cumulative over ORIGINAL probs, matches the fused kernel)
    sorted_prob, indices = torch.sort(normalized_prob, descending=False)
    cdf = torch.cumsum(sorted_prob, dim=-1)
    mask_top_p = torch.zeros(batch_size, vocab_size, dtype=torch.int32, device="cuda")
    mask_top_p.scatter_add_(1, indices, (cdf > (1 - p) - eps).int())
    # top-k mask
    sorted_prob_desc, _ = torch.sort(normalized_prob, descending=True)
    pivot = sorted_prob_desc[:, k - 1]
    mask_top_k = (normalized_prob >= pivot.unsqueeze(-1)).int()
    return torch.minimum(mask_top_p, mask_top_k)


# Real-world vocab sizes that exceed the fast-path threshold (>= 65536):
#   128256 Llama-3 / Llama-3.1
#   129280 DeepSeek-V3/R1
#   151936 Qwen2.5 / Qwen3
#   248320 Qwen3.6-A3B
#   256000 Gemma-2/3
_COMMON_VOCABS = [128256, 129280, 151936, 248320, 256000]


@pytest.mark.parametrize("batch_size", [1, 8])
@pytest.mark.parametrize("vocab_size", _COMMON_VOCABS)
@pytest.mark.parametrize("k", [10, 50, 200])  # all <= 256 (fast path)
@pytest.mark.parametrize("p", [0.5, 0.9])
def test_top_k_top_p_fast_path_validity(batch_size, vocab_size, k, p):
    """Every fast-path sample must lie inside the fused kernel's valid set.

    The fast path is (by construction) never looser than the original mask, so
    this is a strict containment check.
    """
    torch.manual_seed(42)
    pre_norm_prob = torch.rand(batch_size, vocab_size, device="cuda")
    normalized_prob = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)
    mask = _joint_mask(normalized_prob, k, p)

    for _ in range(200):
        # scalar k + scalar p -> triggers the fast path
        samples = torch.ops.aiter.top_k_top_p_sampling_from_probs(
            normalized_prob,
            None,
            None,  # maybe_top_k_arr -> scalar path
            k,
            None,  # maybe_top_p_arr -> scalar path
            p,
            deterministic=True,
        )
        assert torch.all(samples >= 0) and torch.all(samples < vocab_size)
        assert torch.all(
            mask[torch.arange(batch_size, device="cuda"), samples.long()] == 1
        ), normalized_prob[torch.arange(batch_size, device="cuda"), samples.long()]


@pytest.mark.parametrize("vocab_size", [131072])
@pytest.mark.parametrize("k,p", [(50, 0.9), (10, 0.5)])
def test_top_k_top_p_fast_path_distribution(vocab_size, k, p):
    """Fast-path empirical distribution must match the theoretical (fused)
    distribution: total-variation distance should be small (cf. flashinfer
    TV ~ 0.007)."""
    torch.manual_seed(7)
    batch_size = 4
    num_samples = 20000

    pre_norm_prob = torch.rand(batch_size, vocab_size, device="cuda")
    probs = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)

    expected = _compute_expected_distribution(probs.cpu(), k, p)  # original semantics

    samples = []
    for _ in range(num_samples):
        s = torch.ops.aiter.top_k_top_p_sampling_from_probs(
            probs, None, None, k, None, p, deterministic=True
        )
        samples.append(s)
    observed_freq = _compute_frequencies(samples, vocab_size, batch_size).cpu()
    observed = observed_freq / observed_freq.sum(dim=-1, keepdim=True)

    for b in range(batch_size):
        tv = 0.5 * (observed[b] - expected[b].cpu()).abs().sum().item()
        if tv >= 0.05:
            warnings.warn(
                f"Fast-path distribution warning for batch {b}: TV distance "
                f"{tv:.4f} >= 0.05 (cf. flashinfer ~0.007). This is a statistical "
                f"test - occasional warnings are expected due to random chance. "
                f"Consistent warnings across multiple runs indicate a real "
                f"distribution bug. Test params: vocab_size={vocab_size}, "
                f"k={k}, p={p}, num_samples={num_samples}.",
                UserWarning,
                stacklevel=2,
            )


@pytest.mark.parametrize("vocab_size", [131072])
@pytest.mark.parametrize("k,p", [(50, 0.9), (10, 0.5)])
def test_top_k_top_p_fast_path_vs_core_equivalence(vocab_size, k, p):
    """The scalar (fast) path and the tensor (fused core) path should produce
    statistically equivalent samples on the same input."""
    torch.manual_seed(123)
    batch_size = 4
    num_samples = 20000
    pre_norm_prob = torch.rand(batch_size, vocab_size, device="cuda")
    probs = pre_norm_prob / pre_norm_prob.sum(dim=-1, keepdim=True)

    top_k_tensor = torch.full((batch_size,), k, device="cuda")
    top_p_tensor = torch.full((batch_size,), float(p), device="cuda")

    fast, core = [], []
    for _ in range(num_samples):
        fast.append(
            torch.ops.aiter.top_k_top_p_sampling_from_probs(
                probs, None, None, k, None, p, deterministic=True
            )
        )
        # tensor args -> NOT applicable -> fused core kernel
        core.append(
            torch.ops.aiter.top_k_top_p_sampling_from_probs(
                probs,
                None,
                *_to_tensor_scalar_tuple(top_k_tensor),
                *_to_tensor_scalar_tuple(top_p_tensor),
                deterministic=True,
            )
        )
    f_freq = _compute_frequencies(fast, vocab_size, batch_size).cpu()
    c_freq = _compute_frequencies(core, vocab_size, batch_size).cpu()
    f = f_freq / f_freq.sum(dim=-1, keepdim=True)
    c = c_freq / c_freq.sum(dim=-1, keepdim=True)
    for b in range(batch_size):
        tv = 0.5 * (f[b] - c[b]).abs().sum().item()
        if tv >= 0.05:
            warnings.warn(
                f"Fast-path vs core warning for batch {b}: TV distance {tv:.4f} "
                f">= 0.05. This is a statistical test - occasional warnings are "
                f"expected due to random chance. Consistent warnings across "
                f"multiple runs indicate the fast path diverges from the fused "
                f"kernel. Test params: vocab_size={vocab_size}, k={k}, p={p}, "
                f"num_samples={num_samples}.",
                UserWarning,
                stacklevel=2,
            )


def _fast_path_reference(probs, k, p):
    """The fast path with a reference top-k: a stable sort ranks tied values by
    index, and the k survivors go to top-p in index order."""
    _, order = torch.sort(probs, dim=-1, descending=True, stable=True)
    ids, _ = order[:, :k].sort(dim=-1)
    values = probs.gather(1, ids)
    denom = values.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    s = denom.squeeze(-1)
    top_p = (torch.full_like(s, float(p)) / s).clamp_(max=1.0)
    local = torch.ops.aiter.top_p_sampling_from_probs(
        values / denom, None, top_p, 0.0, deterministic=True
    )
    return ids.gather(1, local.view(-1, 1).long()).squeeze(1).to(torch.int32)


@pytest.mark.parametrize("batch_size", [1, 4, 64])
@pytest.mark.parametrize("vocab_size", [151936, 248320])
@pytest.mark.parametrize("tied", [False, True])
def test_top_k_top_p_fast_path_deterministic(batch_size, vocab_size, tied):
    """With deterministic=True, the fast path gives the same tokens from the
    same probs and RNG state, and they are the tokens of the reference.

    The default radix select returns the k survivors in no fixed order, and
    the top-p draw picks by position. When the select ignored `deterministic`,
    two calls agreed in 14 of 50 trials at batch 1 and in 0 of 50 at batch 4
    to 256 (MI355X, vocab 248077, k=20, p=0.95). `tied` rounds the logits to
    bf16, as model logits are, so that some rows have ties at the k-th value.
    """
    k, p = 20, 0.95
    torch.manual_seed(0)
    logits = torch.randn(batch_size, vocab_size) * 3
    if tied:
        logits = logits.bfloat16().float()
    probs = torch.softmax(logits / 0.8, dim=-1)

    def draw(fn, seed):
        torch.cuda.manual_seed(seed)
        return fn()

    def fast():
        # scalar k <= 256 over a vocab >= 65536 -> fast path
        return torch.ops.aiter.top_k_top_p_sampling_from_probs(
            probs, None, None, k, None, p, deterministic=True
        )

    for seed in range(20):
        first, second = draw(fast, seed), draw(fast, seed)
        ref = draw(lambda: _fast_path_reference(probs, k, p), seed)
        assert torch.equal(first, second), f"seed {seed}: {first} vs {second}"
        assert torch.equal(first, ref), f"seed {seed}: {first} vs reference {ref}"


if __name__ == "__main__":
    test_top_k_top_p_joint_sampling_from_probs(40, 129280, 0.6, 20)
    test_radix_topk_row_start(4096, 8, 1000, 1005)
    test_radix_topk_row_start(1024, 3, 512, 1024)
    test_top_k_top_p_fast_path_deterministic(64, 248320, True)
    # test_top_k_top_p_statistical_distribution(10, 10000, 5, 0.3)
    # test_top_k_renorm_probs(1, 129280, 10)
    # test_top_p_sampling(1, 129280, 0.1)
