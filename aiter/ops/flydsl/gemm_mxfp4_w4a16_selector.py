# SPDX-License-Identifier: MIT

"""Measure geometry-derived MXFP4 GEMM plans on the active gfx1151 device."""

from dataclasses import replace
from functools import lru_cache
from math import ceil
from statistics import median
from threading import Lock
from time import perf_counter

import torch
from flydsl.compiler.diagnostics import DSLCompileError
from flydsl.compiler.external_llvm import ExternalLLVMError

from aiter.jit.utils.chip_info import get_cu_num_device

from . import gemm_mxfp4_w4a16 as gemm
from . import gemm_mxfp4_w4a16_search as search


_TUNE_LOCK = Lock()
_REJECTED = (AssertionError, DSLCompileError, ExternalLLVMError, ValueError)
_REGIMES = ("hot", "rotating")
_WMMA_TILE_ROWS = 16
_LAST_LEVEL_CACHE_BYTES = 32 * 1024**2
_PROBE_BUFFER_COUNT = 4


def _probe(shape, device):
    m, n, k = shape
    rng = torch.Generator(device=device).manual_seed(4815)
    weights = torch.randint(256, (n, k // 2), device=device, dtype=torch.uint8, generator=rng)
    scales = torch.randint(121, 128, (n, (k + 31) // 32), device=device, dtype=torch.uint8, generator=rng)
    a = (torch.randn((m, k), device=device, generator=rng) * k**-0.5).bfloat16()
    rows = torch.arange(0, m - 1, max(1, m // 17), device=device, dtype=torch.long)
    rows = torch.cat((rows, rows.new_full((1,), m - 1)))
    sample = a.index_select(0, rows).float()
    expected = torch.empty((len(rows), n), device=device, dtype=torch.bfloat16)
    magnitudes = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    e2m1 = torch.tensor((*magnitudes, *(-value for value in magnitudes)), device=device, dtype=torch.float32)
    for start in range(0, n, 256):
        part = slice(start, start + 256)
        packed = weights[part]
        nibbles = torch.stack((packed & 0xF, packed >> 4), dim=-1).reshape(-1, k)
        values = e2m1[nibbles.long()]
        powers = (scales[part].float() - 127).exp2()
        values *= powers.repeat_interleave(32, dim=1)[:, :k]
        expected[:, part] = sample @ values.T
    prepared = gemm.prepare_gemm_mxfp4_w4a16_weight(weights, scales)
    out = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    return (a, prepared, out), rows, expected


def _launch(problem, plan):
    a, weights, out = problem
    config, mode = plan
    gemm.flydsl_gemm_mxfp4_w4a16(
        a, weights, out=out, config=config, general_schedules=True, runtime_m=mode,
    )


def _capture(problems, order, plan, rows, expected):
    for index in set(order):
        problems[index][2].fill_(float("nan"))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for index in order:
            _launch(problems[index], plan)
    graph.replay()
    for index in set(order):
        actual = problems[index][2].index_select(0, rows)
        torch.testing.assert_close(actual, expected, rtol=0.016, atol=0.03125)
    return graph


def _sample(graph, replays):
    graph.replay()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / replays


def _sample_blocks(graphs, reference, blocks):
    replays = max(1, min(8, ceil(650 / max(_sample(graphs[reference], 2), 1))))
    names = tuple(graphs)
    samples = {name: [] for name in names}
    for index in range(blocks):
        offset = (index // 2) % len(names)
        order = names[offset:] + names[:offset]
        for name in order if index % 2 == 0 else reversed(order):
            samples[name].append(_sample(graphs[name], replays))
    return samples


def _paired_ratio(samples, name, reference):
    return median(a / b for a, b in zip(samples[name], samples[reference], strict=True))


def _warm_winner(samples):
    def rank(name):
        losses = 0
        for other in samples:
            ratios = [a / b for a, b in zip(samples[name], samples[other], strict=True)]
            losses += median(ratios) > 1.005 and sum(ratio > 1 for ratio in ratios) >= 0.7 * len(ratios)
        return losses, median(samples[name])

    return min(samples, key=rank)


def _cache_candidates(shape, config, mode):
    for modifier in (0, 2, 4, 6):
        yield replace(config, right_cache_modifier=modifier), mode
    m, _, k = shape
    if m <= 96 and k % 32 == 0 and config.stage_k == 32 and config.group_tile_n <= 64:
        direct = replace(config, shared_b_scale_table=False, b_decode_prefetch=False,
                         b_decode_scale_reuse=False, b_scale_reuse4=False, left_in_registers=False,
                         right_in_registers=True, b_decode_interleave=True, k_unroll=4, split_k=2)
        for modifier in (0, 4, 6):
            yield replace(direct, right_cache_modifier=modifier), "tiles"


def _cache_winners(shape, times):
    medians = {state: {name: median(samples) for name, samples in values.items()}
               for state, values in times.items()}
    hot = medians["hot"]
    rotating = medians["rotating"]
    hot_winner = min(hot, key=hot.__getitem__)
    m, n, k = shape
    packed_bytes = n * (4 * ((k + 7) // 8) + (k + 31) // 32)
    footprint = packed_bytes + 2 * m * (k + n)
    resident_weights = (m < _WMMA_TILE_ROWS
                        and footprint <= _LAST_LEVEL_CACHE_BYTES < _PROBE_BUFFER_COUNT * footprint)
    if (2 * m * k > packed_bytes or resident_weights) and min(rotating.values()) > 1.25 * hot[hot_winner]:
        # Keep the fastest rotating option among plans within hot-cache timing noise.
        allowed = (name for name in hot if _paired_ratio(times["hot"], name, hot_winner) <= 1.005)
        return min(allowed, key=rotating.__getitem__), hot_winner
    return min(hot, key=lambda name: max(hot[name], rotating[name])), hot_winner


@torch.inference_mode()
def _tune(shape, device):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Run general MXFP4 schedule selection before capturing a CUDA graph")
    started = perf_counter()
    cu_count = get_cu_num_device(device.index)
    problem, rows, expected = _probe(shape, device)
    plans, labels, graphs, rejected = {}, {}, {}, {}

    def register(plan):
        if plan not in labels:
            label = str(len(plans))
            labels[plan], plans[label] = label, plan
        return labels[plan]

    def capture(configs, specialize=False):
        valid = []
        for config in configs:
            mode = search.screening_row_mode(shape, config)
            plan = config, "tiles" if mode is True and specialize else mode
            label = register(plan)
            if label not in graphs and label not in rejected:
                try:
                    _launch(problem, plan)
                    graphs[label] = _capture((problem,), (0,), plan, rows, expected)
                except _REJECTED as error:
                    rejected[label] = str(error)
            if label in graphs:
                valid.append(label)
        return valid

    def screen(candidates, blocks):
        samples = _sample_blocks({label: graphs[label] for label in candidates}, candidates[0], blocks)
        order = sorted(candidates, key=lambda label: _paired_ratio(samples, label, candidates[0]))
        return order, samples

    initial = search.initial_candidates(shape, cu_count, 18)
    additions = search.additional_candidates(shape, cu_count, initial)
    primary = capture(initial)
    candidates = primary + capture(additions)
    if not candidates:
        raise RuntimeError(f"No valid first-round MXFP4 plan at {shape}. {rejected}")
    leaders, first = screen(candidates, 5)
    original = next((label for label in leaders if label in primary), leaders[0])
    centers = tuple(dict.fromkeys(plans[label][0] for label in (*leaders[:2], original)))
    tried = {config for config, _ in plans.values()}
    refinements = search.refinement_candidates(shape, cu_count, centers, tried, 8)
    scored, second = screen(list(dict.fromkeys((*leaders[:5], original, *capture(refinements)))), 6)
    specialized = capture((plans[label][0] for label in (*scored[:4], original)), specialize=True)
    ordered, race = screen(list(dict.fromkeys((scored[0], original, *specialized))), 12)
    incumbent = _warm_winner(race)
    ranked = sorted(first, key=lambda label: median(first[label]))
    shortlist = dict.fromkeys((incumbent, original, ranked[0], min(second, key=lambda label: median(second[label])),
                               *sorted(race, key=lambda label: median(race[label]))[:4], *ordered[:2]))
    config, mode = plans[incumbent]
    finalists = search.geometry_finalists(shape, cu_count, (plans[label][0] for label in ranked), config)
    for candidate in finalists:
        if search.policy._valid(candidate, shape):
            candidate_mode = search.screening_row_mode(shape, candidate)
            shortlist.setdefault(register((candidate, candidate_mode)))
            if candidate_mode is True:
                shortlist.setdefault(register((candidate, "tiles")))
    for local in additions:
        if local.split_k_in_workgroup:
            for candidate in (replace(local, right_cache_modifier=0), replace(local, k_unroll=2),
                              replace(local, stage_k=64, k_unroll=2)):
                if search.policy._valid(candidate, shape):
                    shortlist.setdefault(register((candidate, "tiles")))
    for plan in _cache_candidates(shape, config, mode):
        if search.policy._valid(plan[0], shape):
            shortlist.setdefault(register(plan))
    if shape[0] <= 96 and shape[1] > 256:
        # Keep one measured shared-table geometry and let the two cache
        # regimes qualify the fraction of B loads using each cache policy.
        for label in (incumbent, *ranked):
            shared, row_mode = plans[label]
            if shared.shared_b_scale_table and shared.stage_k == 32 and shape[2] >= 4 * shared.stage_k:
                for option in search.cache_phase_candidates(shape, shared):
                    shortlist.setdefault(register((option, "tiles" if row_mode is True else row_mode)))
                break
        layout = replace(config, right_cache_modifier=0, left_cache_modifier=0)
        for label in sorted(race, key=lambda name: median(race[name])):
            alternate, alternate_mode = plans[label]
            key = replace(alternate, right_cache_modifier=0, left_cache_modifier=0)
            if key != layout:
                for modifier in (2, 4):
                    option = replace(alternate, right_cache_modifier=modifier)
                    if search.policy._valid(option, shape):
                        shortlist.setdefault(register((option, alternate_mode)))
                break

    screen_ms = (perf_counter() - started) * 1000
    graphs.clear()
    a, prepared, out = problem
    problems = [problem]
    for _ in range(_PROBE_BUFFER_COUNT - 1):
        weights = replace(prepared, packed=prepared.packed.clone(), scales=prepared.scales.clone())
        problems.append((a.clone(), weights, torch.empty_like(out)))
    rotation = tuple(range(_PROBE_BUFFER_COUNT))
    for label in shortlist:
        if label in rejected:
            continue
        plan = plans[label]
        try:
            _launch(problem, plan)
            hot = _capture(problems, (0,) * _PROBE_BUFFER_COUNT, plan, rows, expected)
            rotating = _capture(problems, rotation, plan, rows, expected)
        except _REJECTED as error:
            rejected[label] = str(error)
            continue
        graphs[label + ":hot"] = hot
        graphs[label + ":rotating"] = rotating
    if not graphs:
        raise RuntimeError(f"No MXFP4 finalist passed both cache regimes at {shape}. {rejected}")
    ordered_graphs = {f"{label}:{regime}": graphs[f"{label}:{regime}"]
                      for regime in _REGIMES for label in shortlist if f"{label}:{regime}" in graphs}
    cache = _sample_blocks(ordered_graphs, next(iter(ordered_graphs)), 10)
    times = {regime: {label: [sample / _PROBE_BUFFER_COUNT for sample in cache[label + ":" + regime]]
                      for label in shortlist if label + ":" + regime in cache}
             for regime in _REGIMES}
    winner, warm_winner = _cache_winners(shape, times)
    return {
        "winner": winner, "warm_winner": warm_winner,
        "incumbent": incumbent, "first_winner": original, "plans": plans, "rejected": rejected,
        "screening_us": [first, second, race], "cache_samples_us": times,
        "screen_ms": screen_ms, "setup_ms": (perf_counter() - started) * 1000,
    }


@lru_cache(maxsize=256)
def _select_cached(shape, device):
    result = _tune(shape, device)
    return result["plans"][result["winner"]]


def select_general_mxfp4_w4a16_plan(shape, device):
    """Reuse one experimentally qualified plan per shape on the given device."""
    with _TUNE_LOCK:
        return _select_cached(shape, device)
