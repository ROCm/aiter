# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The FlyDSL backends of the communicators: the quantized plain all-reduce
(``FlyDSLQuickAllReduce``), the fused all-reduce + RMSNorm
(``FlyDSLAllReduceRMSNorm``), the exact Gemma all-reduce + RMSNorm on
graph-registered inputs (``FlyDSLPullAllReduceRMSNorm``), and the Lamport
reduce-scatter and all-gather (``FlyDSLQuickRsAg``).

The all-reduce message size windows come from the policies,
``resolve_family_policy`` and ``resolve_fused_policy``, and
``AITER_FLY_AR_<ALG>_{MIN,MAX}_BYTES`` and
``AITER_FLY_AR_FUSED_<ALG>_{MIN,MAX}_BYTES`` override them.

The reduce-scatter and all-gather windows come from ``resolve_rs_ag_policy``
(``rs_ag_policy``), and ``AITER_FLY_{RS,AG}_{MIN,MAX}_BYTES`` override them.
"""

import hashlib
import logging
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

logger = logging.getLogger(__name__)

# Importing these pulls in flydsl, an optional dependency whose version is
# checked at import time.
try:
    from aiter.ops.flydsl import allreduce_policy as ar_policy
    from aiter.ops.flydsl import collectives_shared_policy as shared_policy
    from aiter.ops.flydsl import quick_rs_ag, rs_ag_policy
    from aiter.ops.flydsl.comm_collectives_host_shared import (
        _cuda_index,
        eligible_payload_bytes,
        probe_peer_topology,
    )
    from aiter.ops.flydsl.kernels.comm.quick_allreduce_hier import check_groups
    from aiter.ops.flydsl.one_shot_allreduce import OneShotAllReduceRMSNorm
    from aiter.ops.flydsl.quick_allreduce import (
        FlyQuickAllReduce,
        FlyQuickAllReduceRMSNorm,
    )

    _FLY_IMPORT_OK = True
except Exception:  # noqa: BLE001
    ar_policy = None
    shared_policy = None
    _cuda_index = None
    check_groups = None
    eligible_payload_bytes = None
    probe_peer_topology = None
    OneShotAllReduceRMSNorm = None
    FlyQuickAllReduce = None
    FlyQuickAllReduceRMSNorm = None
    quick_rs_ag = None
    rs_ag_policy = None
    _FLY_IMPORT_OK = False

# Quantization levels the FlyDSL plain all-reduce serves, by quick-reduce
# regime name, mapped to the wire formats to pin on the ring's two laps.
# ``None`` means "use the schedule's own per-world default".
FLY_QUANTIZATIONS = {"INT4": (None, None)}


def all_ranks_agree(ok: bool, group) -> bool:
    """Whether *every* rank in *group* reports success."""

    flag = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(flag.item())


def all_ranks_same(value: int, group) -> bool:
    """Whether every rank in group passes the same integer value."""

    both = torch.tensor([value, -value], dtype=torch.int64)
    dist.all_reduce(both, op=dist.ReduceOp.MAX, group=group)
    return int(both[0]) == value == -int(both[1])


def all_ranks_agree_on_plan(plan, group, *, owner: str) -> bool:
    """Whether every rank in the group holds the same FlyDSL plan.

    plan is this rank's dict of every input to its engine build, or an str
    naming why this rank declines. It is computed locally, from the environment
    and the host. Hence, ranks can disagree. One ``all_gather_object`` on the
    CPU group settles it before any engine is built.

    Every rank that reaches the FlyDSL init must call this, whatever its own
    verdict, including when FlyDSL is off or not importable.

    True only if every rank holds the same dict.
    """

    plans = [None] * dist.get_world_size(group)
    dist.all_gather_object(plans, plan, group=group)
    if all(isinstance(p, str) for p in plans):
        return False
    if all(p == plans[0] for p in plans):
        return True
    logger.warning(
        "%s disabled: the ranks disagree on the FlyDSL setup: %s",
        owner,
        _plan_differences(plans),
    )
    return False


def _plan_differences(plans) -> str:
    """The ranks that decline and the plan fields that differ, per rank."""

    parts = [
        f"rank {r} declines ({p})" for r, p in enumerate(plans) if isinstance(p, str)
    ]
    built = {r: p for r, p in enumerate(plans) if not isinstance(p, str)}
    for key in sorted({k for p in built.values() for k in p}):
        values = {r: p.get(key) for r, p in built.items()}
        if any(v != values[min(values)] for v in values.values()):
            parts.append(
                f"{key}: " + ", ".join(f"rank {r}={v}" for r, v in values.items())
            )
    return "; ".join(parts)


_POLICY_DECLINED = 0


def _vote(digest: int, group) -> tuple[int, int]:
    """The highest and the lowest *digest* of the ranks of *group*."""
    both = torch.tensor([digest, -digest], dtype=torch.int64)
    dist.all_reduce(both, op=dist.ReduceOp.MAX, group=group)
    return int(both[0]), -int(both[1])


def vote_on_digest(digest: int, group, *, tag: str, env: str = "AITER_FLY_AR*") -> bool:
    """Whether every rank of *group* holds the same digest, and it is not the
    declined marker.

    Building an engine is a collective, so a rank that declines alone must not
    leave its peers waiting in one. Every rank that reaches a FlyDSL init calls
    this, whatever its own verdict: FlyDSL off, not importable, an unsupported
    arch or a policy it cannot resolve all vote ``_POLICY_DECLINED``. If any
    rank would build and the digests differ, every rank logs it, naming the
    environment variables *env* that set the backend up.
    """
    highest, lowest = _vote(digest, group)
    if highest == lowest:
        return digest != _POLICY_DECLINED
    logger.warning(
        "%s disabled: the ranks disagree on the FlyDSL setup (check that the "
        "%s variables, the arch and the link are the same on every rank).",
        tag,
        env,
    )
    return False


def _flydsl_version():
    try:
        from aiter.ops.flydsl import installed_flydsl_version

        return installed_flydsl_version
    except Exception:  # noqa: BLE001
        return None


def _digest(parts) -> int:
    """A nonzero number that is equal on two ranks exactly when *parts* are."""
    digest = hashlib.sha256(repr(parts).encode()).digest()
    return int.from_bytes(digest[:8], "little") % ((1 << 62) - 1) + 1


def _policy_digest(
    *, quantized: bool, link: str, arch: str, policy, world_size: int, hiddens
) -> int:
    """A number that is equal on two ranks exactly when they would build the
    same engines in the same order.
    """
    parts = (
        _flydsl_version(),
        quantized,
        link,
        arch,
        policy,
        ar_policy.fused_platform_ladders(world_size=world_size, link=link, arch=arch),
        ar_policy.fused_hiddens(hiddens),
    )
    return _digest(parts)


def preload_fly_engines(engines, *args) -> None:
    """Compile the binaries each engine serves and load them onto the device,
    without launching them.

    *engines* holds ``(engine, (lo, hi))`` pairs, ``lo..hi`` being the payload
    bytes (inclusive) the dispatcher routes to that engine. Binaries its ladder
    assigns only to payloads outside that range are left alone: they never run.
    *args* go to every ``preload`` ahead of the range: the hidden dim, for the
    fused engines, whose binaries are per width.

    FlyDSL would otherwise compile a binary, JIT its host wrapper and load its
    HIP module on its first launch, and if that happens inside an active HIP
    graph capture, the capture pays for it. The kernels take the payload size at
    runtime, so one preload per binary covers every size.
    """

    for engine, payload_range in engines:
        engine.preload(*args, payload_range=payload_range)


class FlyDSLQuickAllReduce:
    """Quantized FlyDSL plain all-reduce: the mesh, ring, and hierarchical
    schedules. The hierarchical one runs only where the policy gives it a
    window and the KFD topology splits the ranks into two uniform groups.

    The policy (``resolve_family_policy``, quantized) picks the schedule per
    payload and leaves the one-shot window to the exact one-shot, which the
    custom all-reduce serves; :meth:`should_fly_ar` declines those sizes.

    Construction is collective: every rank of *group* must construct it, and
    all of them build or decline together. Every binary the policy routes to is
    compiled here, so a call is a pure launch and safe inside a HIP graph
    capture. Calls must use one stream and run in the same order on every rank.
    """

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        *,
        quantization: str | None = "INT4",
    ):
        self.disabled = True
        self.policy = None
        self.engines: dict[Any, Any] = {}
        self._tag = f"FlyDSL quick all-reduce ({quantization})"

        world_size = dist.get_world_size(group=group)
        # Every rank votes below, whatever it decided here: ``digest`` stays
        # declined unless this rank would build.
        digest = _POLICY_DECLINED
        link = policy = None
        if not _FLY_IMPORT_OK:
            logger.debug("%s disabled: flydsl is not importable.", self._tag)
        elif not ar_policy.enabled():
            pass
        elif quantization is None:
            logger.debug("%s disabled: no FlyDSL schedule for this regime.", self._tag)
        elif quantization not in FLY_QUANTIZATIONS:
            logger.warning(
                "%s disabled: supported quantizations are %s.",
                self._tag,
                tuple(FLY_QUANTIZATIONS),
            )
        elif world_size not in ar_policy.SUPPORTED_WORLDS:
            logger.debug("%s disabled: no schedule for TP%d.", self._tag, world_size)
        else:
            from aiter.jit.utils.chip_info import get_gfx_runtime

            arch = get_gfx_runtime()
            if arch not in ar_policy.SUPPORTED_ARCHS:
                logger.debug("%s disabled: unsupported arch %s.", self._tag, arch)
            else:
                # The link and the policy come from the environment of each
                # process, and a digest of everything the build depends on is
                # what the ranks compare.
                try:
                    link = shared_policy.detect_link()
                    policy = ar_policy.resolve_family_policy(
                        world_size=world_size, arch=arch, link=link
                    )
                    digest = _digest(
                        (
                            "plain",
                            _flydsl_version(),
                            quantization,
                            link,
                            arch,
                            world_size,
                            policy,
                        )
                    )
                except ar_policy.NoPolicyError as e:
                    logger.debug("%s disabled: %s", self._tag, e)
                except ValueError as e:
                    logger.warning("%s disabled: %s", self._tag, e)
        if not vote_on_digest(digest, group, tag=self._tag):
            return

        self.group = group
        self.device = device
        self.rank = dist.get_rank(group=group)
        self.world_size = world_size
        self.link = link
        # Every rank voted to build with the same policy, so every rank gets
        # here and the topology probe, a collective, cannot deadlock.
        groups = None
        if policy.hier is not None and not policy.hier.is_empty:
            ok = True
            try:
                topo = probe_peer_topology(
                    group,
                    rank=self.rank,
                    world_size=world_size,
                    device_index=_cuda_index(device, owner="FlyDSLQuickAllReduce"),
                )
            except Exception:
                logger.warning(
                    "%s: cannot probe the topology; running without the "
                    "hierarchical schedule.",
                    self._tag,
                    exc_info=True,
                )
                ok = False
            if all_ranks_agree(ok, group) and topo.is_hierarchical:
                # The topology is identical on every rank, so every rank falls
                # back together. A groups override that the kernel cannot
                # build on (unequal sizes, not two groups) must not reach the
                # engine build, where its error would disable mesh and ring.
                try:
                    groups = check_groups(topo.groups, world_size)
                except ValueError:
                    logger.warning(
                        "%s: cannot build the hierarchical schedule on groups "
                        "%s; running the flat schedules.",
                        self._tag,
                        topo.groups,
                        exc_info=True,
                    )
            policy = policy.with_topology(hierarchical=groups is not None)
        algorithms = [
            alg
            for alg in policy.algorithms(quantized=True)
            if alg != ar_policy.AllReduceAlgorithm.OneShot
        ]
        if not algorithms:
            logger.debug("%s disabled by the policy.", self._tag)
            return

        rs_codec, ag_codec = FLY_QUANTIZATIONS[quantization]
        ok = True
        try:
            for alg in algorithms:
                # The policy window is the floor here, not the engine's own,
                # and the engine builds only what the window routes to it.
                hier = alg == ar_policy.AllReduceAlgorithm.TwoShotHierarchical
                window = policy.window(alg, quantized=True).inclusive_range()
                self.engines[alg] = FlyQuickAllReduce(
                    group=group,
                    device=device,
                    rank=self.rank,
                    world_size=world_size,
                    algorithm=alg.value,
                    rs_codec=rs_codec,
                    ag_codec=ag_codec,
                    min_bytes=0,
                    link=link,
                    payload_range=window,
                    **({"groups": groups} if hier else {}),
                )
            # Every engine built is one its window selects.
            preload_fly_engines((eng, None) for eng in self.engines.values())
        except Exception:
            logger.warning(
                "%s disabled: engine construction or warmup failed.",
                self._tag,
                exc_info=True,
            )
            ok = False

        if not all_ranks_agree(ok, group):
            if ok:
                logger.warning(
                    "%s disabled: a peer rank failed to build its engines.",
                    self._tag,
                )
            self.close()
            return

        self.policy = policy
        self.disabled = False
        logger.info(
            "%s enabled: TP%d on %s, %s, %.1f MiB of IPC inbox.",
            self._tag,
            world_size,
            link,
            ", ".join(
                f"{alg.value} {policy.window(alg, quantized=True)}"
                for alg in self.engines
            ),
            self.inbox_bytes / 2**20,
        )

    @property
    def inbox_bytes(self) -> int:
        return sum(e.inbox_bytes for e in self.engines.values())

    def select(self, nbytes: int):
        """The algorithm that runs *nbytes*, or None when this path declines."""
        if self.policy is None:
            return None
        alg = self.policy.select(int(nbytes), quantized=True)
        return alg if alg in self.engines else None

    def should_fly_ar(self, inp) -> bool:
        """Whether this path can and should all-reduce *inp*. Never raises."""
        if self.disabled:
            return False
        # bf16, strictly contiguous (the engines reject weakly-contiguous
        # views), on this device, and in whole 16 B atoms.
        nbytes = eligible_payload_bytes(inp, device=self.device)
        if nbytes is None:
            return False
        return self.select(nbytes) is not None

    def fly_ar(self, inp, *, out=None):
        """The all-reduce of *inp*, into *out* when given. Only call when
        :meth:`should_fly_ar` said yes."""
        if out is None:
            out = torch.empty_like(inp)
        alg = self.select(inp.numel() * inp.element_size())
        self.engines[alg].allreduce(inp, out)
        return out

    def close(self):
        for eng in self.engines.values():
            try:
                eng.close()
            except (AttributeError, RuntimeError):
                pass
        self.engines = {}
        self.policy = None
        self.disabled = True

    def __del__(self):
        try:
            self.close()
        except (AttributeError, RuntimeError, TypeError):
            pass


class FlyDSLAllReduceRMSNorm:
    """FlyDSL all-reduce with residual-add + RMSNorm fused on.

    *quantized* picks the families: the exact one-shot (``False``), or the
     quantized mesh and ring (``True``).

    * Engines are per (family, hidden). The fused tile is one token row, so the
      wire layout depends on the width, and a width cannot be built until it is
      known. The width is made ready before HIP graph capture in three ways:

      1. ``hiddens=`` at construction, or ``AITER_FLY_AR_FUSED_HIDDENS``, which
         builds up front and is the deployment answer.
      2. :meth:`prime`, for a caller that learns its widths later.
      3. The first ordinary call at that width, which every warmup pass makes.
         It primes the whole payload window of the family it runs, not only
         the rung its own payload selects.

      If none of those happened, :meth:`should_fly_fused_ar_rms` **declines
      while a capture is open** rather than building inside it. The capture then
      records the caller's unfused path, and it cannot hang.

    * Making a (family, hidden) ready is a collective: building exchanges IPC
      handles, and then the ranks agree that every one of them compiled and loaded
      its binaries.
    * If any rank fails to make a width ready, every rank marks it failed and
      the predicate declines it from then on. The caller's next backend serves the call.
    """

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        *,
        quantized: bool,
        hiddens: tuple[int, ...] = (),
        serve: bool = True,
    ):
        self.disabled = True
        self._engines: dict[str, Any] = {}
        # (family, hidden) pairs that are built and have every rung of their
        # payload window JIT-compiled, so a call on them is a pure launch and
        # safe inside a graph capture.
        self._ready: set[tuple[str, int]] = set()
        # (family, hidden) pairs that failed to become ready on some rank. The
        # same on every rank: only the agreement in _prepare adds to it.
        self._failed: set[tuple[str, int]] = set()
        self._warned_capture = False
        self._quantized = bool(quantized)
        self.policy = None
        self._tag = "FlyDSL fused AR+RMSNorm (%s)" % (
            "quantized" if self._quantized else "exact"
        )

        world_size = dist.get_world_size(group=group)
        # Every rank votes below, whatever it decided here: ``digest`` stays
        # declined unless this rank would build.
        digest = _POLICY_DECLINED
        link = policy = None
        if not _FLY_IMPORT_OK:
            logger.debug("%s disabled: flydsl is not importable.", self._tag)
        elif not ar_policy.enabled():
            pass
        elif not serve:
            logger.debug("%s disabled: not served in this configuration.", self._tag)
        elif world_size not in ar_policy.SUPPORTED_WORLDS:
            logger.debug("%s disabled: no schedule for TP%d.", self._tag, world_size)
        else:
            from aiter.jit.utils.chip_info import get_gfx_runtime

            arch = get_gfx_runtime()
            if arch not in ar_policy.SUPPORTED_ARCHS:
                logger.debug("%s disabled: unsupported arch %s.", self._tag, arch)
            else:
                # The link and the policy come from the environment of each
                # process. Building an engine is a collective, so ranks that
                # resolved different policies would deadlock in the IPC
                # exchange. Every rank therefore votes a digest of what it
                # would build (or the declined marker) first, and all of them
                # proceed only when the digests are the same.
                try:
                    link = shared_policy.detect_link()
                    policy = ar_policy.resolve_fused_policy(
                        world_size=world_size, arch=arch, link=link
                    )
                    digest = _policy_digest(
                        quantized=self._quantized,
                        link=link,
                        arch=arch,
                        policy=policy,
                        world_size=world_size,
                        hiddens=hiddens,
                    )
                except ar_policy.NoPolicyError as e:
                    logger.debug("%s disabled: %s", self._tag, e)
                except ValueError as e:
                    logger.warning("%s disabled: %s", self._tag, e)
        if not vote_on_digest(digest, group, tag=self._tag):
            return

        self.group = group
        self.device = device
        self.rank = dist.get_rank(group=group)
        self.world_size = world_size
        self.link = link
        self.policy = policy
        # The enabled windows, by family, in payload order. The quantized
        # instance leaves the one-shot to the exact one.
        self._windows = {
            alg.value: policy.window(alg, quantized=self._quantized)
            for alg in policy.algorithms(quantized=self._quantized)
            if self._quantized != (alg == ar_policy.AllReduceAlgorithm.OneShot)
        }
        if not self._windows:
            logger.debug("%s disabled by the policy.", self._tag)
            return

        ok = True
        try:
            for family in self._windows:
                self._engines[family] = self._build(family)
        except Exception:
            logger.warning(
                "%s disabled: engine construction failed.", self._tag, exc_info=True
            )
            ok = False

        if not all_ranks_agree(ok, group):
            if ok:
                logger.warning(
                    "%s disabled: a peer rank failed to build its engines.",
                    self._tag,
                )
            self.close()
            return

        logger.info(
            "%s enabled: TP%d on %s, %s.",
            self._tag,
            world_size,
            link,
            ", ".join(f"{fam} {w}" for fam, w in self._windows.items()),
        )
        self.disabled = False

        # Widths declared up front are built now, while nothing is
        # capturing. This is the only path that needs no cooperation from
        # the caller's warmup. A width that fails here is marked failed, and
        # the predicate declines it.
        for h in ar_policy.fused_hiddens(hiddens):
            for family in self._families_for(h):
                self._prepare(family, h)

    def _build(self, family: str):
        """One engine, tuning left to that schedule's own ladder.

        No ``hiddens=``: a width is built on first use. Widths are not known
        here, and building every legal one up front would hold an IPC inbox per
        (family, width) for shapes the model never runs.
        """
        common = {
            "group": self.group,
            "device": self.device,
            "rank": self.rank,
            "world_size": self.world_size,
            "link": self.link,
        }
        if family == ar_policy.AllReduceAlgorithm.OneShot.value:
            return OneShotAllReduceRMSNorm(
                **common, max_bytes=self._windows[family].inclusive_range()[1]
            )
        # The policy window is the floor here, not the engine's own. The
        # engine takes each width's ``atoms_per_row`` from the policy.
        return FlyQuickAllReduceRMSNorm(**common, algorithm=family, min_bytes=0)

    @property
    def inbox_bytes(self) -> int:
        return sum(e.inbox_bytes for e in self._engines.values())

    @property
    def max_bytes(self) -> int | None:
        """Upper bound on the message size this path accepts, or ``None`` if unbounded.

        Returns 0 when the instance is disabled so callers can gate on
        ``max_bytes > 0`` without a separate ``disabled`` check.
        """
        if self.disabled:
            return 0
        if any(w.max is None for w in self._windows.values()):
            return None
        return max((w.inclusive_range()[1] for w in self._windows.values()), default=0)

    def family_for(self, nbytes: int) -> str | None:
        """The family that runs *nbytes*, or None when this path declines."""
        alg = self.policy.select(int(nbytes), quantized=self._quantized)
        return None if alg is None or alg.value not in self._engines else alg.value

    def variant(self, hidden: int, nbytes: int) -> str:
        family = self.family_for(int(nbytes))
        eng = self._engines.get(family)
        if eng is None:
            return family or "fallback"
        got = f"{family}:{eng.variant(int(hidden), int(nbytes))}"
        h_pad = eng.pads_hidden(int(hidden))
        return got if h_pad == int(hidden) else f"{got}/pad{h_pad}"

    def prime(self, hidden: int) -> bool:
        """Build every family at *hidden*, and JIT-compile and load the binaries
        its payload window can select.

        Makes a width safe to use inside a HIP graph capture: a call at it is
        then a pure launch.

        Returns False when this width fuses in no family, which is a geometry
        fact (``supports_hidden``), or when it failed to build in any family on
        some rank. The predicate declines the failed families.
        """
        if self.disabled:
            return False
        hidden = int(hidden)
        families = self._families_for(hidden)
        if not families:
            return False

        ready = [self._prepare(fam, hidden) for fam in families]
        return all(ready)

    def _families_for(self, hidden: int) -> list[str]:
        """The families with a build at *hidden*, in engine order."""
        return [
            fam for fam, eng in self._engines.items() if eng.supports_hidden(hidden)
        ]

    def _prepare(self, family: str, hidden: int) -> bool:
        """Make (family, hidden) ready on every rank, or on none of them."""
        key = (family, int(hidden))
        if key in self._ready:
            return True
        if key in self._failed:
            return False
        ok = True
        try:
            self._prime_family(family, hidden)
        except Exception:
            logger.warning(
                "%s: could not build %s at hidden=%d.",
                self._tag,
                family,
                hidden,
                exc_info=True,
            )
            ok = False
        if all_ranks_agree(ok, self.group):
            return True
        self._ready.discard(key)
        self._failed.add(key)
        logger.warning(
            "%s: %s at hidden=%d failed to build on %s; every rank declines "
            "this width.",
            self._tag,
            family,
            hidden,
            "a peer rank" if ok else "this rank",
        )
        return False

    def _prime_family(self, family: str, hidden: int) -> None:
        """Build family at hidden and JIT every rung binary its payload
        window can select."""

        preload_fly_engines(
            [(self._engines[family], self._windows[family].inclusive_range())],
            hidden,
        )
        self._ready.add((family, int(hidden)))

    def _capture_blocked(self, family: str, hidden: int) -> bool:
        """Whether this call would have to build, with a capture already open.

        Building allocates and does a CPU-side handle exchange; neither belongs
        inside a capture. Declining records the caller's unfused path instead,
        which is slow but correct.
        """
        if (family, int(hidden)) in self._ready:
            return False
        if not torch.cuda.is_current_stream_capturing():
            return False
        if not self._warned_capture:
            self._warned_capture = True
            logger.warning(
                "%s: declining hidden=%d inside a graph capture because %s is "
                "not built yet, so this capture will not fuse. Pre-build it "
                "with AITER_FLY_AR_FUSED_HIDDENS=%d, the hiddens= argument, or "
                "a warmup call before capture.",
                self._tag,
                hidden,
                family,
                hidden,
            )
        return True

    def should_fly_fused_ar_rms(self, inp, residual, weight) -> bool:
        """Whether this path can and should handle this call. Never raises."""
        if self.disabled:
            return False
        for t in (inp, residual, weight):
            if not isinstance(t, torch.Tensor) or t.dtype is not torch.bfloat16:
                return False
            # Strictly contiguous: the engines reject weakly-contiguous views.
            if not t.is_contiguous() or t.data_ptr() % 16:
                return False
            if t.device.index != self.device.index:
                return False
        hidden = int(inp.shape[-1])
        if weight.numel() != hidden or tuple(residual.shape) != tuple(inp.shape):
            return False
        nbytes = inp.numel() * inp.element_size()
        # Every FlyDSL schedule reads and writes 16 B atoms.
        if nbytes % 16 or nbytes > shared_policy.MAX_PAYLOAD_BYTES:
            return False
        family = self.family_for(nbytes)
        eng = self._engines.get(family)
        # supports_hidden is the geometry gate: one workgroup covers one row, so
        # most widths have no build at all in a given family.
        if eng is None or not eng.supports_hidden(hidden):
            return False
        if nbytes > ar_policy.PAD_MASK_MAX_BYTES and eng.pads_hidden(hidden) != hidden:
            return False
        if (family, hidden) in self._failed or self._capture_blocked(family, hidden):
            return False
        return self._prepare(family, hidden)

    def fly_fused_ar_rms(self, inp, residual, weight, eps, *, out=None, res_out=None):
        """``(out, residual_out)``. Only call when the predicate said yes.

        *out*/*res_out* are for callers that already own the destinations.
        """
        nbytes = inp.numel() * inp.element_size()
        family = self.family_for(nbytes)
        eng = self._engines[family]
        hidden = int(inp.shape[-1])
        # The predicate has prepared the width. A caller that skipped it gets
        # the preparation here, and the same error on every rank if it fails.
        if not self._prepare(family, hidden):
            raise RuntimeError(
                f"{self._tag}: {family} at hidden={hidden} failed to build on "
                "at least one rank. The failing rank logged the cause."
            )
        got = eng.allreduce_rmsnorm(
            inp, residual, weight, eps, out=out, residual_out=res_out
        )
        return got

    def close(self):
        for eng in self._engines.values():
            try:
                eng.close()
            except (AttributeError, RuntimeError):
                pass
        self._engines = {}
        self.disabled = True

    def __del__(self):
        try:
            self.close()
        except (AttributeError, RuntimeError, TypeError):
            pass


PULL_ENV = "AITER_FLY_AR_PULL"


PULL_MXFP8_ENV = "AITER_FLY_AR_PULL_MXFP8"


def pull_mxfp8_enabled() -> bool:
    """Whether the pull engine also builds its MXFP8-output kernels (opt-in,
    ``AITER_FLY_AR_PULL_MXFP8=1``: twice the cold JIT builds at startup). Off,
    group-32 MXFP8 calls take the AR + RMSNorm and then the quant."""
    import os

    return os.environ.get(PULL_MXFP8_ENV, "").strip() == "1"


def agree_pull_mxfp8(engine, group) -> None:
    """The MXFP8 output only where every rank built its kernels (collective)."""
    pull = engine._registered_engine
    if pull is not None:
        pull.mxfp8_enabled = all_ranks_agree(pull.mxfp8_loaded(), group)


def _pull_digest(*, link: str, arch: str, window, ladders) -> int:
    """A number that is equal on two ranks exactly when they would build the
    same pull engine: same payload window, same rungs at every width."""
    return _digest((_flydsl_version(), "pull", link, arch, window, ladders))


def pull_enabled() -> bool:
    """Whether the bf16 pull all-reduce + Gemma RMSNorm is built.

    A kill switch, not a route: ``AITER_FLY_AR_PULL=0`` builds nothing, ``=1``
    builds it without the FlyDSL all-reduce opt-in; unset, it follows
    ``AITER_FLY_AR=1``. Which payloads it serves and with which kernel is the
    ``pull`` window and ladder of the fused policy, not this switch. Every
    rank must read the same value (the construction votes on it)."""
    import os

    value = os.environ.get(PULL_ENV, "").strip()
    if value in ("0", "1"):
        return value == "1"
    return bool(ar_policy is not None and ar_policy.enabled())


class FlyDSLPullAllReduceRMSNorm:
    """Exact bf16 all-reduce + residual add + Gemma RMSNorm on the ``pull``
    schedule of ``FlyQuickAllReduceRMSNorm``, for the platforms and widths the
    fused policy gives a ``pull`` window and ladder (gfx950 xGMI TP4, hidden
    6144).

    It serves only ``gemma_norm`` calls recorded inside a graph capture that is
    wrapped in :meth:`capture`: the schedule reads the ranks' inputs in place,
    so the capture has to register them. Every other call is declined and the
    caller's next backend serves it.

    Every rank votes before anything is built, builds and compiles in the same
    order, and agrees afterwards; a rank that cannot build disables the path on
    every rank.
    """

    def __init__(
        self, group: ProcessGroup, device: torch.device, *, serve: bool = True
    ):
        self.disabled = True
        self._engine = None
        self._hiddens = ()
        self._tag = "FlyDSL pull AR+Gemma RMSNorm"
        link = None
        digest = _POLICY_DECLINED
        world_size = dist.get_world_size(group=group)
        if not _FLY_IMPORT_OK:
            logger.debug("%s disabled: flydsl is not importable.", self._tag)
        elif not pull_enabled():
            pass
        elif not serve:
            logger.debug("%s disabled: not served in this configuration.", self._tag)
        elif world_size not in ar_policy.SUPPORTED_WORLDS:
            logger.debug("%s disabled: no schedule for TP%d.", self._tag, world_size)
        else:
            from aiter.jit.utils.chip_info import get_gfx_runtime

            arch = get_gfx_runtime()
            if arch not in ar_policy.SUPPORTED_ARCHS:
                logger.debug("%s disabled: unsupported arch %s.", self._tag, arch)
            else:
                # The window and the rungs come from the fused policy of this
                # process's environment; the digest covers both, so ranks that
                # resolved different ones decline together instead of
                # deadlocking in the engine's IPC exchange.
                try:
                    link = shared_policy.detect_link()
                    window = ar_policy.resolve_fused_policy(
                        world_size=world_size, arch=arch, link=link
                    ).pull_window()
                    kw = {"world_size": world_size, "link": link, "arch": arch}
                    ladders = {
                        h: ar_policy.fused_pull_ladder(**kw, hidden=h)
                        for h in ar_policy.fused_pull_hiddens(**kw)
                    }
                    if window is None or not ladders:
                        logger.debug("%s disabled by the policy.", self._tag)
                    else:
                        self._hiddens = tuple(sorted(ladders))
                        digest = _pull_digest(
                            link=link, arch=arch, window=window, ladders=ladders
                        )
                except ar_policy.NoPolicyError as e:
                    logger.debug("%s disabled: %s", self._tag, e)
                except ValueError as e:
                    logger.warning("%s disabled: %s", self._tag, e)
        if not vote_on_digest(digest, group, tag=self._tag):
            return
        self.group = group
        self.device = device
        ok = True
        try:
            engine = FlyQuickAllReduceRMSNorm(
                group=group,
                device=device,
                rank=dist.get_rank(group=group),
                world_size=world_size,
                algorithm="pull",
                link=link,
            )
        except Exception:
            logger.warning(
                "%s disabled: construction failed.", self._tag, exc_info=True
            )
            engine = None
            ok = False
        if ok:
            try:
                # The kernels are built per width: a ladder for a width the
                # kernels cannot run is not preloaded and not served.
                self._hiddens = tuple(
                    h for h in self._hiddens if engine.supports_hidden(h)
                )
                for hidden in self._hiddens:
                    engine.preload(hidden, mxfp8=pull_mxfp8_enabled())
            except Exception:
                logger.warning(
                    "%s disabled: compiling its kernels failed.",
                    self._tag,
                    exc_info=True,
                )
                ok = False
        if not all_ranks_agree(ok, group):
            if engine is not None:
                engine.close()
            return
        agree_pull_mxfp8(engine, group)
        self._engine = engine
        self.disabled = False
        logger.info(
            "%s enabled: TP%d on %s, hidden %s, payload %s.",
            self._tag,
            world_size,
            link,
            ", ".join(map(str, self._hiddens)),
            (
                engine.min_bytes
                if engine.max_bytes is None
                else (engine.min_bytes, engine.max_bytes)
            ),
        )

    def capture(self):
        """Wrap every graph capture on every rank: registers the captured
        calls' inputs when it exits."""
        import contextlib

        if self.disabled:
            return contextlib.nullcontext()
        return self._engine.capture()

    def should_fly_pull_rms(self, inp, residual, weight, mxfp8=False) -> bool:
        """Whether this call (``mxfp8``: ``fly_pull_rms_mxfp8``) is served now.
        Never raises."""
        if self.disabled:
            return False
        return self._engine.accepts(inp, residual, weight, gemma_norm=True, mxfp8=mxfp8)

    def fly_pull_rms_mxfp8(self, inp, residual, weight, eps):
        """``(codes, scales, residual_out)``: the MXFP8 output. Only call when the
        predicate said yes."""
        return self._engine.allreduce_rmsnorm_mxfp8(inp, residual, weight, eps)

    def fly_pull_rms(self, inp, residual, weight, eps):
        """``(out, residual_out)``. Only call when the predicate said yes."""
        return self._engine.allreduce_rmsnorm(
            inp, residual, weight, eps, gemma_norm=True
        )

    def close(self):
        if self._engine is not None:
            self._engine.close()
            self._engine = None
        self.disabled = True

    def __del__(self):
        try:
            self.close()
        except (AttributeError, RuntimeError, TypeError):
            pass


# ---- reduce-scatter and all-gather ------------------------------------------


def _split_dim(t: torch.Tensor, dim: int) -> int | None:
    """*dim* as a nonnegative index if splitting *t* along it cuts its flat
    buffer into contiguous blocks, i.e. every dim before it is 1; else None."""
    ndim = t.dim()
    if ndim == 0 or not -ndim <= dim < ndim:
        return None
    dim %= ndim
    if any(s != 1 for s in t.shape[:dim]):
        return None
    return dim


def _rs_ag_compile_levels(level: int, windows) -> tuple[int, ...]:
    """``FlyQuickRsAg`` levels whose kernels a call can use: *level*, plus RAW
    if the policy gives the RAW gather a window."""
    if rs_ag_policy.RsAgOp.RawGather in windows:
        return (level, quick_rs_ag.RAW)
    return (level,)


# Environment variables that configure ``FlyDSLQuickRsAg``, for logs.
_RS_AG_ENV = "AITER_FLY_RS_AG and AITER_FLY_{RS,AG}_*"
# Row-block all-gather levels.
_GATHER_LEVELS = ("FP", "INT8", "INT6", "INT4", "RAW")


def _direct_gather_levels() -> tuple[int, ...]:
    """Levels whose all-gathers the direct setup serves and compiles: every
    level ``all_gather`` accepts."""
    return tuple(getattr(quick_rs_ag, name) for name in _GATHER_LEVELS)


class FlyDSLQuickRsAg:
    """Lamport row-block reduce-scatter and all-gather (``FlyQuickRsAg``).

    It serves the communicators' ``reduce_scatter`` and ``all_gather`` and
    callers that own their row layout, such as SGLang's sequence-parallel
    prefill.

    Setup, one of:

    * **From the environment** (no *level*), for ``CudaCommunicator``.
      ``AITER_FLY_RS_AG`` opts in and sets the level of bf16 calls (``FP``,
      ``INT8``, ``INT6`` or ``INT4``). ``resolve_rs_ag_policy`` gives each op
      its payload window. If any rank cannot build, all ranks decline and
      ``disabled`` is True.
    * **Directly** (*level* and *max_bytes*). Every op serves every payload up
      to *max_bytes* (at most ``MAX_BYTES``). No environment variable applies.
      If any rank cannot build, all ranks raise.

    APIs:

    * Dispatcher: ``should_fly_rs`` / ``fly_rs`` and ``should_fly_ag`` /
      ``fly_ag``. They serve a split along *dim* that cuts the flat buffer into
      contiguous blocks, inside the windows. The gates check shapes, dtypes and
      sizes only, so all ranks take the same path. They never raise.
    * Row blocks: ``reduce_scatter`` (with halo), ``all_gather`` (plain,
      stacked, or RAW for any dtype) and ``all_gather_parts``. A call raises on
      an unsupported shape, dtype or size. These are the same on every rank, so
      all ranks raise.

    Compilation:

    * Direct setup compiles every kernel a call can use: the reduce-scatters of
      the level and the all-gathers of every level. Any call can then be the
      first one inside a HIP graph capture.
    * Environment setup serves the all-gathers of its level, and of RAW if
      the policy gives RAW a window; an all-gather at another level raises.
      Its inbox is sized for those codecs only. It compiles the kernels the
      windows route. A row-block call the windows do not route (halo, stacked
      gather) compiles on its first call, which must be outside a capture.
      All ranks vote on that compile, so a failure on one rank raises on all.

    A strided or misaligned tensor is staged through a fresh one. Calls must
    run in the same order on every rank and must not overlap: use one stream,
    or order streams with events. Construction is collective over *group*, a
    non-NCCL group of one node. ``close()`` (or leaving a ``with`` block) frees
    the inbox that peers map. Close only after the last call has completed on
    every rank.
    """

    # Largest max_bytes of the direct setup: the engine's bound, the window of a
    # buffer descriptor (``collectives_shared_policy.MAX_PAYLOAD_BYTES``).
    # ``test_flydsl_quick_rs_ag.py --large`` gathers a stacked block just
    # under it.
    MAX_BYTES = 0xFFFFFFFF
    # Most parts one ``all_gather_parts`` takes.
    MAX_PARTS = 4

    @staticmethod
    def supported(world_size: int) -> bool:
        """Whether the kernels run a group of *world_size* ranks here (flydsl,
        gfx950, xGMI, 2, 4 or 8 ranks). Compiles nothing."""
        if not _FLY_IMPORT_OK:
            return False
        try:
            return quick_rs_ag.FlyQuickRsAg.supported(world_size)
        except Exception:  # noqa: BLE001
            return False

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device | None = None,
        *,
        level: str | None = None,
        max_bytes: int | None = None,
    ):
        self.disabled = True
        self.engine = None
        self.policy = None
        self.windows = {}
        self.direct = level is not None
        if not self.direct:
            if max_bytes is not None:
                raise TypeError("max_bytes sets up FlyDSLQuickRsAg with a level")
            level = rs_ag_policy.level_from_env() if _FLY_IMPORT_OK else None
        self.level = level
        self._tag = f"FlyDSL quick RS/AG ({level})"

        world_size = dist.get_world_size(group=group)
        if self.direct:
            policy, max_bytes = self._agree_direct(group, world_size, level, max_bytes)
        else:
            policy = self._agree_env(group, world_size, level)
            if policy is None:
                return
            # max_bytes only bounds a call; the grid sizes the inbox.
            max_bytes = max(w.inclusive_range()[1] for w in policy.windows().values())

        windows = policy.windows()
        lv = getattr(quick_rs_ag, level)
        gather_levels = (
            _direct_gather_levels()
            if self.direct
            else _rs_ag_compile_levels(lv, windows)
        )
        error = None
        try:
            self.engine = quick_rs_ag.FlyQuickRsAg(
                group, max_bytes, level=lv, device=device, gather_levels=gather_levels
            )
            if self.direct:
                self.engine.compile(gather_levels, halo=True, stacked=True)
            else:
                self.engine.compile(gather_levels)
        except Exception as e:
            error = e
            logger.warning(
                "%s: engine construction or warmup failed.", self._tag, exc_info=True
            )

        if not all_ranks_agree(error is None, group):
            self.close()
            if self.direct:
                raise error or RuntimeError(
                    f"{self._tag}: a peer rank failed to build its engine"
                )
            if error is None:
                logger.warning(
                    "%s disabled: a peer rank failed to build its engine.",
                    self._tag,
                )
            return

        self.device = self.engine.device
        self.world_size = world_size
        self.max_bytes = int(max_bytes)
        self.policy = policy
        self.windows = windows
        self.disabled = False
        logger.info(
            "%s enabled: TP%d, %s, %.1f MiB of IPC inbox.",
            self._tag,
            world_size,
            policy.describe(),
            self.engine.inbox_bytes / 2**20,
        )

    def _agree_env(self, group, world_size: int, level):
        """Policy of the environment's *level* if all ranks resolved the same
        one, else None. Every rank votes regardless of what it resolved."""
        digest = _POLICY_DECLINED
        policy = None
        if level is None:
            pass
        elif world_size not in rs_ag_policy.SUPPORTED_WORLDS:
            logger.debug("%s disabled: no kernel for TP%d.", self._tag, world_size)
        else:
            # Level, arch, link and overrides are per process. Ranks compare a
            # digest of the policy.
            try:
                policy = rs_ag_policy.resolve_rs_ag_policy(
                    world_size=world_size, level=level
                )
                if not policy.windows():
                    logger.debug("%s disabled by the policy.", self._tag)
                else:
                    digest = _digest(("rs_ag", _flydsl_version(), policy))
            except rs_ag_policy.NoPolicyError as e:
                logger.debug("%s disabled: %s", self._tag, e)
            except ValueError as e:
                logger.warning("%s disabled: %s", self._tag, e)
        if not vote_on_digest(digest, group, tag=self._tag, env=_RS_AG_ENV):
            return None
        return policy

    def _agree_direct(self, group, world_size: int, level, max_bytes):
        """``(policy, max_bytes)`` of the direct setup, equal on all ranks, else
        raise on all ranks. Level and *max_bytes* are per process, and a rank
        that refused them alone would leave its peers waiting in the engine's
        construction."""
        digest = _POLICY_DECLINED
        error = policy = None
        try:
            if not _FLY_IMPORT_OK:
                raise RuntimeError("flydsl is not importable")
            if level == "RAW":
                raise ValueError(
                    "RAW is an all-gather level only: set up with FP, INT8, INT6 "
                    "or INT4 and pass level='RAW' to all_gather"
                )
            if level not in rs_ag_policy.LEVELS:
                raise ValueError(
                    f"level must be one of {rs_ag_policy.LEVELS}, got {level!r}"
                )
            if max_bytes is None or not 0 < max_bytes <= self.MAX_BYTES:
                raise ValueError(
                    f"max_bytes must be in (0, {self.MAX_BYTES}], got {max_bytes!r}"
                )
            max_bytes = int(max_bytes)
            policy = rs_ag_policy.direct_policy(
                world_size=world_size, level=level, max_bytes=max_bytes
            )
            digest = _digest(("rs_ag_direct", _flydsl_version(), policy))
        except (ValueError, RuntimeError, TypeError) as e:
            error = e
        highest, lowest = _vote(digest, group)
        if error is not None:
            raise error
        if lowest == _POLICY_DECLINED:
            raise RuntimeError(
                f"{self._tag}: a peer rank refused its level or max_bytes"
            )
        if highest != lowest:
            raise ValueError(
                f"{self._tag}: the level, max_bytes, flydsl version, arch or link "
                "differ across ranks"
            )
        return policy, max_bytes

    # ---- the dispatcher's API ------------------------------------------------

    def _eligible(self, t: torch.Tensor, dim: int) -> int | None:
        """Normalized *dim* if this path can split *t* along it, else None."""
        if self.disabled or torch.compiler.is_compiling():
            return None
        if not isinstance(t, torch.Tensor) or t.device != self.device:
            return None
        if t.numel() == 0:
            return None
        return _split_dim(t, dim)

    def should_fly_rs(self, inp: torch.Tensor, dim: int = 0) -> bool:
        """Whether this path reduce-scatters *inp* along *dim*. Never raises."""
        d = self._eligible(inp, dim)
        window = self.windows.get(rs_ag_policy.RsAgOp.ReduceScatter)
        if d is None or inp.dtype != torch.bfloat16 or window is None:
            return False
        if inp.shape[d] % self.world_size:
            return False
        nbytes = inp.numel() * inp.element_size()
        # Each rank's block is whole 16 B atoms.
        if nbytes % (16 * self.world_size):
            return False
        # An open window has no upper bound; the engine rejects sizes over
        # max_bytes.
        return nbytes <= self.max_bytes and window.contains(nbytes)

    def fly_rs(self, inp: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Reduce-scatter *inp* into *out*, this rank's block. Only call when
        :meth:`should_fly_rs` said yes."""
        w = self.world_size
        n = inp.numel() // w
        # ``reshape`` copies a strided input. The engine stages a misaligned
        # input and an output it cannot write in place.
        if out.is_contiguous():
            self.reduce_scatter(inp.reshape(w, n), out.view(1, n))
        else:
            out.copy_(self.reduce_scatter(inp.reshape(w, n)).view(out.shape))
        return out

    def _gather_window(self, inp: torch.Tensor):
        op = (
            rs_ag_policy.RsAgOp.AllGather
            if inp.dtype == torch.bfloat16
            else rs_ag_policy.RsAgOp.RawGather
        )
        return self.windows.get(op)

    def should_fly_ag(self, inp: torch.Tensor, dim: int = 0) -> bool:
        """Whether this path all-gathers *inp* along *dim*. Never raises."""
        if self._eligible(inp, dim) is None:
            return False
        window = self._gather_window(inp)
        nbytes = inp.numel() * inp.element_size()
        if window is None or nbytes % 16:
            return False
        nbytes *= self.world_size
        return nbytes <= self.max_bytes and window.contains(nbytes)

    def fly_ag(self, inp: torch.Tensor, dim: int = 0) -> torch.Tensor:
        """All-gather *inp* along *dim*. Only call when :meth:`should_fly_ag`
        said yes."""
        d = _split_dim(inp, dim)
        w, n = self.world_size, inp.numel()
        shape = inp.shape[:d] + (w * inp.shape[d],) + inp.shape[d + 1 :]
        out = torch.empty((w, n), dtype=inp.dtype, device=inp.device)
        # ``reshape`` copies a strided input; the engine stages a misaligned one.
        self.all_gather(inp.reshape(1, n), out)
        return out.view(shape)

    # ---- row blocks ----------------------------------------------------------

    def _served(self):
        """Return the engine, or raise if there is none."""
        if self.engine is None:
            raise RuntimeError(f"{self._tag} is disabled or closed")
        return self.engine

    def reduce_scatter(
        self,
        full: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        halo_rows: int = 0,
    ) -> torch.Tensor:
        """``(T, H)`` bf16 per rank -> ``(T/W + halo_rows, H)`` rows of the sum
        at the level: this rank's block, preceded by *halo_rows* rows (followed
        on rank 0). Halo rows are bitwise equal to the same rows on their
        owner.

        ``T`` must be divisible by ``W``. The block must be a multiple of 16
        bytes. With a halo, the block and the halo must be multiples of 32
        bytes."""
        return self._served().reduce_scatter(full, out, halo_rows)

    def all_gather(
        self,
        shard: torch.Tensor,
        out: torch.Tensor | None = None,
        *,
        level: str | None = None,
    ) -> torch.Tensor:
        """``(S, H)`` per rank -> ``(W*S, H)``, blocks in rank order. A stacked
        ``(n, S, H)`` block gathers segment-major into ``(n, W*S, H)``.

        ``level="RAW"`` moves the bytes of any dtype unchanged. Other levels
        take bf16. Without *level*, bf16 uses the setup level and other dtypes
        use RAW. Each segment must be a multiple of 16 bytes."""
        engine = self._served()
        if level is None:
            raw = getattr(shard, "dtype", torch.bfloat16) != torch.bfloat16
            lv = quick_rs_ag.RAW if raw else None
        elif level in _GATHER_LEVELS:
            lv = getattr(quick_rs_ag, level)
        else:
            raise ValueError(f"level must be one of {_GATHER_LEVELS}, got {level!r}")
        return engine.all_gather(shard, out, lv)

    def all_gather_parts(self, *parts: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Exact all-gather of up to ``MAX_PARTS`` separately allocated parts
        of this rank's block. Each part is a non-empty ``(S, ...)`` tensor of
        any dtype and a multiple of 16 bytes, gathered into ``(W*S, ...)`` in
        rank order. No concatenation before or copy after the gather, unless a
        part is strided or misaligned.

        All parts are checked before the first launch, because a refusal after
        a launch would leave the peers waiting."""
        engine = self._served()
        w = engine.world_size
        if not 1 <= len(parts) <= self.MAX_PARTS:
            raise ValueError(
                f"all_gather_parts takes 1 to {self.MAX_PARTS} parts, got "
                f"{len(parts)}"
            )
        for part in parts:
            if not isinstance(part, torch.Tensor) or part.dim() < 1:
                raise ValueError("all_gather_parts takes (S, ...) tensors")
            if part.device != engine.device:
                raise ValueError(
                    f"all_gather_parts takes tensors on {engine.device}, got "
                    f"{part.device}"
                )
            nbytes = part.numel() * part.element_size()
            if nbytes == 0 or nbytes % 16:
                raise ValueError(
                    f"each part must be a non-empty multiple of 16 bytes, got "
                    f"{nbytes} B"
                )
            if w * nbytes > engine.max_bytes:
                raise ValueError(
                    f"a part gathers to {w * nbytes} B, over "
                    f"max_bytes={engine.max_bytes}"
                )
        outs = []
        for part in parts:
            # The byte view needs a contiguous part with its values in memory
            # (a conjugate or negative view holds them unresolved); the engine
            # stages a misaligned one.
            part = part.resolve_conj().resolve_neg().contiguous()
            out = part.new_empty((part.shape[0] * w, *part.shape[1:]))
            # Bytes, one row per rank: RAW moves any dtype.
            engine.all_gather(
                part.view(-1).view(torch.uint8).view(1, -1),
                out.view(-1).view(torch.uint8).view(w, -1),
                level=quick_rs_ag.RAW,
            )
            outs.append(out)
        return tuple(outs)

    # ---- lifetime ------------------------------------------------------------

    @property
    def inbox_bytes(self) -> int:
        return 0 if self.engine is None else self.engine.inbox_bytes

    def close(self):
        if self.engine is not None:
            try:
                self.engine.close()
            except (AttributeError, RuntimeError):
                pass
            self.engine = None
        self.policy = None
        self.windows = {}
        self.disabled = True

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except (AttributeError, RuntimeError, TypeError):
            pass
