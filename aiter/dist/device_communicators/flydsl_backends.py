# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The FlyDSL backends of the communicators: the quantized plain all-reduce
(``FlyDSLQuickAllReduce``), the fused all-reduce + RMSNorm
(``FlyDSLAllReduceRMSNorm``), the exact Gemma all-reduce + RMSNorm on
graph-registered inputs (``FlyDSLPullAllReduceRMSNorm``) and the fused
all-reduce + AttnRes read (``FlyDSLAllReduceAttnRes``).

The message size windows come from the policies, ``resolve_family_policy`` and
``resolve_fused_policy``, and ``AITER_FLY_AR_<ALG>_{MIN,MAX}_BYTES`` and
``AITER_FLY_AR_FUSED_<ALG>_{MIN,MAX}_BYTES`` override them.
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
    from aiter.ops.flydsl import allreduce_policy as fly_policy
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
    fly_policy = None
    _cuda_index = None
    check_groups = None
    eligible_payload_bytes = None
    probe_peer_topology = None
    OneShotAllReduceRMSNorm = None
    FlyQuickAllReduce = None
    FlyQuickAllReduceRMSNorm = None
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


def vote_on_digest(digest: int, group, *, tag: str) -> bool:
    """Whether every rank of *group* holds the same digest, and it is not the
    declined marker.

    Building an engine is a collective, so a rank that declines alone must not
    leave its peers waiting in one. Every rank that reaches a FlyDSL init calls
    this, whatever its own verdict: FlyDSL off, not importable, an unsupported
    arch or a policy it cannot resolve all vote ``_POLICY_DECLINED``. If any
    rank would build and the digests differ, every rank logs it.
    """
    both = torch.tensor([digest, -digest], dtype=torch.int64)
    dist.all_reduce(both, op=dist.ReduceOp.MAX, group=group)
    highest, lowest = int(both[0]), -int(both[1])
    if highest == lowest:
        return digest != _POLICY_DECLINED
    logger.warning(
        "%s disabled: the ranks disagree on the FlyDSL setup (check that the "
        "AITER_FLY_AR* variables, the arch and the link are the same on every "
        "rank).",
        tag,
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
        fly_policy.fused_platform_ladders(world_size=world_size, link=link, arch=arch),
        fly_policy.fused_hiddens(hiddens),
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
        elif not fly_policy.enabled():
            pass
        elif quantization is None:
            logger.debug("%s disabled: no FlyDSL schedule for this regime.", self._tag)
        elif quantization not in FLY_QUANTIZATIONS:
            logger.warning(
                "%s disabled: supported quantizations are %s.",
                self._tag,
                tuple(FLY_QUANTIZATIONS),
            )
        elif world_size not in fly_policy.SUPPORTED_WORLDS:
            logger.debug("%s disabled: no schedule for TP%d.", self._tag, world_size)
        else:
            from aiter.jit.utils.chip_info import get_gfx_runtime

            arch = get_gfx_runtime()
            if arch not in fly_policy.SUPPORTED_ARCHS:
                logger.debug("%s disabled: unsupported arch %s.", self._tag, arch)
            else:
                # The link and the policy come from the environment of each
                # process, and a digest of everything the build depends on is
                # what the ranks compare.
                try:
                    link = fly_policy.detect_link()
                    policy = fly_policy.resolve_family_policy(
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
                except fly_policy.NoPolicyError as e:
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
            if alg != fly_policy.AllReduceAlgorithm.OneShot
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
                hier = alg == fly_policy.AllReduceAlgorithm.TwoShotHierarchical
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
        elif not fly_policy.enabled():
            pass
        elif not serve:
            logger.debug("%s disabled: not served in this configuration.", self._tag)
        elif world_size not in fly_policy.SUPPORTED_WORLDS:
            logger.debug("%s disabled: no schedule for TP%d.", self._tag, world_size)
        else:
            from aiter.jit.utils.chip_info import get_gfx_runtime

            arch = get_gfx_runtime()
            if arch not in fly_policy.SUPPORTED_ARCHS:
                logger.debug("%s disabled: unsupported arch %s.", self._tag, arch)
            else:
                # The link and the policy come from the environment of each
                # process. Building an engine is a collective, so ranks that
                # resolved different policies would deadlock in the IPC
                # exchange. Every rank therefore votes a digest of what it
                # would build (or the declined marker) first, and all of them
                # proceed only when the digests are the same.
                try:
                    link = fly_policy.detect_link()
                    policy = fly_policy.resolve_fused_policy(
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
                except fly_policy.NoPolicyError as e:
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
            if self._quantized != (alg == fly_policy.AllReduceAlgorithm.OneShot)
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
        for h in fly_policy.fused_hiddens(hiddens):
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
        if family == fly_policy.AllReduceAlgorithm.OneShot.value:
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
        if nbytes % 16 or nbytes > fly_policy.MAX_PAYLOAD_BYTES:
            return False
        family = self.family_for(nbytes)
        eng = self._engines.get(family)
        # supports_hidden is the geometry gate: one workgroup covers one row, so
        # most widths have no build at all in a given family.
        if eng is None or not eng.supports_hidden(hidden):
            return False
        if nbytes > fly_policy.PAD_MASK_MAX_BYTES and eng.pads_hidden(hidden) != hidden:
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


class FlyDSLAllReduceAttnRes:
    """FlyDSL all-reduce with the attention-residual (AttnRes) read fused on:
    ``OneShotAllReduceAttnRes`` up to ``FUSED_MAX_TOKENS`` tokens,
    ``FlyQuickAllReduceAttnResPrefill`` above, where the measured policy
    (``allreduce_policy.fused_attn_res_takes``) says it pays.

    The same contract as ``FlyDSLAllReduceRMSNorm``:

    * The ranks vote a digest of the policy they resolved before anything is
      built; a rank that declines or disagrees disables the path on every rank.
    * Engines are per (hidden, eps). A width is made ready before HIP graph
      capture by ``hiddens=`` / ``AITER_FLY_AR_ATTN_RES_HIDDENS`` at construction,
      by :meth:`prime`, or by its first eager call. Making it ready builds the
      engines (IPC buffers, a collective that votes its own failures), compiles
      every launch the policy can run without launching it, has every rank
      agree that all of them compiled, and only then runs one call on zeros per
      launch on every rank, which keeps the launch handles.
    * If any rank fails, every rank marks the width failed and declines it from
      then on (``None``): the caller's own all-reduce and read serve the call.
    * Inside a capture an unready width declines instead of building.
    """

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        *,
        hiddens: tuple[int, ...] = (),
    ):
        self.disabled = True
        self._tag = "FlyDSL fused AR+AttnRes"
        self._decode: dict[int, Any] = {}
        self._prefill: dict[int, Any] = {}
        # (hidden, eps) widths that are ready / failed on some rank; the same on
        # every rank, only _prepare's agreement changes them.
        self._ready: set[tuple] = set()
        self._failed: set[tuple] = set()
        self._warned_capture = False

        world_size = dist.get_world_size(group=group)
        digest = _POLICY_DECLINED
        arch = link = platform = None
        if not _FLY_IMPORT_OK:
            logger.debug("%s disabled: flydsl is not importable.", self._tag)
        elif not fly_policy.enabled():
            # off unless AITER_FLY_AR=1, like the other FlyDSL backends; the vote below still runs on every rank
            logger.debug("%s disabled: AITER_FLY_AR is not 1.", self._tag)
        else:
            from aiter.jit.utils.chip_info import get_gfx_runtime

            try:
                arch = get_gfx_runtime()
                link = fly_policy.detect_link()
                platform = fly_policy.fused_attn_res_platform(
                    arch=arch, link=link, world_size=world_size
                )
                if platform:
                    digest = _digest(
                        (
                            _flydsl_version(),
                            arch,
                            link,
                            world_size,
                            sorted(platform.items(), key=lambda kv: kv[0]),
                            fly_policy.fused_hiddens(
                                hiddens, fly_policy.ATTN_RES_HIDDENS_ENV
                            ),
                        )
                    )
                else:
                    logger.debug(
                        "%s disabled: no rules for %s/%s/TP%d.",
                        self._tag,
                        arch,
                        link,
                        world_size,
                    )
            except Exception as e:  # noqa: BLE001
                logger.warning("%s disabled: %s", self._tag, e)
        if not vote_on_digest(digest, group, tag=self._tag):
            return

        self.group = group
        self.device = device
        self.rank = dist.get_rank(group=group)
        self.world_size = world_size
        self._cell = {"arch": arch, "link": link, "world_size": world_size}
        self.disabled = False
        logger.info(
            "%s enabled: TP%d on %s, widths %s.",
            self._tag,
            world_size,
            link,
            sorted(platform),
        )
        for h in fly_policy.fused_hiddens(hiddens, fly_policy.ATTN_RES_HIDDENS_ENV):
            self.prime(h)

    def accepts(self, inp, residual, bank, nvb, cw, ow) -> bool:
        """Whether the inputs have the dtypes and layouts the kernels take;
        anything else is the caller's path (None), not an error. Never raises."""
        if self.disabled:
            return False
        try:
            m, h = inp.shape
            bf16 = torch.bfloat16
            dev = inp.device
            return (
                inp.dtype == bf16
                and residual.dtype == bf16
                and bank.dtype == bf16
                and tuple(residual.shape) == (m, h)
                and inp.is_contiguous()
                and residual.is_contiguous()
                and bank.dim() == 3
                and bank.shape[0] >= m
                and 1 <= int(nvb) <= bank.shape[1]
                and bank.shape[2] == h
                and bank.stride(2) == 1
                and bank.stride(0) % 2 == 0
                and bank.stride(1) % 2 == 0
                and cw.is_floating_point()
                and ow.is_floating_point()
                and tuple(cw.shape) == (h,)
                and tuple(ow.shape) == (h,)
                and residual.device == dev
                and bank.device == dev
                and cw.device == dev
                and ow.device == dev
            )
        except Exception:  # noqa: BLE001
            return False

    def takes(self, place, num_tokens, nvb, hidden, *, graph) -> bool:
        """Whether the policy fuses this call (the same answer on every rank)."""
        if self.disabled:
            return False
        from aiter.ops.flydsl.one_shot_allreduce import ATTN_RES_MAX_NVB

        if not 1 <= int(nvb) <= ATTN_RES_MAX_NVB:
            # _prepare builds decode and prefill launches for nvb 1..ATTN_RES_MAX_NVB only; another nvb would
            # compile lazily, without a vote, possibly inside a capture
            return False
        if num_tokens > self._decode_max() and (
            hidden % 512
            or num_tokens
            > fly_policy.fused_attn_res_max_tokens(hidden=hidden, **self._cell)
        ):
            # the prefill buffers are sized from the policy's largest token count
            return False
        return fly_policy.fused_attn_res_takes(
            place, num_tokens, nvb, graph=graph, hidden=hidden, **self._cell
        )

    @staticmethod
    def _decode_max():
        from aiter.ops.flydsl.one_shot_allreduce import ATTN_RES_MAX_TOKENS

        return ATTN_RES_MAX_TOKENS

    def prime(
        self, hidden: int, score_eps: float = 1e-6, out_eps: float = 1e-6
    ) -> bool:
        """Make *hidden* ready on every rank (a collective, outside capture).
        False when the policy has no rules for it or it failed on some rank."""
        if self.disabled:
            return False
        return self._prepare(int(hidden), (float(score_eps), float(out_eps)))

    def _plan(self, hidden):
        """What _prepare builds for *hidden*, from the policy alone: the decode
        (m, nvb) launches, the prefill launch config, its nvbs and the largest
        prefill it takes. None when no rule fuses this width."""
        from aiter.ops.flydsl.one_shot_allreduce import (
            ATTN_RES_MAX_NVB as MAX_NVB,
        )

        top = fly_policy.fused_attn_res_max_tokens(hidden=hidden, **self._cell)
        if top <= 0 or hidden % 512:
            return None
        entry = fly_policy.fused_attn_res_platform(**self._cell)[hidden]
        modes = [
            (mode, rule)
            for place in fly_policy.ATTN_RES_PLACES
            for mode in ("graph", "eager")
            for rule in entry.get(place, {}).get(mode, [])
        ]
        rules = [rule for _, rule in modes]
        dmax = self._decode_max()
        decode = [
            (m, nvb)
            for m in range(1, dmax + 1)
            for nvb in range(1, MAX_NVB + 1)
            if any(
                r["min_tokens"] <= m <= r["max_tokens"] and nvb >= r["min_nvb"]
                for r in rules
            )
        ]
        cfg = fly_policy.fused_attn_res_prefill_config(hidden=hidden, **self._cell)
        prefill_nvbs = []
        if cfg is not None:
            prefill_nvbs = [
                nvb
                for nvb in range(1, MAX_NVB + 1)
                if any(r["max_tokens"] > dmax and nvb >= r["min_nvb"] for r in rules)
            ]
        # the largest prefill the policy fuses, rounded up to whole rows per rank
        max_tokens = -(-top // self.world_size) * self.world_size
        # a prefill fused under a graph capture also runs the in-place launch (no copy-in)
        graph_prefill = bool(prefill_nvbs) and any(
            mode == "graph" and r["max_tokens"] > dmax for mode, r in modes
        )
        return decode, cfg, prefill_nvbs, max_tokens, graph_prefill

    def _prepare(self, hidden: int, eps: tuple) -> bool:
        """Make (hidden, eps) ready on every rank, or on none of them."""
        key = (hidden, eps)
        if key in self._ready:
            return True
        if key in self._failed:
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
        # 1. local: the plan and the imports, agreed before any collective
        ok, plan = True, None
        try:
            from aiter.ops.flydsl.fused_ar_attn_res_prefill import (
                FlyQuickAllReduceAttnResPrefill,
            )
            from aiter.ops.flydsl.one_shot_allreduce import (
                OneShotAllReduceAttnRes,
            )

            plan = self._plan(hidden)
        except Exception:
            logger.warning(
                "%s: no plan for hidden=%d.", self._tag, hidden, exc_info=True
            )
            ok = False
        if not all_ranks_agree(ok, self.group):
            return self._fail(key, ok)
        if plan is None:  # no rule fuses this width, on any rank (same policy)
            self._failed.add(key)
            return False
        decode, cfg, prefill_nvbs, max_tokens, graph_prefill = plan
        # the prefill launch of each nvb (policy by_nvb), and its in-place twin when a graph may capture it
        pf_cfgs = {
            nvb: fly_policy.fused_attn_res_prefill_config(
                hidden=hidden, nvb=nvb, **self._cell
            )
            for nvb in prefill_nvbs
        }

        def pf_launches(nvb):
            got = [self._pf_launch(pf_cfgs[nvb], eps)]
            if graph_prefill:
                got.append(self._pf_launch(pf_cfgs[nvb], eps, graph=True))
            return got

        # 2. the engines, in steps that each end in an agreement every rank joins: a rank that fails in a local
        # step tells its peers there instead of leaving them waiting in the next collective
        #   a. local: the decode object and its kernel specs
        #   b. collectives (each votes its own setup failure and raises on every rank together): the decode
        #      engines, then the prefill heaps
        #   c. local: every launch compiled without running it
        state = {"dec": self._decode.get(hidden), "pf": self._prefill.get(hidden)}

        def decode_specs():
            if state["dec"] is None:
                state["dec"] = self._decode[hidden] = OneShotAllReduceAttnRes(
                    group=self.group,
                    device=self.device,
                    rank=self.rank,
                    world_size=self.world_size,
                    hidden=hidden,
                    link=self._cell["link"],
                )
            state["dec"].specs()

        def prefill_heaps():
            if state["pf"] is None:
                state["pf"] = self._prefill[hidden] = FlyQuickAllReduceAttnResPrefill(
                    self.group,
                    self.device,
                    self.rank,
                    max_tokens * hidden,
                    world=self.world_size,
                    data_mem=cfg["data_mem"],
                )

        def compile_all():
            for m, nvb in decode:
                state["dec"].compile_only(m, nvb, eps)
            for nvb in prefill_nvbs:
                for launch in pf_launches(nvb):
                    state["pf"].compile_only(hidden, nvb, *launch)

        steps = []
        if decode:
            steps += [("decode kernels", decode_specs)]
            steps += [("decode engines", lambda: state["dec"].engines())]
        if prefill_nvbs:
            steps += [("prefill heaps", prefill_heaps)]
        steps += [("compile", compile_all)]
        for what, fn in steps:
            if not self._step(key, what, fn):
                return False
        dec, pf = state["dec"], state["pf"]
        # 3. every rank compiled everything: one call per launch on zeros keeps
        # the handles, so calls inside a capture only launch. The zeros are
        # allocated first and agreed on, so no rank fails between the peers'
        # launches of these collective kernels.
        ok = True
        try:
            dec_zeros = [(m, nvb, dec.zeros(m, nvb)) for m, nvb in decode]
            pf_zeros = [(nvb, pf._zeros(hidden, nvb)) for nvb in prefill_nvbs]
        except Exception:
            logger.warning(
                "%s: could not allocate the warm-up of hidden=%d.",
                self._tag,
                hidden,
                exc_info=True,
            )
            ok = False
        if not all_ranks_agree(ok, self.group):
            return self._abort(key, ok)
        for m, nvb, z in dec_zeros:
            dec.warm(m, nvb, eps, z)
        for nvb, z in pf_zeros:
            for launch in pf_launches(nvb):
                pf.warm(hidden, nvb, *launch, zeros=z)
        torch.cuda.synchronize(self.device)
        self._ready.add(key)
        self._plans = getattr(self, "_plans", {})
        self._plans[hidden] = (pf_cfgs, max_tokens)
        return True

    @staticmethod
    def _pf_launch(cfg, eps, graph=False):
        """The prefill launch arguments; graph: the in-place launch a captured call runs (no copy-in)."""
        from aiter.ops.flydsl.fused_ar_attn_res_prefill import (
            FlyQuickAllReduceAttnResPrefill as P,
        )

        knobs = P._knobs(cfg["knobs"])
        return (
            cfg["nwg"],
            cfg["nwaves"],
            eps[0],
            eps[1],
            P.graph_knobs(knobs) if graph else cfg["knobs"],
            cfg["wpe"],
        )

    def capture(self):
        """Around every graph capture on every rank (when custom all-reduce registers graph inputs): the prefill
        calls captured inside read the ranks' inputs in place, registered when it exits.
        """
        import contextlib

        stack = contextlib.ExitStack()
        if not self.disabled:
            for hidden in sorted(self._prefill):
                stack.enter_context(self._prefill[hidden].capture())
        return stack

    def _step(self, key, what, fn) -> bool:
        """Run one local step or self-voting collective of _prepare, then agree on it; False (and the width's
        new engines released) if it failed on any rank."""
        ok = True
        try:
            fn()
        except Exception:
            logger.warning(
                "%s: %s failed for hidden=%d.", self._tag, what, key[0], exc_info=True
            )
            ok = False
        if all_ranks_agree(ok, self.group):
            return True
        return self._abort(key, ok)

    def _abort(self, key, ok_here) -> bool:
        """A failed _prepare of key: release the width's engines unless another eps of the width is ready and
        serving (it shares them; the failed key only added local compiled launches), then decline key.
        """
        hidden = key[0]
        if not any(k[0] == hidden for k in self._ready):
            self._close_width(hidden)
        return self._fail(key, ok_here)

    def _fail(self, key, ok_here) -> bool:
        self._failed.add(key)
        logger.warning(
            "%s: hidden=%d eps=%s failed on %s; every rank declines it.",
            self._tag,
            key[0],
            key[1],
            "a peer rank" if ok_here else "this rank",
        )
        return False

    def _close_width(self, hidden):
        """Release a width's engines on every rank (all of them are here). Every eps of the width leaves _ready."""
        self._ready = {k for k in self._ready if k[0] != hidden}
        for engines in (self._decode, self._prefill):
            eng = engines.pop(hidden, None)
            if eng is not None:
                try:
                    eng.close()
                except Exception:
                    logger.warning("%s: close failed.", self._tag, exc_info=True)

    def _capture_blocked(self, key) -> bool:
        """Whether this call would have to build, with a capture already open."""
        if key in self._ready or not torch.cuda.is_current_stream_capturing():
            return False
        if not self._warned_capture:
            self._warned_capture = True
            logger.warning(
                "%s: declining hidden=%d inside a graph capture because it is "
                "not built yet, so this capture will not fuse. Pre-build it "
                "with AITER_FLY_AR_ATTN_RES_HIDDENS=%d or a warmup call before "
                "capture.",
                self._tag,
                key[0],
                key[0],
            )
        return True

    def ready(self, hidden, score_eps=1e-6, out_eps=1e-6) -> bool:
        """Whether (hidden, eps) is ready; makes it ready outside capture."""
        key = (int(hidden), (float(score_eps), float(out_eps)))
        if self.disabled or key in self._failed or self._capture_blocked(key):
            return False
        return self._prepare(*key)

    def run(self, inp, residual, bank, nvb, cw, ow, score_eps, out_eps):
        """``(out, prefix)``. Only call after takes() and ready() said yes."""
        m, hidden = int(inp.shape[0]), int(inp.shape[1])
        # one rule for both engines: fp32 weights, converted here
        cw = cw.float().contiguous()
        ow = ow.float().contiguous()
        if m <= self._decode_max():
            return self._decode[hidden](
                inp, residual, bank, nvb, cw, ow, score_eps, out_eps
            )
        pf_cfgs, _ = self._plans[hidden]
        cfg = pf_cfgs.get(int(nvb)) or fly_policy.fused_attn_res_prefill_config(
            hidden=hidden, nvb=int(nvb), **self._cell
        )
        out = torch.empty_like(inp)
        prefix = torch.empty_like(inp)
        self._prefill[hidden].fused(
            inp.contiguous(),
            residual.contiguous(),
            bank[:, :nvb],
            cw,
            ow,
            out,
            prefix,
            *self._pf_launch(cfg, (score_eps, out_eps)),
        )
        return out, prefix

    def close(self):
        for hidden in list(set(self._decode) | set(self._prefill)):
            self._close_width(hidden)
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
    return bool(fly_policy is not None and fly_policy.enabled())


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
        elif world_size not in fly_policy.SUPPORTED_WORLDS:
            logger.debug("%s disabled: no schedule for TP%d.", self._tag, world_size)
        else:
            from aiter.jit.utils.chip_info import get_gfx_runtime

            arch = get_gfx_runtime()
            if arch not in fly_policy.SUPPORTED_ARCHS:
                logger.debug("%s disabled: unsupported arch %s.", self._tag, arch)
            else:
                # The window and the rungs come from the fused policy of this
                # process's environment; the digest covers both, so ranks that
                # resolved different ones decline together instead of
                # deadlocking in the engine's IPC exchange.
                try:
                    link = fly_policy.detect_link()
                    window = fly_policy.resolve_fused_policy(
                        world_size=world_size, arch=arch, link=link
                    ).pull_window()
                    kw = {"world_size": world_size, "link": link, "arch": arch}
                    ladders = {
                        h: fly_policy.fused_pull_ladder(**kw, hidden=h)
                        for h in fly_policy.fused_pull_hiddens(**kw)
                    }
                    if window is None or not ladders:
                        logger.debug("%s disabled by the policy.", self._tag)
                    else:
                        self._hiddens = tuple(sorted(ladders))
                        digest = _pull_digest(
                            link=link, arch=arch, window=window, ladders=ladders
                        )
                except fly_policy.NoPolicyError as e:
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
