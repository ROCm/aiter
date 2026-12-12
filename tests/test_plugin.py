# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, ClassVar, NamedTuple

import pytest

from aiter import plugin


@dataclass
class _EntryPoint:
    name: str
    target: Any

    def load(self) -> Any:
        if isinstance(self.target, Exception):
            raise self.target
        return self.target


class _Provider:
    def __init__(self, name: str, selected: plugin.KernelCandidate | None = None):
        self.name = name
        self.api_versions = {plugin.API_VERSION}
        self.op_versions = {"test.add": {1}}
        self.selected = selected
        self.select_calls = 0

    def select(self, op, args, kwargs):
        self.select_calls += 1
        return self.selected


@pytest.fixture(autouse=True)
def _clean_plugin_state(monkeypatch):
    monkeypatch.delenv("AITER_PLUGINS", raising=False)
    plugin._reset_for_testing()
    yield
    plugin._reset_for_testing()


def _route_add(native_calls: list[tuple[int, int]]):
    @plugin.route(op="test.add", version=1)
    def add(left: int, right: int = 1) -> int:
        native_calls.append((left, right))
        return left + right

    return add


def _enabled_but_unable(monkeypatch, name: str = "aklr") -> _Provider:
    """An enabled provider that cannot serve ``test.add`` version 1.

    Dispatch records a Decision only while at least one provider is enabled, so
    a test about the record itself has to reach that state. This is the cheapest
    one that still routes native: the provider is installed and enabled, and
    declares another contract version, so it is never asked.
    """

    provider = _Provider(name)
    provider.op_versions = {"test.add": {7}}
    monkeypatch.setattr(plugin, "_entry_points", lambda: (_EntryPoint(name, provider),))
    plugin.configure(enable=(name,), source="test")
    return provider


def _candidate(provider: str, result: int = 100) -> plugin.KernelCandidate:
    return plugin.KernelCandidate(
        provider=provider,
        kernel_id="kernel-1",
        artifact_digest="sha256:abc",
        qualification="experimental",
        run=lambda *args, **kwargs: result,
    )


def test_no_provider_uses_native_path_and_discovers_lazily(monkeypatch):
    discovery_calls = 0

    def entry_points():
        nonlocal discovery_calls
        discovery_calls += 1
        return ()

    monkeypatch.setattr(plugin, "_entry_points", entry_points)
    native_calls = []
    add = _route_add(native_calls)

    assert discovery_calls == 0
    assert add(2, right=3) == 5
    assert add(4) == 5
    assert native_calls == [(2, 3), (4, 1)]
    assert discovery_calls == 0, (
        "nothing is enabled, so no answer about who is installed can change "
        "this call: dispatch must not pay to find out"
    )
    assert plugin.last_decision() is None, "nothing enabled, nothing recorded"
    assert plugin.explain("test.add", 2, 3).decision == plugin.Decision(
        op=plugin.Op("test.add", 1),
        route="native",
        reason="no-provider",
        config_source="default-deny",
    ), "the read still answers in full, and is what pays for discovery"
    assert discovery_calls == 1


def test_disabled_plugins_do_not_trigger_discovery(monkeypatch):
    monkeypatch.setenv("AITER_PLUGINS", "0")
    monkeypatch.setattr(
        plugin,
        "_entry_points",
        lambda: pytest.fail("disabled plugins must not be discovered"),
    )
    add = _route_add([])

    assert add(2, 3) == 5
    # The kill switch is a free path: one flag check, straight to native. The
    # feature is off, so there is nothing to observe and nothing is recorded.
    assert plugin.last_decision() is None


@pytest.mark.parametrize("outcome", [None, RuntimeError("selection failed")])
def test_decline_or_select_error_uses_visible_native_fallback(monkeypatch, outcome):
    class Provider(_Provider):
        def select(self, op, args, kwargs):
            if isinstance(outcome, Exception):
                raise outcome

    provider = Provider("aklr")
    plugin.configure(enable=("aklr",), source="test")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )
    native_calls = []
    add = _route_add(native_calls)

    assert add(2, 3) == 5
    assert native_calls == [(2, 3)]
    assert plugin.last_decision().reason == (
        "provider-select-error"
        if isinstance(outcome, Exception)
        else "provider-declined"
    )


def test_selected_candidate_records_provenance(monkeypatch):
    provider = _Provider("aklr", _candidate("aklr"))
    plugin.configure(enable=("aklr",), source="test")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )
    native_calls = []

    assert _route_add(native_calls)(2, 3) == 100
    assert native_calls == []
    assert plugin.last_decision() == plugin.Decision(
        op=plugin.Op("test.add", 1),
        route="provider",
        reason="selected",
        provider="aklr",
        kernel_id="kernel-1",
        artifact_digest="sha256:abc",
        qualification="experimental",
        config_source="configure:test",
    )


def test_aiter_signature_is_enforced_before_provider_selection(monkeypatch):
    provider = _Provider("aklr", _candidate("aklr"))
    plugin.configure(enable=("aklr",), source="test")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        _route_add([])(2, unknown=3)

    assert provider.select_calls == 0
    assert plugin.last_decision() is None


def test_run_error_propagates_without_native_fallback(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("kernel failed")

    candidate = plugin.KernelCandidate(
        provider="aklr",
        kernel_id="broken-kernel",
        artifact_digest="sha256:def",
        qualification="experimental",
        run=fail,
    )
    provider = _Provider("aklr", candidate)
    plugin.configure(enable=("aklr",), source="test")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )
    native_calls = []

    with pytest.raises(RuntimeError, match="kernel failed"):
        _route_add(native_calls)(2, 3)

    assert native_calls == []
    assert plugin.last_decision().provider == "aklr"
    assert plugin.last_decision().route == "provider"


def test_enable_list_order_is_the_preference_order(monkeypatch):
    """The enable order must beat alphabetical order, or it is not covered.

    Both providers are asked. Selection compares reported measurements, and a
    comparison needs every offer in hand -- there is no asking the first and
    stopping, because whether a later provider reports a faster kernel is not
    knowable without asking it. Neither of these reports anything, so the
    enable order decides, which is what this test is about.
    """

    zebra = _Provider("zebra", _candidate("zebra", 200))
    alpha = _Provider("alpha", _candidate("alpha", 100))
    plugin.configure(enable=("zebra", "alpha"), source="test")
    monkeypatch.setattr(
        plugin,
        "_entry_points",
        lambda: (_EntryPoint("z-entry", zebra), _EntryPoint("a-entry", alpha)),
    )

    assert _route_add([])(2, 3) == 200
    assert zebra.select_calls == 1
    assert alpha.select_calls == 1


def test_broken_and_incompatible_providers_are_isolated(monkeypatch):
    warnings = []
    incompatible = _Provider("old")
    incompatible.api_versions = {plugin.API_VERSION + 1}
    good = _Provider("good", _candidate("good"))
    plugin.configure(enable=("good",), source="test")
    monkeypatch.setattr(plugin.logger, "warning", lambda *args: warnings.append(args))
    monkeypatch.setattr(
        plugin,
        "_entry_points",
        lambda: (
            _EntryPoint("broken", ImportError("missing dependency")),
            _EntryPoint("old", incompatible),
            _EntryPoint("good", good),
        ),
    )

    assert _route_add([])(2, 3) == 100
    assert plugin.last_decision().provider == "good"
    assert len(warnings) == 2
    assert {args[0] for args in warnings} == {
        "Skipping provider entry point %s: %s",
        "Skipping provider %s: %s",
    }
    # An installed provider that never serves is the first thing an operator
    # asks about, so status() has to say what was skipped and why.
    skipped = {
        entry["entry_point"]: entry["reason"]
        for entry in plugin.status()["skipped_providers"]
    }
    assert set(skipped) == {"broken", "old"}
    assert "missing dependency" in skipped["broken"]
    assert "this aiter accepts" in skipped["old"]


def test_installed_provider_is_not_enabled_by_default(monkeypatch):
    provider = _Provider("aklr", _candidate("aklr"))
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )
    native_calls = []
    add = _route_add(native_calls)

    assert add(2, 3) == 5
    assert native_calls == [(2, 3)]
    assert provider.select_calls == 0
    assert plugin.last_decision() is None, "nothing enabled, nothing recorded"
    assert plugin.explain("test.add", 2, 3).decision.reason == "provider-not-enabled"

    plugin.configure(enable=("aklr",), source="test")
    assert add(2, 3) == 100
    assert provider.select_calls == 1
    assert plugin.last_decision().route == "provider"


def test_non_candidate_return_falls_back_to_native(monkeypatch):
    class Garbage(_Provider):
        def select(self, op, args, kwargs):
            return 42

    provider = Garbage("aklr")
    plugin.configure(enable=("aklr",), source="test")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )
    native_calls = []
    add = _route_add(native_calls)

    assert add(2, 3) == 5
    assert native_calls == [(2, 3)]
    assert plugin.last_decision().reason == "invalid-candidate"
    assert plugin.last_decision().provider == "aklr"


def _enabled_pair(monkeypatch):
    alpha = _Provider("alpha", _candidate("alpha", 100))
    zebra = _Provider("zebra", _candidate("zebra", 200))
    monkeypatch.setattr(
        plugin,
        "_entry_points",
        lambda: (_EntryPoint("alpha", alpha), _EntryPoint("zebra", zebra)),
    )
    return alpha, zebra


def test_an_environment_change_is_not_observed_without_reload(monkeypatch):
    provider = _Provider("aklr", _candidate("aklr"))
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )
    plugin.configure(enable=("aklr",), source="test")
    add = _route_add([])
    assert add(2, 3) == 100

    monkeypatch.setenv("AITER_PLUGINS", "0")
    assert add(2, 3) == 100, "the snapshot is taken at first dispatch"
    plugin.reload_config()
    assert add(2, 3) == 5


def test_generation_bumps_on_change_but_not_on_an_identical_reload(monkeypatch):
    plugin.configure(enable=["alpha"], source="framework")
    first = plugin._config().generation

    plugin.reload_config()
    assert plugin._config().generation == first, "identical snapshot must not bump"

    plugin.configure(enable=("zebra",), source="test")
    plugin.reload_config()
    assert plugin._config().generation == first + 1


def test_eligible_list_is_cached_per_generation(monkeypatch):
    _enabled_pair(monkeypatch)
    plugin.configure(enable=("alpha",), source="test")
    add = _route_add([])
    assert add(2, 3) == 100
    cached = dict(plugin._eligible_cache)
    assert cached, "the eligible list must be cached"

    assert add(2, 3) == 100
    assert dict(plugin._eligible_cache) == cached, "a second call must reuse it"

    plugin.configure(enable=("zebra",), source="test")
    plugin.reload_config()
    assert add(2, 3) == 200
    assert dict(plugin._eligible_cache) != cached, "a bump must invalidate it"


def test_configure_requires_a_source():
    with pytest.raises(ValueError):
        plugin.configure(enable=["alpha"], source="   ")
    with pytest.raises(TypeError):
        plugin.configure(["alpha"], source="positional-is-rejected")  # type: ignore[misc]


class _OpaqueDefault:
    """A default whose repr cannot be parsed back, like ``dtypes.fp32``."""

    def __repr__(self) -> str:
        return "<dtype object at 0x...>"


_OPAQUE = _OpaqueDefault()


def _positional(out, input, weight, epsilon, gemma_norm=False): ...
def _many_defaults(x, scale=None, scale_dtype=_OPAQUE, quant_dtype=_OPAQUE): ...
def _keyword_only(x, *, eps=1e-6, out=None): ...
def _positional_only(x, y, /, z=3): ...
def _single(x): ...
def _empty(): ...
def _var_positional(x, *rest, **options): ...


@pytest.mark.parametrize(
    ("native", "args", "kwargs"),
    [
        (_positional, ("o", "i", "w", 1e-6), {}),
        (_positional, ("o", "i"), {"weight": "w", "epsilon": 1e-6}),
        (_positional, ("o", "i", "w", 1e-6, True), {}),
        (_many_defaults, ("x",), {}),
        (_many_defaults, ("x",), {"quant_dtype": "fp8"}),
        (_keyword_only, ("x",), {}),
        (_keyword_only, ("x",), {"eps": 1.0, "out": "o"}),
        (_positional_only, (1, 2), {}),
        (_positional_only, (1, 2, 9), {}),
        (_single, (1,), {}),
        (_empty, (), {}),
        (_var_positional, (1, 2, 3), {"flag": True}),
    ],
)
def test_canonicalizer_matches_signature_bind(native, args, kwargs):
    """The generated binder must be a drop-in for bind() + apply_defaults()."""

    contract = inspect.signature(native)
    bound = contract.bind(*args, **kwargs)
    bound.apply_defaults()

    canonicalize = plugin._build_canonicalizer(contract)

    assert canonicalize(*args, **kwargs) == (bound.args, bound.kwargs)


@pytest.mark.parametrize(
    ("native", "args", "kwargs"),
    [
        (_positional, ("o",), {}),
        (_positional, ("o", "i", "w", 1e-6), {"unknown": 1}),
        (_keyword_only, (), {}),
        (_positional_only, (1, 2), {"x": 3}),
        (_empty, (1,), {}),
    ],
)
def test_canonicalizer_rejects_what_signature_bind_rejects(native, args, kwargs):
    contract = inspect.signature(native)
    canonicalize = plugin._build_canonicalizer(contract)

    with pytest.raises(TypeError):
        contract.bind(*args, **kwargs)
    with pytest.raises(TypeError):
        canonicalize(*args, **kwargs)


def test_var_signatures_fall_back_to_signature_bind():
    canonicalize = plugin._build_canonicalizer(inspect.signature(_var_positional))

    assert canonicalize.__name__ == "canonicalize"  # the fallback, not generated
    assert plugin._canonicalizer_source(inspect.signature(_var_positional)) is None


def test_a_parameter_named_like_an_injected_default_falls_back():
    """A parameter name that would collide with an injected default is unsafe."""

    namespace: dict = {}
    exec(  # noqa: S102 - generating a colliding signature is the point
        f"def collide({plugin._DEFAULT_PREFIX}x=1): ...", namespace
    )
    contract = inspect.signature(namespace["collide"])

    assert plugin._canonicalizer_source(contract) is None
    assert plugin._build_canonicalizer(contract)(2) == ((2,), {})


def test_opaque_defaults_survive_generation():
    """A default with no parseable repr must still be applied, by identity."""

    canonicalize = plugin._build_canonicalizer(inspect.signature(_many_defaults))
    args, _ = canonicalize("x")

    assert args[2] is _OPAQUE


class _Broken(_Provider):
    """A provider that misbehaves before execution."""

    def __init__(self, name, failure):
        super().__init__(name)
        self.failure = failure

    def select(self, op, args, kwargs):
        self.select_calls += 1
        if isinstance(self.failure, Exception):
            raise self.failure
        return self.failure


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (RuntimeError("select exploded"), "provider-select-error"),
        (42, "invalid-candidate"),
    ],
)
def test_a_misbehaving_provider_does_not_deny_service_to_the_next(
    monkeypatch, failure, reason
):
    broken = _Broken("broken", failure)
    good = _Provider("good", _candidate("good", 100))
    plugin.configure(enable=("broken", "good"), source="test")
    monkeypatch.setattr(
        plugin,
        "_entry_points",
        lambda: (_EntryPoint("broken", broken), _EntryPoint("good", good)),
    )

    assert _route_add([])(2, 3) == 100
    assert broken.select_calls == 1
    assert good.select_calls == 1
    assert plugin.last_decision().provider == "good"
    # The two parameter sets must not collapse into the same assertion: a
    # misbehaving provider is not a declining one, and the record says which.
    assert plugin.explain("test.add", 2, 3).declines["broken"] == reason


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (RuntimeError("select exploded"), "provider-select-error"),
        (42, "invalid-candidate"),
    ],
)
def test_native_fallback_records_the_first_provider_error(monkeypatch, failure, reason):
    broken = _Broken("broken", failure)
    quiet = _Provider("quiet")  # declines
    plugin.configure(enable=("broken", "quiet"), source="test")
    monkeypatch.setattr(
        plugin,
        "_entry_points",
        lambda: (_EntryPoint("broken", broken), _EntryPoint("quiet", quiet)),
    )

    assert _route_add([])(2, 3) == 5
    decision = plugin.last_decision()
    # An error outranks a decline: a decline is normal operation, an error is
    # something someone must fix.
    assert (decision.reason, decision.provider) == (reason, "broken")


def test_every_provider_declining_is_not_reported_as_an_error(monkeypatch):
    first, second = _Provider("first"), _Provider("second")
    plugin.configure(enable=("first", "second"), source="test")
    monkeypatch.setattr(
        plugin,
        "_entry_points",
        lambda: (_EntryPoint("first", first), _EntryPoint("second", second)),
    )

    assert _route_add([])(2, 3) == 5
    assert plugin.last_decision().reason == "provider-declined"


def test_config_source_names_the_layer_that_produced_the_route(monkeypatch):
    provider = _Provider("aklr", _candidate("aklr"))
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )
    add = _route_add([])

    assert add(2, 3) == 5
    assert plugin.last_decision() is None
    assert (
        plugin.explain("test.add", 2, 3).decision.config_source == "default-deny"
    ), "the layer is still named, by the read rather than the record"

    plugin.configure(enable=["aklr"], source="vllm rocm 2026.11")
    assert add(2, 3) == 100
    assert plugin.last_decision().config_source == "configure:vllm rocm 2026.11"

    monkeypatch.setenv("AITER_PLUGINS", "0")
    plugin.reload_config()
    assert add(2, 3) == 5, "the kill switch outranks the framework default"


def test_no_dataclass_field_has_a_default_python_3_11_would_reject():
    """A plain default must be hashable, or `import aiter` fails on 3.11.

    3.11's dataclasses reject any unhashable default; 3.10 rejects only list,
    dict and set by type, and 3.12 accepts a mappingproxy because the type
    gained __hash__. CI runs 3.10 and 3.12 -- precisely the two that accept what
    3.11 refuses -- so no green gate can speak for the Python in between.

    The test asks whether the default can actually be hashed, not whether its
    type declares __hash__. 3.11 checks the declaration, but on 3.12 a
    mappingproxy declares one and still raises when hashed, so checking the
    declaration here would pass on exactly the version CI runs and catch
    nothing. Hashability is the property that reads the same on every version.

    `_RoutedOp.superseded` was exactly this: `MappingProxyType({})` as a plain
    default made `import aiter` raise ValueError on every 3.11 install, with
    setup.py declaring python_requires=">=3.10" and every gate green.
    """

    import dataclasses

    from aiter import plugin as module

    offenders = []
    for name in dir(module):
        candidate = getattr(module, name)
        if not (isinstance(candidate, type) and dataclasses.is_dataclass(candidate)):
            continue
        for item in dataclasses.fields(candidate):
            if item.default is dataclasses.MISSING:
                continue
            try:
                hash(item.default)
            except TypeError:
                offenders.append(f"{candidate.__name__}.{item.name}")

    assert not offenders, (
        "these defaults are unhashable, so 3.11's dataclasses refuse the class "
        f"and `import aiter` fails there: {', '.join(offenders)} -- use "
        "field(default_factory=...)"
    )


def test_a_positional_candidate_still_binds_run_to_run():
    """A new field goes on the end, because providers build this positionally.

    `KernelCandidate` is what every provider constructs, out of tree, with no
    way for AITER to see the call sites. A field inserted before `run` takes
    `run`'s argument, and the provider gets an error about a field it never
    passed. Appending is the only backward-compatible place, and this test is
    what says so to whoever adds the next one.
    """

    candidate = plugin.KernelCandidate(
        "aklr", "kernel-1", "sha256:abc", "experimental", lambda *a, **k: 100
    )

    assert candidate.run(1, 2) == 100, "the fifth positional argument is run"
    assert candidate.qualification == "experimental"
    assert candidate.latency_us is None


def test_a_provider_that_reports_nothing_reports_None(monkeypatch):
    """Not reporting is the default and stays the default.

    Every provider written before this field existed takes this path, and so
    does every provider that simply has no number for the shape in front of it.
    """

    provider = _Provider("aklr", _candidate("aklr"))
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )
    plugin.configure(enable=("aklr",), source="test")
    add = _route_add([])

    assert add(2, 3) == 100
    assert plugin.last_decision().latency_us is None
    assert plugin.explain("test.add", 2, 3).decision.latency_us is None


def test_a_reported_latency_reaches_every_reader(monkeypatch):
    """Recorded and handed back unchanged, through the readers that exist.

    No new API: the number rides the Decision, so whatever already reads a
    Decision reads this too.
    """

    seen = []
    plugin.on_decision(seen.append)
    candidate = plugin.KernelCandidate(
        provider="aklr",
        kernel_id="kernel-1",
        artifact_digest="sha256:abc",
        latency_us=12.4,
        run=lambda *args, **kwargs: 100,
    )
    provider = _Provider("aklr", candidate)
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )
    plugin.configure(enable=("aklr",), source="test")
    add = _route_add([])

    assert add(2, 3) == 100
    assert plugin.last_decision().latency_us == 12.4
    assert [d.latency_us for d in seen] == [12.4]
    assert plugin.explain("test.add", 2, 3).decision.latency_us == 12.4, (
        "explain() is the per-call reader, and the one a future side-by-side "
        "comparison would be built on: the number must be there without run()"
    )


def test_a_native_route_reports_no_latency(monkeypatch):
    """Nobody reports for native, so there is nothing to report."""

    _enabled_but_unable(monkeypatch)
    add = _route_add([])

    assert add(2, 3) == 5
    assert plugin.last_decision().route == "native"
    assert plugin.last_decision().latency_us is None


@pytest.mark.parametrize("bad", [0, -1.0, float("inf"), float("nan")])
def test_a_latency_that_cannot_mean_anything_is_refused(bad):
    """There is one way to say "I do not know", and it is not a number.

    Zero, negative, inf and nan each look like data and carry none. A provider
    without a number omits the field; anything else would be recorded, handed
    back, and eventually compared against a real one.
    """

    with pytest.raises(ValueError, match="latency_us"):
        plugin.KernelCandidate(
            provider="aklr",
            kernel_id="kernel-1",
            artifact_digest="sha256:abc",
            latency_us=bad,
            run=lambda *args, **kwargs: None,
        )


def test_a_bare_latency_does_not_influence_routing(monkeypatch):
    """A number on its own is not a comparison, and does not decide anything.

    Selection reads a *comparison*: a latency together with the AITER baseline
    it was measured against, and the conditions. Without those, a provider
    could win by reporting a small number -- and the enable list, the one place
    that names an owner for the decision, would stop deciding. So a bare
    `latency_us` is recorded, handed back, and ignored for routing, which is
    what this asserts: 99999us is selected over 1.0us because the enable list
    says so and neither report is comparable.
    """

    def candidate_at(name, latency, result):
        return plugin.KernelCandidate(
            provider=name,
            kernel_id=f"kernel-{name}",
            artifact_digest="sha256:abc",
            latency_us=latency,
            run=lambda *args, **kwargs: result,
        )

    slow = _Provider("slowpoke", candidate_at("slowpoke", 99999.0, 1))
    fast = _Provider("speedy", candidate_at("speedy", 1.0, 2))
    monkeypatch.setattr(
        plugin,
        "_entry_points",
        lambda: (_EntryPoint("speedy", fast), _EntryPoint("slowpoke", slow)),
    )
    plugin.configure(enable=("slowpoke", "speedy"), source="test")
    add = _route_add([])

    assert add(2, 3) == 1, "the enable list decides; neither report is comparable"
    assert plugin.last_decision().provider == "slowpoke"
    assert plugin.last_decision().latency_us == 99999.0


class _Workspace(NamedTuple):
    """Shaped like `MlaV4NmPsWorkspace`: a handle the caller owns and passes in."""

    o_acc: object
    lse_acc: object
    desc: object


def test_a_caller_owned_workspace_reaches_the_provider_unchanged(monkeypatch):
    """A contract can carry a workspace, and this is what that has to mean.

    #7240 says a caller-owned handle is supported. Until an op with one was
    routed that was an assertion nobody had executed, and the question it hides
    is concrete: dispatch canonicalizes arguments through generated code, so a
    `NamedTuple` could plausibly arrive rebuilt, flattened into its fields, or
    copied. Any of those breaks the ownership the pattern exists for -- the
    provider would be writing into scratch the caller cannot read back.

    It arrives as the same object. `is`, not `==`, is the whole assertion.
    """

    seen = {}

    @plugin.route(op="test.with_workspace", version=1)
    def with_workspace(query, keys, workspace, out=None, return_lse=False):
        return "native"

    class Serving:
        name = "wsprov"
        api_versions: ClassVar[set] = {plugin.API_VERSION}
        op_versions: ClassVar[dict] = {"test.with_workspace": {1}}

        def select(self, op, args, kwargs):
            seen["select"] = args

            def run(*call_args, **call_kwargs):
                seen["run"] = call_args
                return "provider"

            return plugin.KernelCandidate(
                provider="wsprov",
                kernel_id="ws-1",
                artifact_digest="sha256:abc",
                run=run,
            )

    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("wsprov", Serving()),)
    )
    plugin.configure(enable=("wsprov",), source="test")

    workspace = _Workspace("o_acc", "lse_acc", "desc")
    assert with_workspace("Q", "K", workspace, out="OUT", return_lse=True) == "provider"

    assert seen["select"][2] is workspace, (
        "select() received a different object than the caller passed; a "
        "caller-owned workspace that is rebuilt on the way in is not caller-owned"
    )
    assert seen["run"][2] is workspace, "run() received a rebuilt workspace"
    assert seen["select"][2]._fields == ("o_acc", "lse_acc", "desc"), (
        "the workspace was flattened or coerced; a provider indexing it by "
        "field would break"
    )
    assert seen["select"][3:] == ("OUT", True), (
        "defaults past the workspace stopped being canonicalized into "
        "positional arguments"
    )


def test_a_contract_that_returns_nothing_still_routes(monkeypatch):
    """Some ops deliver through mutation and return None. Dispatch must not
    read that as failure.

    `fused_qk_norm_rope_cache_quant_shuffle` is the first routed contract shaped
    this way: it writes q, k and the KV cache in place and returns nothing. A
    dispatch that treated a falsy return as "the provider declined" would fall
    back to native after the provider had already written -- running the work
    twice, the second time over the first one's output.

    Nothing in dispatch inspects the return value, and this is the test that
    says so rather than leaving it to be rediscovered.
    """

    native_calls = []

    @plugin.route(op="test.in_place", version=1)
    def in_place(destination, source) -> None:
        native_calls.append("native")

    provider_calls = []

    class Serving:
        name = "mutprov"
        api_versions: ClassVar[set] = {plugin.API_VERSION}
        op_versions: ClassVar[dict] = {"test.in_place": {1}}

        def select(self, op, args, kwargs):
            def run(destination, source):
                provider_calls.append("provider")
                destination.append(source)  # the whole result, in place

            return plugin.KernelCandidate(
                provider="mutprov",
                kernel_id="k",
                artifact_digest="sha256:abc",
                run=run,
            )

    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("mutprov", Serving()),)
    )
    plugin.configure(enable=("mutprov",), source="test")

    destination = []
    assert in_place(destination, "written") is None
    assert destination == ["written"], "the provider's in-place write was lost"
    assert provider_calls == ["provider"]
    assert native_calls == [], (
        "a None return was treated as a decline and the op ran natively as "
        "well -- the work would be done twice, the second over the first's "
        "output"
    )
    assert plugin.last_decision().route == "provider"


def test_routing_one_op_name_twice_is_an_error():
    _route_add([])
    with pytest.raises(ValueError, match="already routed"):
        _route_add([])


def test_status_reports_the_stack_and_what_is_routable(monkeypatch):
    provider = _Provider("aklr", _candidate("aklr"))
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )
    _route_add([])
    plugin.configure(enable=["aklr"], source="vllm 2026.11")

    status = plugin.status()

    assert status["config_source"] == "configure:vllm 2026.11"
    assert status["enabled"] == ("aklr",)
    assert status["routed_ops"]["test.add"] == {
        "version": 1,
        "eligible": ("aklr",),
        "ineligible": {},
    }
    assert status["providers"][0]["name"] == "aklr"


def test_status_reports_op_versions_declared_as_a_bare_name_set(monkeypatch):
    # op_versions may be Collection[str] rather than Mapping[str, Collection[int]]
    # -- a provider with nothing to say about versions, per the KernelProvider
    # protocol. _described() must not assume .items() exists.
    provider = _Provider("aklr")
    provider.op_versions = {"test.add"}
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )

    status = plugin.status()

    assert status["providers"][0]["op_versions"] == ["test.add"]


def test_explain_answers_without_executing(monkeypatch):
    provider = _Provider("aklr", _candidate("aklr"))
    plugin.configure(enable=("aklr",), source="test")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )
    native_calls = []
    _route_add(native_calls)

    explanation = plugin.explain("test.add", 2, 3)

    assert explanation.decision.route == "provider"
    assert explanation.decision.provider == "aklr"
    assert native_calls == [], "explain() must not run anything"
    assert plugin.last_decision() is None, "a dry run is not a decision"
    assert plugin.decision_counts() == {}


def test_explain_names_why_each_provider_declined(monkeypatch):
    broken = _Broken("broken", RuntimeError("boom"))
    quiet = _Provider("quiet")
    plugin.configure(enable=("broken", "quiet"), source="test")
    monkeypatch.setattr(
        plugin,
        "_entry_points",
        lambda: (_EntryPoint("broken", broken), _EntryPoint("quiet", quiet)),
    )
    _route_add([])

    explanation = plugin.explain("test.add", 2, 3)

    assert explanation.decision.route == "native"
    assert explanation.decision.reason == "provider-select-error"
    assert dict(explanation.declines) == {
        "broken": "provider-select-error",
        "quiet": "declined",
    }


def test_explain_rejects_an_unrouted_op():
    with pytest.raises(KeyError):
        plugin.explain("nobody.routes.this")


def test_decision_counts_include_native_routes(monkeypatch):
    _enabled_but_unable(monkeypatch)
    add = _route_add([])

    add(2, 3)
    add(4, 5)

    assert plugin.decision_counts() == {
        ("test.add", "native", "provider-op-unsupported", None): 2
    }


def test_on_decision_is_called_inline_for_every_route(monkeypatch):
    seen = []
    plugin.on_decision(seen.append)
    _enabled_but_unable(monkeypatch)
    add = _route_add([])

    add(2, 3)

    assert [decision.reason for decision in seen] == ["provider-op-unsupported"]


def test_a_broken_callback_is_swallowed_logged_once_and_counted(monkeypatch):
    warnings = []
    monkeypatch.setattr(plugin.logger, "warning", lambda *args: warnings.append(args))

    def broken(decision):
        raise RuntimeError("telemetry is broken")

    plugin.on_decision(broken)
    _enabled_but_unable(monkeypatch)
    add = _route_add([])

    assert add(2, 3) == 5, "a telemetry bug must never break a kernel launch"
    assert add(4, 5) == 9

    assert len(warnings) == 1, "logged once per callback, not once per call"
    assert plugin.status()["decision_callback_errors"] == 2


def test_route_changes_are_logged_once_per_generation(monkeypatch):
    infos = []
    monkeypatch.setattr(
        plugin.logger, "info", lambda fmt, *rest: infos.append(fmt % rest)
    )
    provider = _Provider("aklr", _candidate("aklr"))
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )
    add = _route_add([])

    add(2, 3)
    add(2, 3)
    assert infos == [], "the first generation has nothing to compare against"

    plugin.configure(enable=("aklr",), source="test")
    plugin.reload_config()
    add(2, 3)
    add(2, 3)

    assert len(infos) == 1, "one line per generation, not per call"
    assert "test.add" in infos[0]
    assert "('native', None, None) -> ('provider', 'aklr', 'kernel-1')" in infos[0], (
        "the moment a framework takes an op over is the one route change an "
        "operator most needs in the log, so it must not read as a first baseline"
    )


def _provider_at(api_version: int, name: str = "aklr"):
    provider = _Provider(name, _candidate(name))
    provider.api_versions = {api_version}
    return provider


def test_a_superseded_api_version_still_loads_and_names_its_removal(monkeypatch):
    warnings = []
    monkeypatch.setattr(
        plugin.logger, "warning", lambda fmt, *rest: warnings.append(fmt % rest)
    )
    monkeypatch.setattr(
        plugin, "SUPERSEDED_API_VERSIONS", {plugin.API_VERSION - 1: "aiter 0.5"}
    )
    provider = _provider_at(plugin.API_VERSION - 1)
    plugin.configure(enable=("aklr",), source="test")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )
    add = _route_add([])

    assert add(2, 3) == 100, "inside the window it serves"
    assert len(warnings) == 1
    assert "aiter 0.5" in warnings[0], "the warning must name the removal release"

    add(4, 5)
    assert len(warnings) == 1, "warned once per provider, not once per call"


def test_an_api_version_outside_the_window_is_skipped(monkeypatch):
    monkeypatch.setattr(plugin, "SUPERSEDED_API_VERSIONS", {})
    provider = _provider_at(plugin.API_VERSION - 1)
    plugin.configure(enable=("aklr",), source="test")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )

    assert _route_add([])(2, 3) == 5
    assert plugin.status()["skipped_providers"][0]["entry_point"] == "aklr"


def test_a_superseded_op_version_is_routable_while_the_contract_accepts_it(monkeypatch):
    warnings = []
    monkeypatch.setattr(
        plugin.logger, "warning", lambda fmt, *rest: warnings.append(fmt % rest)
    )
    provider = _Provider("aklr", _candidate("aklr"))
    provider.op_versions = {"test.add": {1}}  # still on the old contract
    plugin.configure(enable=("aklr",), source="test")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )

    @plugin.route(op="test.add", version=2, supersedes={1: "aiter 0.6"})
    def add(left: int, right: int = 1) -> int:
        return left + right

    assert add(2, 3) == 100
    assert len(warnings) == 1
    assert "aiter 0.6" in warnings[0]
    # The Decision names the contract that was routed, which is the new one.
    assert plugin.last_decision().op == plugin.Op("test.add", 2)


def test_an_op_version_the_contract_does_not_accept_stays_native(monkeypatch):
    provider = _Provider("aklr", _candidate("aklr"))
    provider.op_versions = {"test.add": {1}}
    plugin.configure(enable=("aklr",), source="test")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )

    @plugin.route(op="test.add", version=2)
    def add(left: int, right: int = 1) -> int:
        return left + right

    assert add(2, 3) == 5
    # "no-provider" means no *eligible* provider, which is literally true here.
    # It does not distinguish "nothing installed" from "installed and enabled but
    # on an op version this contract no longer accepts" -- a distinction the
    # window makes newly common. Not invented here: the design enumerates no
    # reason for it.
    assert plugin.last_decision().reason == "provider-op-unsupported"


def test_a_contract_cannot_supersede_its_own_version():
    with pytest.raises(ValueError, match="own version"):
        plugin.route(op="test.add", version=2, supersedes={2: "aiter 0.6"})


def test_status_lists_what_is_deprecated_and_when_it_goes(monkeypatch):
    monkeypatch.setattr(
        plugin, "SUPERSEDED_API_VERSIONS", {plugin.API_VERSION - 1: "aiter 0.5"}
    )
    provider = _provider_at(plugin.API_VERSION - 1)
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )

    @plugin.route(op="test.add", version=2, supersedes={1: "aiter 0.6"})
    def add(left: int, right: int = 1) -> int:
        return left + right

    # AITER's own routed ops now declare superseded op versions of their own, so
    # select the two subjects this test creates rather than asserting that the
    # whole registry holds nothing else.
    owned = ("test.add", "aklr")
    assert tuple(
        entry for entry in plugin.status()["deprecations"] if entry["subject"] in owned
    ) == (
        {
            "kind": "op-version",
            "subject": "test.add",
            "version": 1,
            "removed_in": "aiter 0.6",
        },
        {
            "kind": "provider-api",
            "subject": "aklr",
            "version": plugin.API_VERSION - 1,
            "removed_in": "aiter 0.5",
        },
    )


def test_a_provider_supporting_several_api_versions_is_served_on_the_newest():
    """One release covering several AITER versions is the point of the set."""

    provider = _Provider("aklr", _candidate("aklr"))
    provider.api_versions = {plugin.API_VERSION - 1, plugin.API_VERSION}

    assert plugin._declared_api_versions(provider, "aklr") == frozenset(
        {plugin.API_VERSION - 1, plugin.API_VERSION}
    )


def test_the_single_api_version_spelling_still_works_and_says_so(monkeypatch):
    warnings = []
    monkeypatch.setattr(
        plugin.logger, "warning", lambda fmt, *rest: warnings.append(fmt % rest)
    )
    legacy = _Provider("aklr", _candidate("aklr"))
    del legacy.api_versions
    legacy.api_version = plugin.API_VERSION
    plugin.configure(enable=("aklr",), source="test")
    monkeypatch.setattr(plugin, "_entry_points", lambda: (_EntryPoint("aklr", legacy),))

    assert _route_add([])(2, 3) == 100, "the old spelling must keep working"
    assert len(warnings) == 1
    assert "declare api_versions instead" in warnings[0]


def test_two_providers_cannot_answer_to_one_name(monkeypatch):
    """A name is an identity: enable, force and every Decision address it."""

    first = _Provider("aklr", _candidate("aklr", 100))
    second = _Provider("aklr", _candidate("aklr", 200))
    plugin.configure(enable=("aklr",), source="test")
    monkeypatch.setattr(
        plugin,
        "_entry_points",
        lambda: (_EntryPoint("a-entry", first), _EntryPoint("b-entry", second)),
    )

    assert _route_add([])(2, 3) == 100, "the first entry point keeps the name"
    assert second.select_calls == 0
    # Skipped, never raised: a bad install must not break ``import aiter``.
    skipped = {
        e["entry_point"]: e["reason"] for e in plugin.status()["skipped_providers"]
    }
    assert "already used by entry point 'a-entry'" in skipped["b-entry"]


def test_a_var_signature_warns_that_it_pays_the_generic_binder(monkeypatch):
    messages = []
    monkeypatch.setattr(
        plugin.logger, "info", lambda fmt, *rest: messages.append(fmt % rest)
    )

    @plugin.route(op="test.varargs", version=1)
    def anything(*args, **kwargs):
        return "native"

    assert len(messages) == 1
    assert "Signature.bind on every call" in messages[0]


def test_a_candidate_without_evidence_can_still_serve(monkeypatch):
    """The interface says AITER *may* record a qualification, not that one exists."""

    bare = plugin.KernelCandidate(
        provider="aklr",
        kernel_id="k1",
        artifact_digest="sha256:abc",
        run=lambda left, right: 100,
    )
    provider = _Provider("aklr", bare)
    plugin.configure(enable=("aklr",), source="test")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )

    assert _route_add([])(2, 3) == 100
    assert plugin.last_decision().qualification is None


def test_the_newest_acceptable_op_version_is_matched(monkeypatch):
    """Same rule as the API version handshake, which takes max(usable)."""

    warnings = []
    monkeypatch.setattr(
        plugin.logger, "warning", lambda fmt, *rest: warnings.append(fmt % rest)
    )
    provider = _Provider("aklr", _candidate("aklr"))
    provider.op_versions = {"test.add": {1, 2}}
    plugin.configure(enable=("aklr",), source="test")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )

    # Written oldest-first on purpose: the answer must not depend on this order.
    @plugin.route(op="test.add", version=3, supersedes={1: "aiter 0.5", 2: "aiter 0.6"})
    def add(left: int, right: int = 1) -> int:
        return left + right

    assert add(2, 3) == 100
    assert "op version 2" in warnings[0], "the newest acceptable version serves"
    assert "aiter 0.6" in warnings[0], "and its own removal release is named"


def test_explain_names_the_provider_it_blames(monkeypatch):
    """explain() claims to return the Decision the call would produce."""

    broken = _Broken("broken", RuntimeError("boom"))
    plugin.configure(enable=("broken",), source="test")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("broken", broken),)
    )
    add = _route_add([])

    predicted = plugin.explain("test.add", 2, 3).decision
    add(2, 3)
    actual = plugin.last_decision()

    assert (predicted.reason, predicted.provider) == (actual.reason, actual.provider)


def test_explain_reports_no_decision_under_the_kill_switch(monkeypatch):
    monkeypatch.setenv("AITER_PLUGINS", "0")
    _route_add([])

    # Dispatch records nothing there, so there is no would-be Decision either.
    assert plugin.explain("test.add", 2, 3).decision is None


def test_explain_does_not_spend_the_one_shot_deprecation_warning(monkeypatch):
    warnings = []
    monkeypatch.setattr(
        plugin.logger, "warning", lambda fmt, *rest: warnings.append(fmt % rest)
    )
    provider = _Provider("aklr", _candidate("aklr"))
    provider.op_versions = {"test.add": {1}}
    plugin.configure(enable=("aklr",), source="test")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )

    @plugin.route(op="test.add", version=2, supersedes={1: "aiter 0.6"})
    def add(left: int, right: int = 1) -> int:
        return left + right

    plugin.explain("test.add", 2, 3)
    assert warnings == [], "a dry run must not consume the warning"

    add(2, 3)
    assert len(warnings) == 1, "real traffic still gets told"


def test_status_survives_a_provider_that_stops_answering(monkeypatch):
    """status() is where an operator goes to find out why routing stopped."""

    class Rotting:
        broken = False
        name = "aklr"
        api_versions: ClassVar[set] = {plugin.API_VERSION}

        @property
        def op_versions(self):
            if Rotting.broken:
                raise RuntimeError("backend went away")
            return {"test.add": {1}}

        def select(self, op, args, kwargs):
            return _candidate("aklr")

    provider = Rotting()
    plugin.configure(enable=("aklr",), source="test")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )
    add = _route_add([])
    assert add(2, 3) == 100

    Rotting.broken = True
    try:
        # Eligibility is cached per (op, generation), so a provider that rots
        # mid-generation keeps serving until the config changes -- the hot path
        # does not re-interrogate it.
        assert add(2, 3) == 100

        # status() does interrogate it, and must survive the answer.
        entry = plugin.status()["providers"][0]
        assert entry["name"] == "aklr"
        assert "unavailable" in entry["op_versions"]
        assert "backend went away" in entry["op_versions"]
    finally:
        Rotting.broken = False


def test_an_enabled_provider_that_cannot_serve_is_told_apart_from_none(monkeypatch):
    """Both used to answer ``no-provider`` with no declines, which made the

    commonest misconfiguration -- a provider built against another contract
    version -- look exactly like nothing being installed.
    """

    provider = _Provider("aklr", _candidate("aklr"))
    provider.op_versions = {"test.add": {7}}
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )
    plugin.configure(enable=("aklr",), source="test")
    add = _route_add([])

    assert add(2, 3) == 5
    assert plugin.last_decision().reason == "provider-op-unsupported"
    explained = plugin.explain("test.add", 2, 3)
    assert explained.declines == {"aklr": "serves test.add version 7, not 1"}
    assert provider.select_calls == 0, "ineligible providers are never asked"

    plugin.configure(enable=(), source="test")
    assert add(2, 3) == 5
    assert plugin.last_decision() is None, (
        "turning routing off must not leave the provider route readable behind "
        "it; a stale answer is worse than none"
    )
    explained = plugin.explain("test.add", 2, 3)
    assert explained.decision.reason == "provider-not-enabled"
    assert explained.declines == {}


def test_nothing_enabled_is_the_same_state_to_a_caller_as_the_kill_switch(
    monkeypatch,
):
    """The two ways of saying "no provider can serve" must behave alike.

    Dispatch treats them as one branch for cost, so everything observable has to
    agree too: no record, no callback, no discovery, and the native result. What
    differs is only what a read reports -- the kill switch says the feature is
    off, an empty enable list says nothing was turned on -- and ``explain()``
    still answers in both.
    """

    discovery_calls = 0

    def entry_points():
        nonlocal discovery_calls
        discovery_calls += 1
        return (_EntryPoint("aklr", _Provider("aklr", _candidate("aklr"))),)

    monkeypatch.setattr(plugin, "_entry_points", entry_points)
    seen = []
    plugin.on_decision(seen.append)
    native_calls = []
    add = _route_add(native_calls)

    # Enabled first, so there is a provider decision on record to go stale.
    plugin.configure(enable=("aklr",), source="test")
    assert add(2, 3) == 100
    assert plugin.last_decision().route == "provider"

    for turn_off in (
        lambda: plugin.configure(enable=(), source="test"),
        lambda: (
            monkeypatch.setenv("AITER_PLUGINS", "0"),
            plugin.configure(enable=("aklr",), source="test"),
            plugin.reload_config(),
        ),
    ):
        seen.clear()
        before = discovery_calls
        turn_off()

        assert add(2, 3) == 5, "the native path still runs, and still returns"
        assert plugin.last_decision() is None, "the provider route must not linger"
        assert seen == [], "a call that cannot be routed produces no decision"
        assert discovery_calls == before, "and never asks who is installed"

    monkeypatch.delenv("AITER_PLUGINS")
    plugin.reload_config()
    assert (
        plugin.explain("test.add", 2, 3).decision.route == "provider"
    ), "none of this is one-way: the read is right again the moment it can be"


def test_a_name_enabled_without_an_installed_provider_says_so(monkeypatch):
    monkeypatch.setattr(plugin, "_entry_points", lambda: ())
    plugin.configure(enable=("ghost",), source="test")
    add = _route_add([])

    assert add(2, 3) == 5
    assert plugin.last_decision().reason == "no-provider"
    assert plugin.explain("test.add", 2, 3).declines == {
        "ghost": "enabled but not installed"
    }


def test_the_environment_cannot_enable_a_provider(monkeypatch):
    """The asymmetry this interface rests on: the environment only subtracts.

    Enablement names an owner, so it has one mechanism that records one. If
    AITER_PLUGIN_ENABLE is ever read again, this is what catches it -- without
    it the claim lives only in a commit message.
    """

    provider = _Provider("aklr", _candidate("aklr"))
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )
    for name in ("AITER_PLUGIN_ENABLE", "AITER_PLUGIN_FORCE", "AITER_PLUGIN_DISABLE"):
        monkeypatch.setenv(name, "aklr")
    add = _route_add([])

    assert add(2, 3) == 5, "a provider the environment named must not serve"
    assert plugin.last_decision() is None
    decision = plugin.explain("test.add", 2, 3).decision
    assert decision.route == "native"
    assert decision.config_source == "default-deny"
    assert provider.select_calls == 0


def test_the_environment_can_still_stop_an_enabled_provider(monkeypatch):
    """The other half: what configure() turned on, the operator can turn off."""

    provider = _Provider("aklr", _candidate("aklr"))
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )
    plugin.configure(enable=("aklr",), source="test")
    add = _route_add([])
    assert add(2, 3) == 100, "serving, so the next assertion means something"

    monkeypatch.setenv("AITER_PLUGINS", "0")
    plugin.reload_config()

    assert add(2, 3) == 5, "the kill switch outranks the framework default"


def _route_fill(version: int, supersedes: dict[int, str] | None = None):
    """An op whose v2 contract is functional and whose v1 contract wrote out.

    This is the shape ``rmsnorm`` took when its mount point moved: v1 filled a
    caller-supplied buffer and returned nothing, v2 allocates and returns. Both
    contracts take a mutable sequence first, which is what makes confusing them
    silent -- as it is for the real op, where both are tensors.
    """

    extra = {"supersedes": supersedes} if supersedes else {}

    @plugin.route(op="demo.fill", version=version, **extra)
    def fill(values: list[int], scale: int = 1) -> list[int]:
        return [value * scale for value in values]

    return fill


def _writes_into_its_first_argument(name: str) -> _Provider:
    """A kernel written for the v1 write-out contract: first argument is the output."""

    def run(out, values, **kwargs):
        out[:] = [-1] * len(out)  # whatever it computes, it writes it here

    provider = _Provider(name)
    provider.op_versions = {"demo.fill": {1}}
    provider.selected = plugin.KernelCandidate(
        provider=name, kernel_id="writes-out", artifact_digest="sha256:0", run=run
    )
    return provider


def test_a_kernel_built_for_the_superseded_write_out_shape_is_never_asked(monkeypatch):
    """The risk ``rmsnorm``'s v1 -> v2 bump exists to prevent, as a test.

    A kernel written against the write-out contract treats its first argument
    as the output buffer. Handed a functional call it would write the caller's
    input instead, and silently: the argument counts line up, both arguments
    are the same kind of object, and the signature check -- which only asks
    whether the call binds -- passes. Only the version number separates them,
    and only because v1 was deliberately left out of ``supersedes``.
    """

    provider = _writes_into_its_first_argument("legacy")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("legacy", provider),)
    )
    plugin.configure(enable=("legacy",), source="test")
    fill = _route_fill(version=2)
    caller_input = [3, 4]

    assert fill(caller_input, 2) == [6, 8], "the native functional contract served it"
    assert caller_input == [3, 4], "the caller's input is untouched"
    assert provider.select_calls == 0, "a v1 kernel must not be offered a v2 call"
    assert plugin.last_decision().reason == "provider-op-unsupported"


def test_accepting_the_superseded_version_is_what_would_let_it_corrupt(monkeypatch):
    """The counterfactual, so the protection is visibly the omission.

    Nothing about the provider changes here. Adding v1 to ``supersedes`` is the
    whole difference, and it is enough to let a v1 kernel write the caller's
    input. That is why the real bump left it out, and why this test asserts the
    damage rather than describing it.
    """

    warnings = []
    monkeypatch.setattr(
        plugin.logger, "warning", lambda fmt, *rest: warnings.append(fmt % rest)
    )
    provider = _writes_into_its_first_argument("legacy")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("legacy", provider),)
    )
    plugin.configure(enable=("legacy",), source="test")
    fill = _route_fill(version=2, supersedes={1: "a later aiter release"})
    caller_input = [3, 4]

    fill(caller_input, 2)

    assert provider.select_calls == 1
    assert plugin.last_decision().provider == "legacy"
    assert caller_input == [-1, -1], "the v1 kernel wrote the caller's input"
    assert (
        len(warnings) == 1 and "a later aiter release" in warnings[0]
    ), "accepting a superseded version must say so, naming its removal"


def test_the_first_provider_to_fail_is_the_one_named(monkeypatch):
    """Which failure gets reported is a rule, so it needs a test.

    Both dispatch and explain keep the first error and let later ones pass:
    the provider that broke first is the one an operator can act on, and a
    later failure saying the same thing adds nothing. Nothing pinned that --
    reversing it to keep the last error left the suite green.
    """

    class Breaks(_Provider):
        def select(self, op, args, kwargs):
            self.select_calls += 1
            raise RuntimeError(f"{self.name} is broken")

    first, second = Breaks("aaa"), Breaks("bbb")
    monkeypatch.setattr(
        plugin,
        "_entry_points",
        lambda: (_EntryPoint("a", first), _EntryPoint("b", second)),
    )
    plugin.configure(enable=("aaa", "bbb"), source="test")
    add = _route_add([])

    assert add(2, 3) == 5
    assert (first.select_calls, second.select_calls) == (
        1,
        1,
    ), "a broken provider must not deny the next one its turn"
    assert plugin.last_decision().provider == "aaa"
    assert (
        plugin.explain("test.add", 2, 3).decision.provider == "aaa"
    ), "explain must name the same provider dispatch did"


def test_resetting_for_tests_keeps_the_ops_routed_by_importing_aiter(monkeypatch):
    """Those belong to the process, not to whichever test ran first."""

    monkeypatch.setattr(plugin, "_imported_routes", None)
    production = plugin._RoutedOp(
        plugin.Op("production.op", 1),
        inspect.signature(lambda x: x),
        lambda *a, **k: ((), {}),
        {},
    )
    plugin._routed_ops["production.op"] = production

    plugin._reset_for_testing()  # first call captures the import-time set
    assert "production.op" in plugin._routed_ops

    _route_add([])
    assert "test.add" in plugin._routed_ops

    plugin._reset_for_testing()
    assert "production.op" in plugin._routed_ops, "import-time routes survive"
    assert "test.add" not in plugin._routed_ops, "test routes do not"


def test_an_op_whose_contract_never_moved_says_nothing_about_versions(monkeypatch):
    """The number should appear where it carries information, not everywhere."""

    provider = _Provider("aklr", _candidate("aklr"))
    plugin.configure(enable=("aklr",), source="test")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )

    @plugin.route(op="test.add")  # no version=
    def add(left: int, right: int = 1) -> int:
        return left + right

    assert add(2, 3) == 100
    assert plugin.last_decision().op == plugin.Op("test.add", 1)


def test_a_provider_may_name_ops_without_versions(monkeypatch):
    """Naming an op means the current contract, which most providers mean."""

    provider = _Provider("aklr", _candidate("aklr"))
    provider.op_versions = {"test.add"}  # a set of names, not a mapping
    plugin.configure(enable=("aklr",), source="test")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )

    assert _route_add([])(2, 3) == 100
    assert plugin.last_decision().provider == "aklr"


def test_naming_an_op_does_not_claim_the_ops_it_did_not_name(monkeypatch):
    provider = _Provider("aklr", _candidate("aklr"))
    provider.op_versions = {"something.else"}
    plugin.configure(enable=("aklr",), source="test")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )

    assert _route_add([])(2, 3) == 5
    assert provider.select_calls == 0


def test_a_kernel_that_cannot_take_the_contract_is_refused(monkeypatch):
    """The failure this prevents is silent, which is why it is worth a check.

    Argument counts line up by accident often enough: a kernel written for a
    write-out contract, handed a functional one, treats the input tensor as its
    output buffer and corrupts it without raising.
    """

    warnings = []
    monkeypatch.setattr(
        plugin.logger, "warning", lambda fmt, *rest: warnings.append(fmt % rest)
    )

    def wrong_shape(out, left, right, extra):  # four parameters, wrong contract
        out.append(left)

    provider = _Provider(
        "aklr",
        plugin.KernelCandidate(
            provider="aklr",
            kernel_id="mismatched",
            artifact_digest="sha256:abc",
            run=wrong_shape,
        ),
    )
    plugin.configure(enable=("aklr",), source="test")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )
    native_calls = []

    assert _route_add(native_calls)(2, 3) == 5, "it falls back rather than running"
    assert native_calls == [(2, 3)]
    assert plugin.last_decision().reason == "contract-mismatch"
    assert plugin.last_decision().provider == "aklr"
    assert "does not take this contract" in warnings[0]


def test_a_forwarding_kernel_is_accepted(monkeypatch):
    """``*args, **kwargs`` genuinely accepts the call, so it must pass."""

    provider = _Provider(
        "aklr",
        plugin.KernelCandidate(
            provider="aklr",
            kernel_id="forwarder",
            artifact_digest="sha256:abc",
            run=lambda *args, **kwargs: 100,
        ),
    )
    plugin.configure(enable=("aklr",), source="test")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )

    assert _route_add([])(2, 3) == 100


def test_the_kill_switch_hides_a_decision_taken_before_it(monkeypatch):
    """Not just "this call decided nothing" -- nothing is being decided."""

    provider = _Provider("aklr", _candidate("aklr"))
    plugin.configure(enable=("aklr",), source="test")
    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("aklr", provider),)
    )
    add = _route_add([])

    assert add(2, 3) == 100
    assert plugin.last_decision().provider == "aklr"

    # Turned off without calling anything afterwards: the record is still
    # there, and it now describes a world that does not hold.
    monkeypatch.setenv("AITER_PLUGINS", "0")
    plugin.reload_config()

    assert plugin.last_decision() is None

    monkeypatch.delenv("AITER_PLUGINS")
    plugin.reload_config()
    assert plugin.last_decision().provider == "aklr", "and it was not destroyed"


# ---------------------------------------------------------------------------
# Measured selection (RFC #7240 Change 1)
#
# Eligibility is still the enable list. What a report can do is decide which of
# the already-enabled providers serves a call -- and only a report carrying all
# four comparison fields, because a latency without a baseline says a kernel
# took some microseconds and leaves open what it beat.
# ---------------------------------------------------------------------------


def _measured(provider: str, result: int, latency: float, baseline: float):
    """A candidate whose report is complete enough to be compared."""

    return plugin.KernelCandidate(
        provider=provider,
        kernel_id=f"{provider}-kernel",
        artifact_digest="sha256:abc",
        run=lambda *args, **kwargs: result,
        latency_us=latency,
        baseline_us=baseline,
        baseline_path="aiter tuned row",
        measured_under={"mode": "graph replay", "rounds": 3},
        measurement_ref="benchmarks/run.py",
    )


def _enable(monkeypatch, *providers, exclude=()):
    plugin.configure(
        enable=tuple(p.name for p in providers), source="test", exclude=exclude
    )
    monkeypatch.setattr(
        plugin,
        "_entry_points",
        lambda: tuple(_EntryPoint(f"{p.name}-entry", p) for p in providers),
    )


def test_a_faster_report_outranks_enable_order(monkeypatch):
    first = _Provider("first", _measured("first", 1, latency=9.0, baseline=10.0))
    second = _Provider("second", _measured("second", 2, latency=4.0, baseline=10.0))
    _enable(monkeypatch, first, second)

    assert _route_add([])(2, 3) == 2
    decision = plugin.last_decision()
    assert (decision.route, decision.provider) == ("provider", "second")
    assert decision.reason == plugin.PROVIDER_FASTER
    assert decision.baseline_us == 10.0
    assert "4.0us" in decision.selected_over


def test_a_report_that_does_not_beat_its_own_baseline_does_not_compete(monkeypatch):
    """Faster than nothing is not a reason to route; the claim is the baseline."""

    slower = _Provider("slower", _measured("slower", 1, latency=12.0, baseline=10.0))
    plain = _Provider("plain", _candidate("plain", 2))
    _enable(monkeypatch, slower, plain)

    # The one that reported losing drops out; the one that reported nothing is
    # still selectable, because nobody measured it either way.
    assert _route_add([])(2, 3) == 2
    assert plugin.last_decision().provider == "plain"
    assert plugin.last_decision().reason == "selected"


def test_an_incomplete_report_falls_back_to_enable_order(monkeypatch):
    """A latency without a baseline is not a comparison, and is not treated as one."""

    partial = plugin.KernelCandidate(
        provider="partial",
        kernel_id="k",
        artifact_digest="sha256:abc",
        run=lambda *args, **kwargs: 1,
        latency_us=1.0,  # no baseline_us, no conditions, no reference
    )
    first = _Provider("partial", partial)
    second = _Provider("second", _measured("second", 2, latency=4.0, baseline=10.0))
    _enable(monkeypatch, first, second)

    # The complete report wins -- not because the other is slower, which nobody
    # measured, but because it is the only offer carrying a comparison.
    assert _route_add([])(2, 3) == 2
    assert plugin.last_decision().reason == plugin.PROVIDER_FASTER


def test_a_single_provider_is_asked_once_and_never_compared(monkeypatch):
    """The shape of every deployment so far: one provider, unchanged behaviour."""

    only = _Provider("only", _measured("only", 7, latency=4.0, baseline=10.0))
    _enable(monkeypatch, only)

    assert _route_add([])(2, 3) == 7
    # Asked once: a lone provider has nothing to be compared against, so there
    # is no second select() to pay for.
    assert only.select_calls == 1
    # It is still selected on its own report, which is what it reported for.
    assert plugin.last_decision().reason == plugin.PROVIDER_FASTER


def test_explain_reports_the_route_dispatch_would_take(monkeypatch):
    """A diagnostic that disagrees with dispatch is worse than no diagnostic."""

    first = _Provider("first", _measured("first", 1, latency=9.0, baseline=10.0))
    second = _Provider("second", _measured("second", 2, latency=4.0, baseline=10.0))
    _enable(monkeypatch, first, second)

    routed = _route_add([])
    explained = plugin.explain("test.add", 2, 3)
    routed(2, 3)
    actual = plugin.last_decision()

    assert explained.decision.provider == actual.provider
    assert explained.decision.reason == actual.reason == plugin.PROVIDER_FASTER
    assert explained.decision.selected_over == actual.selected_over


def test_a_provider_failure_names_the_provider(monkeypatch):
    """Containment is a framework excluding one kernel; it has to know whose."""

    def explode(*args, **kwargs):
        raise RuntimeError("kernel exploded")

    broken = plugin.KernelCandidate(
        provider="broken",
        kernel_id="broken-kernel",
        artifact_digest="sha256:def",
        run=explode,
    )
    _enable(monkeypatch, _Provider("broken", broken))

    with pytest.raises(RuntimeError) as caught:
        _route_add([])(2, 3)

    # The failure is not caught, retried or replaced -- only labelled.
    assert str(caught.value) == "kernel exploded"
    assert caught.value.__aiter_provider__ == "broken"
    assert caught.value.__aiter_kernel_id__ == "broken-kernel"


# ---------------------------------------------------------------------------
# Per-op exclusion (RFC #7240 Change 2)
#
# The environment controls this interface removed failed for one reason: they
# accepted input and did nothing with it. Every rejection below is therefore an
# exception, not a skip -- an exclusion that is accepted and does not exclude
# is the same failure wearing a different name.
# ---------------------------------------------------------------------------


def _installed(monkeypatch, *providers):
    """Install providers without enabling them, so exclude can be parsed."""

    monkeypatch.setattr(
        plugin,
        "_entry_points",
        lambda: tuple(_EntryPoint(f"{p.name}-entry", p) for p in providers),
    )


def test_an_excluded_op_leaves_the_provider_serving_its_others(monkeypatch):
    served = _Provider("multi", _candidate("multi", 5))
    served.op_versions = {"test.add": {1}, "other.op": {1}}
    _installed(monkeypatch, served)

    plugin.configure(enable=("multi",), source="test", exclude=("multi:test.add",))
    native: list[tuple[int, int]] = []
    assert _route_add(native)(2, 3) == 5  # the native result, not the provider's
    # The op was excluded, so the provider was never even asked.
    assert served.select_calls == 0
    assert plugin.last_decision().route == "native"
    assert plugin.last_decision().reason == "provider-excluded"


def test_exclusion_outranks_enable(monkeypatch):
    """Enabled and excluded is excluded: one rule, no precedence table."""

    served = _Provider("p", _candidate("p", 5))
    served.op_versions = {"test.add": {1}}
    _installed(monkeypatch, served)

    plugin.configure(enable=("p",), source="test", exclude=("p:test.add",))
    # 2 + 3 is also 5, so the value cannot tell the paths apart -- the native
    # call being recorded can.
    native: list[tuple[int, int]] = []
    _route_add(native)(2, 3)
    assert native == [(2, 3)]
    assert served.select_calls == 0


@pytest.mark.parametrize(
    "entry",
    [
        "test.add",  # bare op: cannot say whose
        "p",  # bare provider: drop it from enable instead
        "a:b:c",  # two separators
        "",  # empty
        ":test.add",  # no provider
        "p:",  # no op
    ],
)
def test_a_malformed_exclusion_raises(monkeypatch, entry):
    served = _Provider("p", _candidate("p", 5))
    served.op_versions = {"test.add": {1}}
    _installed(monkeypatch, served)

    with pytest.raises(ValueError):
        plugin.configure(enable=("p",), source="test", exclude=(entry,))


def test_an_unknown_provider_in_exclude_raises(monkeypatch):
    served = _Provider("p", _candidate("p", 5))
    served.op_versions = {"test.add": {1}}
    _installed(monkeypatch, served)

    with pytest.raises(ValueError, match="not installed"):
        plugin.configure(enable=("p",), source="test", exclude=("ghost:test.add",))


def test_excluding_an_op_a_provider_does_not_serve_raises(monkeypatch):
    """Silently accepting it would leave a framework believing it had acted."""

    served = _Provider("p", _candidate("p", 5))
    served.op_versions = {"test.add": {1}}
    _installed(monkeypatch, served)

    with pytest.raises(ValueError, match="does not serve"):
        plugin.configure(enable=("p",), source="test", exclude=("p:nonexistent",))


def test_changing_only_the_exclusions_takes_effect(monkeypatch):
    """A configure() that is accepted and does not apply is the failure to avoid."""

    served = _Provider("p", _candidate("p", 5))
    served.op_versions = {"test.add": {1}}
    _installed(monkeypatch, served)

    # One registration: route() refuses a second for the same op, and the same
    # callable is what a long-lived process would be holding anyway.
    native: list[tuple[int, int]] = []
    add = _route_add(native)

    plugin.configure(enable=("p",), source="test")
    add(2, 3)
    assert native == []  # the provider served it

    plugin.configure(enable=("p",), source="test", exclude=("p:test.add",))
    add(2, 3)
    assert native == [(2, 3)]  # the exclusion took effect without a restart


def test_an_empty_exclude_does_not_force_discovery(monkeypatch):
    """Discovery stays lazy for every caller that does not exclude anything."""

    calls = []

    def counted():
        calls.append(1)
        return ()

    monkeypatch.setattr(plugin, "_entry_points", counted)
    plugin.configure(enable=("p",), source="test")
    assert calls == []


def test_status_lists_the_exclusions_in_the_form_configure_accepts(monkeypatch):
    served = _Provider("p", _candidate("p", 5))
    served.op_versions = {"test.add": {1}}
    _installed(monkeypatch, served)

    plugin.configure(enable=("p",), source="test", exclude=("p:test.add",))
    assert plugin.status()["excluded"] == ("p:test.add",)


# ---------------------------------------------------------------------------
# validate() / check_report(): what a provider author can check before shipping
#
# Without these, the first sign that a provider is wired up wrongly is a
# routing decision that quietly went native, which looks the same as a
# provider correctly declining.
# ---------------------------------------------------------------------------


def test_validate_passes_a_correctly_declared_provider(monkeypatch):
    good = _Provider("good", _candidate("good"))
    good.op_versions = {"test.add": {1}}
    _installed(monkeypatch, good)
    _route_add([])  # registering the op is what makes the name known

    report = plugin.validate("good")
    assert report.installed and report.problems == ()
    assert report.ops == {"test.add": "ok"}
    assert bool(report) is True


def test_validate_names_an_op_aiter_does_not_route(monkeypatch):
    """The typo a provider author cannot otherwise see: nothing happens."""

    wrong = _Provider("wrong", _candidate("wrong"))
    wrong.op_versions = {"test.addd": {1}}
    _installed(monkeypatch, wrong)
    _route_add([])

    report = plugin.validate("wrong")
    assert not report
    assert "not an op AITER routes" in report.ops["test.addd"]
    # The message carries what the names actually are, so the fix does not
    # require reading AITER's source.
    assert "test.add" in report.ops["test.addd"]


def test_validate_catches_a_version_the_contract_does_not_accept(monkeypatch):
    stale = _Provider("stale", _candidate("stale"))
    stale.op_versions = {"test.add": {99}}
    _installed(monkeypatch, stale)
    _route_add([])

    report = plugin.validate("stale")
    assert not report
    assert "does not accept" in report.ops["test.add"]


def test_validate_reports_an_uninstalled_provider_rather_than_raising(monkeypatch):
    _installed(monkeypatch)
    report = plugin.validate("absent")
    assert not report.installed
    assert "not discovered" in report.problems[0]


def test_validate_says_why_a_provider_was_skipped_at_discovery(monkeypatch):
    """Discovery reads op_versions, so a provider that throws never arrives.

    Without this the author sees an installed wheel and no routing, with
    nothing connecting the two: status() lists it under skipped_providers, but
    only for somebody who already suspects discovery is where to look.
    """

    class Hostile:
        name = "hostile"
        api_versions: ClassVar[set] = {plugin.API_VERSION}

        @property
        def op_versions(self):
            raise RuntimeError("backend gone")

        def select(self, op, args, kwargs):
            return None

    monkeypatch.setattr(
        plugin, "_entry_points", lambda: (_EntryPoint("hostile-ep", Hostile()),)
    )
    report = plugin.validate("hostile")
    assert not report.installed
    # The reason discovery rejected it, not a generic "not found".
    assert any("backend gone" in problem for problem in report.problems)


def test_check_report_says_exactly_what_a_measurement_is_missing():
    complete = _measured("p", 1, latency=4.0, baseline=10.0)
    assert plugin.check_report(complete) == ()

    silent = _candidate("p")
    assert plugin.check_report(silent) == (
        "latency_us is not reported, so nothing is compared",
    )

    partial = plugin.KernelCandidate(
        provider="p",
        kernel_id="k",
        artifact_digest="sha",
        run=lambda *a, **k: None,
        latency_us=4.0,
    )
    missing = plugin.check_report(partial)
    assert len(missing) == 4
    assert any("baseline_us" in item for item in missing)
    assert any("measurement_ref" in item for item in missing)


# ---------------------------------------------------------------------------
# Mixed fields, and more than two providers
#
# A deployment can have many providers on one contract, each reporting or not
# independently. The rules are small, but their combinations are where a
# provider learns whether declining to report costs it anything, so each one is
# pinned rather than left to follow from the others.
# ---------------------------------------------------------------------------


def _silent(name, result):
    """A candidate that reports nothing: unmeasured, not slow."""

    return plugin.KernelCandidate(
        provider=name,
        kernel_id=f"{name}-kernel",
        artifact_digest="sha256:abc",
        run=lambda *args, **kwargs: result,
    )


def test_a_comparable_report_outranks_a_provider_that_reported_nothing(monkeypatch):
    """Evidence beats enable order, even when the silent one is listed first."""

    quiet = _Provider("quiet", _silent("quiet", 1))
    loud = _Provider("loud", _measured("loud", 2, latency=4.0, baseline=10.0))
    _enable(monkeypatch, quiet, loud)

    assert _route_add([])(2, 3) == 2
    assert plugin.last_decision().reason == plugin.PROVIDER_FASTER


def test_reporting_nothing_still_wins_over_reporting_a_loss(monkeypatch):
    """Silence is "unmeasured", not "slow" -- a measured loss is worse.

    The provider that measured itself against AITER and lost has said
    something; the one that said nothing may well be faster and simply has not
    checked. Treating silence as a loss would punish the provider that declines
    to publish a number it cannot stand behind.
    """

    lost = _Provider("lost", _measured("lost", 1, latency=12.0, baseline=10.0))
    quiet = _Provider("quiet", _silent("quiet", 2))
    _enable(monkeypatch, lost, quiet)

    assert _route_add([])(2, 3) == 2
    assert plugin.last_decision().provider == "quiet"
    assert plugin.last_decision().reason == "selected"


def test_everyone_silent_is_exactly_the_old_behaviour(monkeypatch):
    """Three providers, none reporting: enable order, unchanged."""

    first = _Provider("first", _silent("first", 1))
    second = _Provider("second", _silent("second", 2))
    third = _Provider("third", _silent("third", 3))
    _enable(monkeypatch, first, second, third)

    assert _route_add([])(2, 3) == 1
    assert plugin.last_decision().provider == "first"
    assert plugin.last_decision().reason == "selected"


def test_three_providers_one_of_each_kind(monkeypatch):
    """Reported-and-faster, reported-and-slower, and silent, together."""

    lost = _Provider("lost", _measured("lost", 1, latency=12.0, baseline=10.0))
    quiet = _Provider("quiet", _silent("quiet", 2))
    won = _Provider("won", _measured("won", 3, latency=4.0, baseline=10.0))
    _enable(monkeypatch, lost, quiet, won)

    # Listed last and still selected: only it carries a comparison it wins.
    assert _route_add([])(2, 3) == 3
    decision = plugin.last_decision()
    assert decision.provider == "won"
    assert decision.reason == plugin.PROVIDER_FASTER
    assert all(p.select_calls == 1 for p in (lost, quiet, won))


def test_the_fastest_of_several_comparable_reports_serves(monkeypatch):
    """Absolute reported time, not the largest margin over its own baseline."""

    # "wide" claims the bigger improvement (10x) but is slower in absolute
    # terms; the offers answer the same call, so absolute time is what compares.
    wide = _Provider("wide", _measured("wide", 1, latency=5.0, baseline=50.0))
    quick = _Provider("quick", _measured("quick", 2, latency=3.0, baseline=4.0))
    middle = _Provider("middle", _measured("middle", 3, latency=4.0, baseline=9.0))
    _enable(monkeypatch, wide, quick, middle)

    assert _route_add([])(2, 3) == 2
    assert plugin.last_decision().provider == "quick"


def test_excluding_the_fastest_hands_the_call_to_the_next_comparable(monkeypatch):
    """What a framework does when one kernel is fast and wrong."""

    fast = _Provider("fast", _measured("fast", 1, latency=3.0, baseline=10.0))
    fast.op_versions = {"test.add": {1}}
    slower = _Provider("slower", _measured("slower", 2, latency=6.0, baseline=10.0))
    slower.op_versions = {"test.add": {1}}
    _installed(monkeypatch, fast, slower)

    plugin.configure(
        enable=("fast", "slower"), source="test", exclude=("fast:test.add",)
    )
    assert _route_add([])(2, 3) == 2
    assert plugin.last_decision().provider == "slower"
    # Excluded before being asked, not after being compared.
    assert fast.select_calls == 0


def test_one_provider_raising_does_not_disturb_the_comparison(monkeypatch):
    """Isolation holds while comparing, not only while asking one at a time."""

    class Exploding:
        name = "exploding"
        api_versions: ClassVar[set] = {plugin.API_VERSION}
        op_versions: ClassVar[dict] = {"test.add": {1}}

        def select(self, op, args, kwargs):
            raise RuntimeError("select is broken")

    good = _Provider("good", _measured("good", 7, latency=4.0, baseline=10.0))
    monkeypatch.setattr(
        plugin,
        "_entry_points",
        lambda: (_EntryPoint("x", Exploding()), _EntryPoint("g", good)),
    )
    plugin.configure(enable=("exploding", "good"), source="test")

    assert _route_add([])(2, 3) == 7
    assert plugin.last_decision().reason == plugin.PROVIDER_FASTER


def test_most_providers_declining_is_the_partitioned_case(monkeypatch):
    """Many providers on one contract, each serving its own slice.

    A deployment can place several providers on one op and have each decline
    everything outside the shapes it owns. Only one offers, so there is nothing
    to compare and the reason says so -- the comparison machinery costs such a
    deployment nothing.
    """

    declining = [_Provider(f"slice{i}", None) for i in range(5)]
    owner = _Provider("owner", _silent("owner", 9))
    _enable(monkeypatch, *declining, owner)

    assert _route_add([])(2, 3) == 9
    assert plugin.last_decision().provider == "owner"
    assert plugin.last_decision().reason == "selected"
    assert all(p.select_calls == 1 for p in declining)


def test_explain_says_why_each_offer_was_not_taken(monkeypatch):
    """A provider that offered and lost must not look like one that declined.

    explain() exists to answer "why is this not running mine". Reporting only
    the providers that returned nothing leaves the ones that offered and were
    not chosen invisible -- installed, enabled, offering, not running, and no
    line about it anywhere.
    """

    won = _Provider("won", _measured("won", 1, latency=3.0, baseline=10.0))
    outbid = _Provider("outbid", _measured("outbid", 2, latency=6.0, baseline=10.0))
    lost = _Provider("lost", _measured("lost", 3, latency=12.0, baseline=10.0))
    partial = _Provider(
        "partial",
        plugin.KernelCandidate(
            provider="partial",
            kernel_id="k",
            artifact_digest="sha",
            run=lambda *a, **k: 4,
            latency_us=1.0,  # no baseline: not comparable
        ),
    )
    quiet = _Provider("quiet", None)  # declines outright
    _enable(monkeypatch, won, outbid, lost, partial, quiet)

    _route_add([])
    explained = plugin.explain("test.add", 2, 3)

    assert explained.decision.provider == "won"
    assert "won" not in explained.declines
    # Each of the other four gets a line, and the lines say different things.
    assert "another candidate was faster" in explained.declines["outbid"]
    assert "against its own baseline" in explained.declines["lost"]
    assert "report is incomplete" in explained.declines["partial"]
    assert explained.declines["quiet"] == "declined"
