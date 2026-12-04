# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Default and custom instance names, and the types that have none."""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Literal

import pytest
from conftest import requires_built_aiter

requires_built_aiter()

from catalog_fakes import register, register_scale_op

from aiter.catalog.registry import NoTunables, instance_names


class Layout(enum.Enum):
    ROW = 1
    COL = 2


@dataclass(frozen=True)
class Tiles:
    tile: tuple[int, int]
    waves: int
    layout: Layout
    mode: Literal["fast", "exact"]
    split_k: bool
    scale: float
    variant: str


class Legacy:
    def __init__(self, n: int):
        self.n = n

    def __eq__(self, other):
        return isinstance(other, Legacy) and other.n == self.n

    def to_str(self) -> str:
        return f"legacy_{self.n}"

    @classmethod
    def from_str(cls, name: str) -> Legacy:
        return cls(int(name.removeprefix("legacy_")))


@pytest.mark.parametrize(
    ("instance_type", "instance", "name"),
    [
        (NoTunables, NoTunables(), ""),
        (int, 7, "7"),
        (str, "wide", "wide"),
        (Layout, Layout.COL, "COL"),
        (
            Tiles,
            Tiles((64, 32), 4, Layout.ROW, "exact", True, 0.5, "v2"),
            "tile=64x32;waves=4;layout=ROW;mode=exact;split_k=true;scale=0.5;variant=v2",
        ),
        (Legacy, Legacy(3), "legacy_3"),
    ],
)
def test_names_round_trip(instance_type, instance, name):
    names = instance_names(instance_type)
    assert names.to_str(instance) == name
    assert names.from_str(name) == instance


def test_a_dataclass_name_must_list_exactly_its_fields():
    names = instance_names(Tiles)
    with pytest.raises(ValueError, match="names fields"):
        names.from_str("tile=64x32;waves=4")


def test_a_string_value_cannot_contain_a_separator():
    @dataclass(frozen=True)
    class Named:
        variant: str

    with pytest.raises(ValueError, match="contains one of"):
        instance_names(Named).to_str(Named("a;b"))


def test_registering_a_kernel_whose_instances_have_no_names_raises(monkeypatch):
    @dataclass(frozen=True)
    class Opaque:
        payload: list[int]

    scale_op = register_scale_op(monkeypatch)
    with pytest.raises(TypeError, match="no default instance name"):
        register(scale_op, "opaque", lambda i, _: i.x, instance_type=Opaque)


def test_a_kernel_names_its_instances(monkeypatch):
    scale_op = register_scale_op(monkeypatch)
    kernel = register(
        scale_op,
        "tiled",
        lambda i, _: i.x,
        available_instances=lambda shape, device: [Layout.ROW],
        instance_type=Layout,
    )
    assert kernel.instance_to_str(Layout.ROW) == "tiled:ROW"
    assert kernel.instance_from_str("tiled:ROW") is Layout.ROW
    with pytest.raises(ValueError, match="names kernel 'other'"):
        kernel.instance_from_str("other:ROW")


def test_an_instance_with_an_empty_name_is_stored_as_the_kernel_name(monkeypatch):
    scale_op = register_scale_op(monkeypatch)
    kernel = register(scale_op, "plain", lambda i, _: i.x)
    assert kernel.instance_to_str(NoTunables()) == "plain"
    assert kernel.instance_from_str("plain") == NoTunables()


class Prefixed(Legacy):
    names_identify_kernel = True

    def to_str(self) -> str:
        return f"family_{self.n}"

    @classmethod
    def from_str(cls, name: str) -> Prefixed:
        if not name.startswith("family_"):
            raise ValueError(name)
        return cls(int(name.removeprefix("family_")))


def test_names_that_identify_the_kernel_are_stored_as_they_are(monkeypatch):
    scale_op = register_scale_op(monkeypatch)
    kernel = register(scale_op, "family", lambda i, _: i.x, instance_type=Prefixed)
    assert kernel.instance_to_str(Prefixed(3)) == "family_3"
    assert kernel.instance_from_str("family_3") == Prefixed(3)


def test_the_operation_finds_the_kernel_and_instance_a_name_refers_to(monkeypatch):
    scale_op = register_scale_op(monkeypatch)
    plain = register(scale_op, "plain", lambda i, _: i.x)
    tiled = register(scale_op, "tiled", lambda i, _: i.x, instance_type=Layout)
    family = register(scale_op, "family", lambda i, _: i.x, instance_type=Prefixed)

    assert scale_op.instance_from_str("plain") == (plain, NoTunables())
    assert scale_op.instance_from_str("tiled:COL") == (tiled, Layout.COL)
    assert scale_op.instance_from_str("family_7") == (family, Prefixed(7))
    with pytest.raises(ValueError, match="no kernel"):
        scale_op.instance_from_str("missing:ROW")


def test_a_kernel_name_cannot_contain_the_separator(monkeypatch):
    scale_op = register_scale_op(monkeypatch)
    with pytest.raises(ValueError, match="separates it from instance names"):
        register(scale_op, "a:b", lambda i, _: i.x)
