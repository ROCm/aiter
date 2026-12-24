# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Command-line inspection for the AITER Kernel Provider interface (RFC #7240).

A thin, read-only wrapper over ``aiter.plugin``'s existing public API
(``status()``, ``validate()``). It adds no new state and no new semantics --
every subcommand is one call to a function that already exists, formatted for
a terminal instead of a Python REPL. The reason it exists: a provider author
today learns "why is nothing happening" only by writing a Python snippet that
imports ``aiter.plugin`` and calls ``status()`` -- there is no one-line shell
command, unlike comparable systems (e.g. ``python -m tokenspeed_kernel.plugins
list``). This closes that one gap.

    python -m aiter.plugin list
    python -m aiter.plugin info <provider-name>
    python -m aiter.plugin validate <provider-name>
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from aiter import plugin


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, sort_keys=True, default=str))


def _cmd_list(_: argparse.Namespace) -> int:
    info = plugin.status()
    providers = info["providers"]
    skipped = info["skipped_providers"]

    if not providers and not skipped:
        print("No providers discovered.")
        print(f"(entry-point group: aiter.plugins; enabled: {info['enabled']})")
        return 0

    if providers:
        print("Discovered providers:")
        for record in providers:
            print(
                f"  {record['name']}  "
                f"(entry_point={record['entry_point']}, "
                f"api_version={record['api_version']})"
            )
            ops = record["op_versions"]
            if isinstance(ops, dict):
                for op_name, versions in sorted(ops.items()):
                    print(f"      {op_name}: versions {versions}")
            else:
                print(f"      op_versions: {ops}")
    else:
        print("No providers discovered.")

    if skipped:
        print("Skipped providers:")
        for item in skipped:
            print(f"  {item['entry_point']}: {item['reason']}")

    print(f"enabled: {info['enabled'] or '(none -- call configure() to enable one)'}")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    info = plugin.status()
    matches = [p for p in info["providers"] if p["name"] == args.name]
    if not matches:
        skipped = [
            s for s in info["skipped_providers"] if args.name in s["entry_point"]
        ]
        if skipped:
            print(
                f"Provider {args.name!r} was discovered but skipped:", file=sys.stderr
            )
            for item in skipped:
                print(f"  {item['entry_point']}: {item['reason']}", file=sys.stderr)
        else:
            print(f"No discovered provider named {args.name!r}.", file=sys.stderr)
            installed = (
                ", ".join(sorted(p["name"] for p in info["providers"])) or "none"
            )
            print(f"Discovered providers: {installed}", file=sys.stderr)
        return 1

    _print_json(dict(matches[0]))
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    report = plugin.validate(args.name)
    _print_json(
        {
            "provider": report.provider,
            "installed": report.installed,
            "api_version": report.api_version,
            "ops": dict(report.ops),
            "problems": list(report.problems),
        }
    )
    return 0 if report else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m aiter.plugin",
        description="Inspect AITER Kernel Provider (RFC #7240) discovery and "
        "enablement from the shell. Read-only -- runs no kernel.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser(
        "list", help="List discovered and skipped providers, and enablement state."
    )
    list_parser.set_defaults(func=_cmd_list)

    info_parser = subparsers.add_parser(
        "info", help="Show one discovered provider's declared contract."
    )
    info_parser.add_argument("name", help="Provider name, as declared by the provider.")
    info_parser.set_defaults(func=_cmd_info)

    validate_parser = subparsers.add_parser(
        "validate",
        help="Check a provider's static contract (API version, routed op names "
        "and versions) without running any kernel.",
    )
    validate_parser.add_argument("name", help="Provider name to validate.")
    validate_parser.set_defaults(func=_cmd_validate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
