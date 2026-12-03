# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Jinja2 rendering for the OPUS GEMM codegen C++ emitters.

A single lazily-built :class:`~jinja2.Environment` backed by a ``templates/``
directory, with ``stream`` (render straight to a file) and ``render`` (return
the text) helpers, allowing the arch modules to generate code without relying
on f-strings.

These templates override Jinja2's default escape sequences ``{{ }}``, ``{%
%}`` and ``{# #}`` with ``[[ ]]``, ``[% %]`` and ``[# #]`` respectively, as
double braces are not uncommon in C++ code. This allow minimal to no escaping of
verbatim standard C++ code.

``jinja2`` itself is imported on first template build, not at module import, to
avoid module import errors when they are not available but are not necessary
either (e.g. printing help dialog for a command line tool).
"""

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - import for type checkers only
    from jinja2 import Environment
    from jinja2.environment import Template

_TEMPLATES_DIR = Path(__file__).parent / "templates"

template_env: "Environment | None" = None


def get_template_env() -> "Environment":
    """Build the shared Environment on first use (deferring the jinja2
    import so stdlib-only callers never load it)."""
    global template_env
    if template_env is None:
        from jinja2 import Environment, FileSystemLoader, StrictUndefined

        template_env = Environment(
            loader=FileSystemLoader(str(_TEMPLATES_DIR)),
            undefined=StrictUndefined,
            keep_trailing_newline=True,
            # Custom delimiters: C++ braces/angle-brackets stay literal.
            variable_start_string="[[",
            variable_end_string="]]",
            block_start_string="[%",
            block_end_string="%]",
            comment_start_string="[#",
            comment_end_string="#]",
        )
    return template_env


def get_template(template_name: str) -> "Template":
    return get_template_env().get_template(template_name)


def stream(template_name: str, output_file, **ctx) -> None:
    return get_template(template_name).stream(**ctx).dump(output_file)


def render(template_name: str, **ctx) -> str:
    return get_template(template_name).render(**ctx)
