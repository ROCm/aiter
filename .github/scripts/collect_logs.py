#!/usr/bin/env python3
import os
import re
import sys
from pathlib import Path

# GitHub drops a step's whole summary over 1024 KiB, so stay below it.
SUMMARY_BUDGET = 1000 * 1024
FAILED_ROW = re.compile(r"\|\s*(?:❌|(?i:fail)|BUG\b)")


def extract_markdown_blocks(path: Path):
    """
    Extract markdown blocks from a log file.
    The blocks are defined as:
    [aiter] <operator> summary (markdown):
    | ... |
    | ... |
    ...
    """

    start_pattern = re.compile(r"^\[aiter\]\s+.*summary\s*\(markdown\):")
    table_line_pattern = re.compile(r"^\|")
    blocks = []

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        in_block = False
        current_block = []

        for line in f:
            stripped = line.rstrip("\n")

            if not in_block:
                if start_pattern.match(stripped):
                    in_block = True
                    current_block = [stripped]
                continue
            else:
                if table_line_pattern.match(stripped):
                    current_block.append(stripped)
                    continue
                else:
                    blocks.append(current_block)
                    in_block = False
                    current_block = []

        if in_block and current_block:
            blocks.append(current_block)

    return blocks


def extract_failed_tests(path: Path):
    """
    Test files that aiter_test.sh reported as failed: its closing list, or its
    per-file status lines when the run stopped before that list.
    """

    marked, listed = [], []
    in_list = False

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            stripped = line.rstrip("\n")

            if in_list and stripped.startswith("  "):
                listed.append(stripped.strip())
                continue
            in_list = stripped.startswith("Failed test files (shard ")
            status = re.match(r"❌ Test failed(?: \([^)]*\))?: (.+)", stripped)
            if status:
                marked.append(status.group(1))

    return listed or marked


def render(sections: list):
    """The sections (lists of lines) as text, with a blank line between them."""
    return "\n".join("".join(f"{line}\n" for line in lines) for lines in sections)


def nbytes(text: str):
    return len(text.encode("utf-8"))


def section_bytes(lines: list):
    """Bytes a section adds to a truncated summary, with its blank line."""
    return nbytes(render([lines])) + 1


def truncate(blocks: list, failed_tests: list, log_name: str, room: int):
    """
    At most room bytes: the failed test files and failing table rows, a note,
    then as many whole tables as fit, smallest first.
    """

    # (table title and header, lines to list under them)
    failures = [([], [f"- `{name}`" for name in failed_tests])]
    failures += [
        (block[:3], [row for row in block[3:] if FAILED_ROW.search(row)])
        for block in blocks
    ]
    failed_rows = sum(len(rows) for _, rows in failures[1:])

    def note(omitted):
        line = (
            f"{omitted} of {len(blocks)} tables left out to stay under GitHub's "
            f"1 MiB summary limit. Full output: the job log and `{log_name}` "
            "in the uploaded test-log artifact."
        )
        return [line]

    sections = []
    if failed_tests or failed_rows:
        totals = (
            f"Failures first: {len(failed_tests)} failed test file(s), "
            f"{failed_rows} failing table row(s)."
        )
        sections.append([totals])
    room -= sum(map(section_bytes, sections)) + section_bytes(note(len(blocks)))
    if room < 0:
        return ""

    for head, items in failures:
        used, shown = section_bytes(head), []
        for item in items:
            if used + nbytes(item) + 1 > room:
                break
            used += nbytes(item) + 1
            shown.append(item)
        if shown:
            sections.append(head + shown)
            room -= used

    kept = set()
    for i in sorted(range(len(blocks)), key=lambda i: section_bytes(blocks[i])):
        if section_bytes(blocks[i]) <= room:
            room -= section_bytes(blocks[i])
            kept.add(i)

    sections.append(note(len(blocks) - len(kept)))
    sections += [block for i, block in enumerate(blocks) if i in kept]
    return "\n" + render(sections)


def main():
    if len(sys.argv) < 2:
        print("Usage: collect_logs.py <log_file>", file=sys.stderr)
        sys.exit(1)

    log_path = Path(sys.argv[1])

    if not log_path.exists():
        print(f"File not found: {log_path}", file=sys.stderr)
        sys.exit(1)

    blocks = extract_markdown_blocks(log_path)

    # Earlier commands of the step may have written to its summary already.
    room = SUMMARY_BUDGET
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary and os.path.isfile(summary):
        room -= os.path.getsize(summary)

    text = render(blocks)
    if nbytes(text) > room:
        failed_tests = extract_failed_tests(log_path)
        text = truncate(blocks, failed_tests, log_path.name, room)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
