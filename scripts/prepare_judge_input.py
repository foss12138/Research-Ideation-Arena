"""Export label-free, deduplicated judge tasks as JSON Lines."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def configure_utf8_streams() -> None:
    """Make command output independent of the active console code page."""
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")


configure_utf8_streams()

from utils.preference_data import (
    PreferenceDataError,
    iter_preferences,
    make_judge_task,
)


TASK_CONTENT_FIELDS = (
    "query_text",
    "agent_a_name",
    "agent_b_name",
    "response_a",
    "response_b",
)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare label-free judge input JSONL.")
    parser.add_argument(
        "--data",
        default=str(REPO_ROOT / "examples" / "preference_sample.json"),
        help="path to a preference JSON array",
    )
    parser.add_argument("--output", required=True, help="path for JSONL judge tasks")
    parser.add_argument("--limit", type=positive_int, help="maximum number of unique judge tasks")
    return parser


def task_fingerprint(task: dict[str, Any]) -> bytes:
    """Return a compact independent digest for collision detection."""
    content = {field: task[field] for field in TASK_CONTENT_FIELDS}
    canonical_content = json.dumps(
        content, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.blake2b(canonical_content, digest_size=32).digest()


def paths_refer_to_same_file(source: Path, output: Path) -> bool:
    """Detect equal paths as well as filesystem aliases such as hard links."""
    try:
        if source.resolve() == output.resolve():
            return True
    except OSError:
        pass

    try:
        return source.exists() and output.exists() and os.path.samefile(source, output)
    except (OSError, ValueError):
        return False


def export_tasks(
    data_path: str | Path, output_path: str | Path, limit: int | None
) -> tuple[int, int, int, int]:
    """Stream data into an atomic JSONL export and return complete source statistics."""
    source = Path(data_path)
    output = Path(output_path)
    if paths_refer_to_same_file(source, output):
        raise PreferenceDataError("input and output paths must be different")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    source_rows = 0
    repeated_rows = 0
    written_tasks = 0
    fingerprints_by_id: dict[str, bytes] = {}

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            for record in iter_preferences(source):
                source_rows += 1
                task = make_judge_task(record)
                record_id = task["record_id"]
                fingerprint = task_fingerprint(task)
                prior_fingerprint = fingerprints_by_id.get(record_id)
                if prior_fingerprint is not None:
                    if prior_fingerprint != fingerprint:
                        raise PreferenceDataError(
                            f"SHA-256 collision detected for judge task {record_id}"
                        )
                    repeated_rows += 1
                    continue

                fingerprints_by_id[record_id] = fingerprint
                if limit is None or written_tasks < limit:
                    temporary.write(json.dumps(task, ensure_ascii=False) + "\n")
                    written_tasks += 1

        os.replace(temporary_path, output)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass

    return source_rows, len(fingerprints_by_id), repeated_rows, written_tasks


def run(data_path: str | Path, output_path: str | Path, limit: int | None) -> None:
    source_rows, unique_tasks, repeated_rows, written_tasks = export_tasks(
        data_path, output_path, limit
    )
    print(f"Source annotation rows: {source_rows}")
    print(f"Unique judge tasks: {unique_tasks}")
    print(f"Repeated annotation rows skipped: {repeated_rows}")
    print(f"Wrote {written_tasks} judge tasks to {output_path}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run(args.data, args.output, args.limit)
    except (PreferenceDataError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
