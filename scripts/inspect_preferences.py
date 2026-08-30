"""Summarize released preference annotations from the command line."""

from __future__ import annotations

import argparse
import json
import sys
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

from utils.preference_data import DIMENSIONS, PreferenceDataError, iter_preferences, stable_record_id


LABELS = ("A", "B", "Tie", "BothBad")
RESPONSE_LIMIT = 240


def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def shortened_response(value: str) -> str:
    """Return a display-only, bounded response string."""
    if len(value) <= RESPONSE_LIMIT:
        return value
    return f"{value[: RESPONSE_LIMIT - 1]}…"


def display_record(record: dict[str, Any]) -> dict[str, Any]:
    """Copy one record for display without changing the streamed record."""
    shown = dict(record)
    shown["response_a"] = shortened_response(record["response_a"])
    shown["response_b"] = shortened_response(record["response_b"])
    return shown


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect preference annotation data.")
    parser.add_argument(
        "--data",
        default=str(REPO_ROOT / "examples" / "preference_sample.json"),
        help="path to a preference JSON array",
    )
    parser.add_argument("--show", type=non_negative_int, default=0, help="show the first K records")
    return parser


def run(data_path: str | Path, show: int) -> None:
    records = 0
    task_ids: set[str] = set()
    systems: set[str] = set()
    counts = {dimension: {label: 0 for label in LABELS} for dimension in DIMENSIONS}
    shown: list[dict[str, Any]] = []

    for record in iter_preferences(data_path):
        records += 1
        task_ids.add(stable_record_id(record))
        systems.update((record["agent_a_name"], record["agent_b_name"]))
        for dimension in DIMENSIONS:
            counts[dimension][record["dimension_results"][dimension]] += 1
        if len(shown) < show:
            shown.append(display_record(record))

    unique_tasks = len(task_ids)
    print(f"Preference records: {records}")
    print(f"Unique judge tasks: {unique_tasks}")
    print(f"Repeated annotation rows: {records - unique_tasks}")
    print(f"Systems: {len(systems)}")
    for dimension, name in DIMENSIONS.items():
        dimension_counts = counts[dimension]
        print(
            f"{dimension} ({name}): "
            + ", ".join(f"{label}={dimension_counts[label]}" for label in LABELS)
        )
    if show:
        print(json.dumps(shown, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run(args.data, args.show)
    except (PreferenceDataError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
