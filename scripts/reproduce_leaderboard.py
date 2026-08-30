#!/usr/bin/env python3
"""Reproduce the paper's bootstrap Bradley--Terry leaderboard."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.bt_model import BradleyTerryModel
from utils.preference_data import DIMENSIONS, PreferenceDataError, iter_preferences

DEFAULT_DATA_PATH = ROOT / "examples" / "preference_sample.json"
VALID_RESULTS = frozenset({"A", "B", "Tie", "BothBad"})
TIE_HANDLING = "Tie and BothBad are full-weight fractional outcomes (y=0.5)."


class LeaderboardError(ValueError):
    """An expected command-line or input-data error."""


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce the paper's bootstrap Elo leaderboard.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Preference-data JSON file.")
    parser.add_argument("--dimension", choices=tuple(DIMENSIONS), default="D0", help="Evaluation dimension.")
    parser.add_argument("--n-bootstrap", type=int, default=1000, help="Bootstrap resample count.")
    parser.add_argument("--random-seed", type=int, default=42, help="Bootstrap random seed.")
    parser.add_argument("--regularization", type=float, default=0.001, help="Positive L2 regularization.")
    parser.add_argument("--output", help="Optional JSON output path.")
    return parser.parse_args(argv)


def load_battles(input_path: str | Path, dimension: str = "D0") -> list[dict[str, str]]:
    """Load only the names and requested result needed for leaderboard fitting."""
    if dimension not in DIMENSIONS:
        raise LeaderboardError(f"invalid dimension: {dimension}")
    try:
        battles = [
            {"agent_a_name": record["agent_a_name"], "agent_b_name": record["agent_b_name"], "result": record["dimension_results"][dimension]}
            for record in iter_preferences(input_path)
            if record["dimension_results"][dimension] in VALID_RESULTS
        ]
    except PreferenceDataError as error:
        raise LeaderboardError(str(error)) from error
    if not battles:
        raise LeaderboardError("no valid battles found")
    return battles


def _system_names(battles: list[dict[str, str]]) -> list[str]:
    names = sorted({battle["agent_a_name"] for battle in battles} | {battle["agent_b_name"] for battle in battles})
    if len(names) < 2:
        raise LeaderboardError("at least two distinct systems are required")
    return names


def compute_battle_stats(battles: list[dict[str, str]], names: Sequence[str]) -> dict[str, dict[str, int]]:
    stats = {name: {"battles": 0, "wins": 0, "losses": 0, "draws": 0} for name in names}
    for battle in battles:
        a_name, b_name, result = battle["agent_a_name"], battle["agent_b_name"], battle["result"]
        stats[a_name]["battles"] += 1
        stats[b_name]["battles"] += 1
        if result == "A":
            stats[a_name]["wins"] += 1
            stats[b_name]["losses"] += 1
        elif result == "B":
            stats[a_name]["losses"] += 1
            stats[b_name]["wins"] += 1
        else:
            stats[a_name]["draws"] += 1
            stats[b_name]["draws"] += 1
    return stats


def _comparisons(battles: list[dict[str, str]], names: Sequence[str]) -> tuple[list[tuple[int, int, str, float]], dict[int, str]]:
    name_to_id = {name: index for index, name in enumerate(names)}
    comparisons = [(name_to_id[battle["agent_a_name"]], name_to_id[battle["agent_b_name"]], battle["result"], 1.0) for battle in battles]
    return comparisons, {index: name for name, index in name_to_id.items()}


def fit_ratings(battles: list[dict[str, str]], regularization: float = 0.001, names: Sequence[str] | None = None) -> dict[str, dict[str, float | int]]:
    """Fit centered BT coefficients and convert them to the paper's Elo scale."""
    names = list(names) if names is not None else _system_names(battles)
    comparisons, id_to_name = _comparisons(battles, names)
    model = BradleyTerryModel(tie_param=0.0, regularization=regularization)
    model.fit(comparisons, model_ids=list(range(len(names))))
    stats = compute_battle_stats(battles, names)
    ratings = model.get_ratings(scale=400.0 / math.log(10), base=1000.0)
    return {id_to_name[system_id]: {"rating": float(values["rating"]), **stats[id_to_name[system_id]]} for system_id, values in ratings.items()}


def _bootstrap_sample(battles: list[dict[str, str]], rng: np.random.Generator) -> list[dict[str, str]]:
    return [battles[int(index)] for index in rng.integers(0, len(battles), size=len(battles))]


def build_rankings(battles: list[dict[str, str]], n_bootstrap: int, random_seed: int, regularization: float) -> list[dict[str, Any]]:
    """Return deterministically ordered point or bootstrap leaderboard rows."""
    names = _system_names(battles)
    point = fit_ratings(battles, regularization=regularization, names=names)
    rows: dict[str, dict[str, Any]] = {name: {"system": name, **point[name]} for name in names}
    if n_bootstrap:
        samples: dict[str, list[float]] = defaultdict(list)
        rng = np.random.default_rng(random_seed)
        for _ in range(n_bootstrap):
            resampled = fit_ratings(_bootstrap_sample(battles, rng), regularization=regularization, names=names)
            for name in names:
                samples[name].append(float(resampled[name]["rating"]))
        for name in names:
            distribution = np.asarray(samples[name], dtype=float)
            rows[name].update(
                rating=float(np.median(distribution)),
                ci_low=float(np.percentile(distribution, 2.5)),
                ci_high=float(np.percentile(distribution, 97.5)),
                std=float(np.std(distribution)),
            )
    ordered = sorted(rows.values(), key=lambda row: (-float(row["rating"]), str(row["system"])))
    for rank, row in enumerate(ordered, start=1):
        row["rank"] = rank
    return ordered


def _render_table(rankings: Sequence[dict[str, Any]], dimension: str, annotation_count: int, n_bootstrap: int) -> str:
    rating_label = "Bootstrap median Elo" if n_bootstrap else "Point Elo"
    lines = [f"Dimension: {dimension} ({DIMENSIONS[dimension]})", f"Annotations: {annotation_count}", f"Systems: {len(rankings)}", f"Bootstrap samples: {n_bootstrap}", ""]
    header = f"| Rank | System | {rating_label} | Battles | Wins | Losses | Draws" + (" | 95% CI" if n_bootstrap else "")
    lines.extend([header, "|---:|---|---:|---:|---:|---:|---:|" + ("---|" if n_bootstrap else "")])
    for row in rankings:
        line = f"| {row['rank']} | {row['system']} | {row['rating']:.1f} | {row['battles']} | {row['wins']} | {row['losses']} | {row['draws']}"
        if n_bootstrap:
            line += f" | [{row['ci_low']:.1f}, {row['ci_high']:.1f}]"
        lines.append(line + " |")
    return "\n".join(lines)


def _is_same_file(input_path: Path, output_path: Path) -> bool:
    if input_path.resolve(strict=False) == output_path.resolve(strict=False):
        return True
    try:
        return input_path.samefile(output_path)
    except OSError:
        return False


def _write_json_atomically(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary_path = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temporary_path.replace(path)
    except OSError as error:
        raise LeaderboardError(f"unable to write output {path}: {error}") from error
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass


def run(args: argparse.Namespace) -> int:
    """Run the command without propagating expected failures as tracebacks."""
    try:
        if args.n_bootstrap < 0:
            raise LeaderboardError("--n-bootstrap must be nonnegative")
        if args.regularization <= 0:
            raise LeaderboardError("--regularization must be positive")
        input_path = Path(args.data)
        output_path = Path(args.output) if args.output else None
        if output_path is not None and _is_same_file(input_path, output_path):
            raise LeaderboardError("--output must not be the input file (including aliases or hard links)")
        battles = load_battles(input_path, args.dimension)
        rankings = build_rankings(battles, args.n_bootstrap, args.random_seed, args.regularization)
        payload = {"source": str(input_path), "dimension": args.dimension, "dimension_name": DIMENSIONS[args.dimension], "annotation_count": len(battles), "system_count": len(rankings), "n_bootstrap": args.n_bootstrap, "seed": args.random_seed, "tie_handling": TIE_HANDLING, "rankings": [{key: row[key] for key in ("rank", "system", "rating", "battles", "wins", "losses", "draws", "ci_low", "ci_high") if key in row} for row in rankings]}
        print(_render_table(rankings, args.dimension, len(battles), args.n_bootstrap))
        if output_path is not None:
            _write_json_atomically(output_path, payload)
    except (LeaderboardError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


def _configure_utf8_boundaries() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    _configure_utf8_boundaries()
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
