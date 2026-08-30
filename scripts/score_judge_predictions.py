"""Score judge predictions against released preference annotations."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypedDict, cast


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def configure_utf8_streams() -> None:
    """Make command output independent of the active console code page."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8")

from utils.preference_data import (
    DIMENSIONS,
    VALID_LABELS,
    DimensionName,
    PreferenceDataError,
    PreferenceLabel,
    iter_preferences,
    stable_record_id,
)


RECORD_ID_PATTERN = re.compile(r"[0-9a-f]{64}\Z")


class ValidatedDimensionResults(TypedDict):
    """The five validated labels submitted for one content task."""

    D0: PreferenceLabel
    D1: PreferenceLabel
    D2: PreferenceLabel
    D3: PreferenceLabel
    D4: PreferenceLabel


class ValidatedPrediction(TypedDict):
    """A validated judge prediction keyed by its content-level record ID."""

    record_id: str
    dimension_results: ValidatedDimensionResults


class DimensionMetric(TypedDict):
    """Exact-match agreement statistics for one evaluation dimension."""

    name: str
    correct: int
    total: int
    accuracy: float


class DimensionMetrics(TypedDict):
    """Metrics for all five released evaluation dimensions."""

    D0: DimensionMetric
    D1: DimensionMetric
    D2: DimensionMetric
    D3: DimensionMetric
    D4: DimensionMetric


class ScoreMetrics(TypedDict):
    """The complete serialized score report."""

    prediction_tasks: int
    source_judge_tasks: int
    matched_predictions: int
    matched_human_annotations: int
    source_human_annotations: int
    task_coverage: float
    annotation_coverage: float
    dimensions: DimensionMetrics
    macro_average: float


class PredictionError(PreferenceDataError):
    """Raised when a prediction JSONL file does not meet the submission contract."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score judge predictions against human annotations.")
    parser.add_argument("--data", required=True, help="path to a preference JSON array")
    parser.add_argument("--predictions", required=True, help="path to prediction JSONL")
    parser.add_argument("--output", help="optional path for JSON metrics")
    return parser


def paths_refer_to_same_file(first: Path, second: Path) -> bool:
    """Detect equal paths and filesystem aliases such as hard links."""
    try:
        if first.resolve() == second.resolve():
            return True
    except OSError:
        pass
    try:
        return first.exists() and second.exists() and os.path.samefile(first, second)
    except (OSError, ValueError):
        return False


def prediction_error(path: Path, line_number: int, message: str) -> PredictionError:
    return PredictionError(f"{path}: line {line_number}: {message}")


def reject_json_constant(constant: str) -> None:
    """Reject JSON extensions such as NaN and Infinity."""
    raise ValueError(f"invalid JSON constant {constant}")


def reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build an object only when each key appears exactly once."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_predictions(path: str | Path) -> tuple[dict[str, ValidatedPrediction], dict[str, int]]:
    """Read and strictly validate the small submitted JSONL prediction file."""
    prediction_path = Path(path)
    predictions: dict[str, ValidatedPrediction] = {}
    line_numbers: dict[str, int] = {}
    try:
        with prediction_path.open("rb") as stream:
            for line_number, raw_line in enumerate(stream, start=1):
                try:
                    line = raw_line.decode("utf-8")
                except UnicodeDecodeError as error:
                    raise prediction_error(
                        prediction_path, line_number, "invalid UTF-8 in prediction JSONL"
                    ) from error
                if not line.strip():
                    continue
                try:
                    value = json.loads(
                        line,
                        object_pairs_hook=reject_duplicate_json_keys,
                        parse_constant=reject_json_constant,
                    )
                except json.JSONDecodeError as error:
                    raise prediction_error(prediction_path, line_number, "malformed JSON") from error
                except RecursionError as error:
                    raise prediction_error(prediction_path, line_number, "JSON nesting is too deep") from error
                except ValueError as error:
                    raise prediction_error(prediction_path, line_number, str(error)) from error
                if not isinstance(value, Mapping):
                    raise prediction_error(prediction_path, line_number, "expected an object")
                record_id = value.get("record_id")
                if not isinstance(record_id, str) or RECORD_ID_PATTERN.fullmatch(record_id) is None:
                    raise prediction_error(
                        prediction_path,
                        line_number,
                        "field 'record_id' must be exactly 64 lowercase hexadecimal characters",
                    )
                if record_id in predictions:
                    raise prediction_error(prediction_path, line_number, f"duplicate record_id {record_id}")
                dimension_results = value.get("dimension_results")
                if not isinstance(dimension_results, Mapping):
                    raise prediction_error(
                        prediction_path, line_number, "field 'dimension_results' must be an object"
                    )
                dimensions = set(dimension_results)
                expected_dimensions = set(DIMENSIONS)
                if dimensions != expected_dimensions:
                    missing = sorted(expected_dimensions - dimensions)
                    extra = sorted(dimensions - expected_dimensions)
                    details: list[str] = []
                    if missing:
                        details.append("missing dimensions " + ", ".join(missing))
                    if extra:
                        details.append("extra dimensions " + ", ".join(extra))
                    raise prediction_error(prediction_path, line_number, "; ".join(details))
                labels: dict[DimensionName, PreferenceLabel] = {}
                for dimension in DIMENSIONS:
                    label = dimension_results[dimension]
                    if not isinstance(label, str) or label not in VALID_LABELS:
                        raise prediction_error(
                            prediction_path,
                            line_number,
                            f"dimension {dimension!r} has invalid label {label!r}",
                        )
                    labels[dimension] = cast(PreferenceLabel, label)
                predictions[record_id] = ValidatedPrediction(
                    record_id=record_id,
                    dimension_results=cast(ValidatedDimensionResults, labels),
                )
                line_numbers[record_id] = line_number
    except PredictionError:
        raise
    except OSError as error:
        raise prediction_error(prediction_path, 1, f"unable to read predictions ({error})") from error

    if not predictions:
        raise prediction_error(prediction_path, 1, "no predictions found")
    return predictions, line_numbers


def fraction(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def score_predictions(data_path: str | Path, predictions_path: str | Path) -> ScoreMetrics:
    """Stream the source data and calculate exact-match agreement metrics."""
    predictions, line_numbers = read_predictions(predictions_path)
    source_task_ids: set[str] = set()
    source_annotations = 0
    matched_annotations = 0
    correct = {dimension: 0 for dimension in DIMENSIONS}

    for record in iter_preferences(data_path):
        source_annotations += 1
        record_id = stable_record_id(record)
        source_task_ids.add(record_id)
        submitted = predictions.get(record_id)
        if submitted is None:
            continue
        matched_annotations += 1
        for dimension in DIMENSIONS:
            if submitted["dimension_results"][dimension] == record["dimension_results"][dimension]:
                correct[dimension] += 1

    unknown_ids = sorted(set(predictions) - source_task_ids)
    if unknown_ids:
        sample_id = unknown_ids[0]
        raise prediction_error(
            Path(predictions_path),
            line_numbers[sample_id],
            f"{len(unknown_ids)} unknown prediction record_id(s); sample {sample_id}",
        )

    dimension_metrics = cast(
        DimensionMetrics,
        {
            dimension: {
                "name": name,
                "correct": correct[dimension],
                "total": matched_annotations,
                "accuracy": fraction(correct[dimension], matched_annotations),
            }
            for dimension, name in DIMENSIONS.items()
        },
    )
    accuracies = [dimension_metrics[dimension]["accuracy"] for dimension in DIMENSIONS]
    return ScoreMetrics(
        prediction_tasks=len(predictions),
        source_judge_tasks=len(source_task_ids),
        matched_predictions=len(predictions),
        matched_human_annotations=matched_annotations,
        source_human_annotations=source_annotations,
        task_coverage=fraction(len(predictions), len(source_task_ids)),
        annotation_coverage=fraction(matched_annotations, source_annotations),
        dimensions=dimension_metrics,
        macro_average=sum(accuracies) / len(accuracies),
    )


def stage_metrics(path: str | Path, metrics: ScoreMetrics) -> Path:
    """Write metrics to a temporary file that can later be atomically published."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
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
            json.dump(metrics, temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
        assert temporary_path is not None
        staged_path = temporary_path
        temporary_path = None
        return staged_path
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass


def print_metrics(metrics: ScoreMetrics) -> None:
    """Print the stable human-readable score report."""
    print(f"Prediction tasks: {metrics['prediction_tasks']}")
    print(f"Source judge tasks: {metrics['source_judge_tasks']}")
    print(f"Matched predictions: {metrics['matched_predictions']}")
    print(
        "Matched human annotations: "
        f"{metrics['matched_human_annotations']} / {metrics['source_human_annotations']}"
    )
    print(f"Task coverage: {metrics['task_coverage'] * 100:.2f}%")
    print(f"Annotation coverage: {metrics['annotation_coverage'] * 100:.2f}%")
    for dimension, name in DIMENSIONS.items():
        dimension_metrics = metrics["dimensions"][dimension]
        print(
            f"{dimension} ({name}): {dimension_metrics['accuracy'] * 100:.2f}% "
            f"({dimension_metrics['correct']}/{dimension_metrics['total']})"
        )
    print(f"Macro average: {metrics['macro_average'] * 100:.2f}%")
    sys.stdout.flush()


def run(data_path: str | Path, predictions_path: str | Path, output_path: str | Path | None) -> None:
    """Validate paths, score predictions, and only publish after successful reporting."""
    data = Path(data_path)
    predictions = Path(predictions_path)
    if output_path is not None:
        output = Path(output_path)
        if paths_refer_to_same_file(data, output) or paths_refer_to_same_file(predictions, output):
            raise PreferenceDataError("output path must not alias an input path")
    staged_output: Path | None = None
    try:
        metrics = score_predictions(data, predictions)
        if output_path is not None:
            staged_output = stage_metrics(output_path, metrics)
        print_metrics(metrics)
        if output_path is not None:
            assert staged_output is not None
            os.replace(staged_output, output_path)
            staged_output = None
    finally:
        if staged_output is not None:
            try:
                staged_output.unlink(missing_ok=True)
            except OSError:
                pass


def main(argv: list[str] | None = None) -> int:
    configure_utf8_streams()
    args = build_parser().parse_args(argv)
    try:
        run(args.data, args.predictions, args.output)
    except (PreferenceDataError, PredictionError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
