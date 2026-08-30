"""End-to-end tests for judge-prediction scoring."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import typing
import unittest
from unittest import mock
from pathlib import Path

from utils.preference_data import DIMENSIONS, PreferenceDataError, stable_record_id


REPO_ROOT = Path(__file__).resolve().parents[1]
SCORE = REPO_ROOT / "scripts" / "score_judge_predictions.py"


def record(query: str, labels: dict[str, str] | None = None) -> dict[str, object]:
    return {
        "query_text": query,
        "agent_a_name": "Agent A",
        "agent_b_name": "Agent B",
        "response_a": "Response A",
        "response_b": "Response B",
        "dimension_results": labels or {dimension: "A" for dimension in DIMENSIONS},
    }


def prediction(source_record: dict[str, object], labels: dict[str, str]) -> dict[str, object]:
    return {
        "record_id": stable_record_id(source_record),
        "dimension_results": labels,
    }


def load_score_module() -> object:
    spec = importlib.util.spec_from_file_location("score_judge_predictions_test", SCORE)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ScoreJudgePredictionsTests(unittest.TestCase):
    def run_cli(
        self, *args: str, cwd: Path | None = None
    ) -> subprocess.CompletedProcess[str]:
        environment = os.environ.copy()
        environment["PYTHONIOENCODING"] = "ascii:strict"
        return subprocess.run(
            [sys.executable, str(SCORE), *args],
            cwd=cwd,
            text=True,
            encoding="utf-8",
            env=environment,
            capture_output=True,
            check=False,
        )

    def write_data(self, directory: Path, rows: list[dict[str, object]], name: str = "data.json") -> Path:
        path = directory / name
        path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        return path

    def write_predictions(self, directory: Path, rows: list[dict[str, object]], name: str = "predictions.jsonl") -> Path:
        path = directory / name
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )
        return path

    def test_perfect_prediction_reports_all_metrics_and_writes_json(self) -> None:
        labels = {"D0": "A", "D1": "B", "D2": "Tie", "D3": "BothBad", "D4": "A"}
        source_record = record("perfect", labels)
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            data = self.write_data(directory_path, [source_record])
            predictions = self.write_predictions(directory_path, [prediction(source_record, labels)])
            output = directory_path / "metrics.json"
            result = self.run_cli("--data", str(data), "--predictions", str(predictions), "--output", str(output))
            serialized = output.read_bytes()
            metrics = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), [
            "Prediction tasks: 1",
            "Source judge tasks: 1",
            "Matched predictions: 1",
            "Matched human annotations: 1 / 1",
            "Task coverage: 100.00%",
            "Annotation coverage: 100.00%",
            "D0 (Overall Quality): 100.00% (1/1)",
            "D1 (Novelty): 100.00% (1/1)",
            "D2 (Feasibility): 100.00% (1/1)",
            "D3 (Significance): 100.00% (1/1)",
            "D4 (Specificity): 100.00% (1/1)",
            "Macro average: 100.00%",
        ])
        self.assertEqual(metrics["prediction_tasks"], 1)
        self.assertEqual(metrics["source_judge_tasks"], 1)
        self.assertEqual(metrics["matched_predictions"], 1)
        self.assertEqual(metrics["matched_human_annotations"], 1)
        self.assertEqual(metrics["source_human_annotations"], 1)
        self.assertEqual(metrics["task_coverage"], 1.0)
        self.assertEqual(metrics["annotation_coverage"], 1.0)
        self.assertEqual(metrics["macro_average"], 1.0)
        self.assertEqual(
            serialized,
            (
                "{\n"
                '  "prediction_tasks": 1,\n'
                '  "source_judge_tasks": 1,\n'
                '  "matched_predictions": 1,\n'
                '  "matched_human_annotations": 1,\n'
                '  "source_human_annotations": 1,\n'
                '  "task_coverage": 1.0,\n'
                '  "annotation_coverage": 1.0,\n'
                '  "dimensions": {\n'
                '    "D0": {\n'
                '      "name": "Overall Quality",\n'
                '      "correct": 1,\n'
                '      "total": 1,\n'
                '      "accuracy": 1.0\n'
                "    },\n"
                '    "D1": {\n'
                '      "name": "Novelty",\n'
                '      "correct": 1,\n'
                '      "total": 1,\n'
                '      "accuracy": 1.0\n'
                "    },\n"
                '    "D2": {\n'
                '      "name": "Feasibility",\n'
                '      "correct": 1,\n'
                '      "total": 1,\n'
                '      "accuracy": 1.0\n'
                "    },\n"
                '    "D3": {\n'
                '      "name": "Significance",\n'
                '      "correct": 1,\n'
                '      "total": 1,\n'
                '      "accuracy": 1.0\n'
                "    },\n"
                '    "D4": {\n'
                '      "name": "Specificity",\n'
                '      "correct": 1,\n'
                '      "total": 1,\n'
                '      "accuracy": 1.0\n'
                "    }\n"
                "  },\n"
                '  "macro_average": 1.0\n'
                "}\n"
            ).encode("utf-8"),
        )
        self.assertEqual(
            metrics["dimensions"],
            {
                dimension: {
                    "name": name,
                    "correct": 1,
                    "total": 1,
                    "accuracy": 1.0,
                }
                for dimension, name in DIMENSIONS.items()
            },
        )

    def test_repeated_content_is_compared_to_every_human_annotation(self) -> None:
        first = record("duplicate", {"D0": "A", "D1": "B", "D2": "B", "D3": "B", "D4": "B"})
        second = record("duplicate", {"D0": "B", "D1": "B", "D2": "B", "D3": "B", "D4": "B"})
        predicted_labels = {"D0": "A", "D1": "B", "D2": "B", "D3": "B", "D4": "B"}
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            data = self.write_data(directory_path, [first, second])
            predictions = self.write_predictions(directory_path, [prediction(first, predicted_labels)])
            result = self.run_cli("--data", str(data), "--predictions", str(predictions))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines()[0:6], [
            "Prediction tasks: 1",
            "Source judge tasks: 1",
            "Matched predictions: 1",
            "Matched human annotations: 2 / 2",
            "Task coverage: 100.00%",
            "Annotation coverage: 100.00%",
        ])
        self.assertIn("D0 (Overall Quality): 50.00% (1/2)", result.stdout)
        for dimension, name in list(DIMENSIONS.items())[1:]:
            self.assertIn(f"{dimension} ({name}): 100.00% (2/2)", result.stdout)
        self.assertIn("Macro average: 90.00%", result.stdout)

    def test_partial_predictions_report_task_and_annotation_coverage(self) -> None:
        first = record("first")
        second = record("second")
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            data = self.write_data(directory_path, [first, second])
            predictions = self.write_predictions(directory_path, [prediction(first, first["dimension_results"])])
            result = self.run_cli("--data", str(data), "--predictions", str(predictions))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines()[0:6], [
            "Prediction tasks: 1",
            "Source judge tasks: 2",
            "Matched predictions: 1",
            "Matched human annotations: 1 / 2",
            "Task coverage: 50.00%",
            "Annotation coverage: 50.00%",
        ])
        self.assertIn("Macro average: 100.00%", result.stdout)

    def test_invalid_prediction_inputs_fail_cleanly_with_path_and_line(self) -> None:
        source_record = record("valid")
        valid = prediction(source_record, source_record["dimension_results"])
        valid_id = valid["record_id"]
        labels = source_record["dimension_results"]
        missing_dimensions = {"record_id": valid_id, "dimension_results": {"D0": "A"}}
        extra_dimensions = {"record_id": valid_id, "dimension_results": {**labels, "D5": "A"}}
        nonstring_label = {"record_id": valid_id, "dimension_results": {**labels, "D0": 1}}
        invalid_label = {"record_id": valid_id, "dimension_results": {**labels, "D0": "invalid"}}
        unknown = dict(valid)
        unknown["record_id"] = "0" * 64
        cases: dict[str, bytes] = {
            "duplicate": (json.dumps(valid) + "\n" + json.dumps(valid) + "\n").encode(),
            "duplicate_top_level_key": (
                b'{"record_id":"' + valid_id.encode() + b'","record_id":"' + valid_id.encode()
                + b'","dimension_results":{"D0":"A","D1":"A","D2":"A","D3":"A","D4":"A"}}\n'
            ),
            "duplicate_nested_key": (
                b'{"record_id":"' + valid_id.encode()
                + b'","dimension_results":{"D0":"A","D0":"B","D1":"A","D2":"A","D3":"A","D4":"A"}}\n'
            ),
            "non_object": b"[]\n",
            "missing_record_id": json.dumps({"dimension_results": labels}).encode() + b"\n",
            "missing_dimension_results": json.dumps({"record_id": valid_id}).encode() + b"\n",
            "non_object_dimension_results": json.dumps({"record_id": valid_id, "dimension_results": []}).encode() + b"\n",
            "nonstring_id": json.dumps({"record_id": 1, "dimension_results": labels}).encode() + b"\n",
            "short_id": json.dumps({"record_id": "a" * 63, "dimension_results": labels}).encode() + b"\n",
            "nonhex_id": json.dumps({"record_id": "g" * 64, "dimension_results": labels}).encode() + b"\n",
            "uppercase_id": json.dumps({"record_id": "A" * 64, "dimension_results": labels}).encode() + b"\n",
            "missing_dimensions": json.dumps(missing_dimensions).encode() + b"\n",
            "extra_dimensions": json.dumps(extra_dimensions).encode() + b"\n",
            "nonstring_label": json.dumps(nonstring_label).encode() + b"\n",
            "invalid_label": json.dumps(invalid_label).encode() + b"\n",
            "nan": (
                b'{"record_id":"' + valid_id.encode() + b'","dimension_results":'
                b'{"D0":NaN,"D1":"A","D2":"A","D3":"A","D4":"A"}}\n'
            ),
            "infinity": (
                b'{"record_id":"' + valid_id.encode() + b'","dimension_results":'
                b'{"D0":Infinity,"D1":"A","D2":"A","D3":"A","D4":"A"}}\n'
            ),
            "negative_infinity": (
                b'{"record_id":"' + valid_id.encode() + b'","dimension_results":'
                b'{"D0":-Infinity,"D1":"A","D2":"A","D3":"A","D4":"A"}}\n'
            ),
            "malformed": b"{not json}\n",
            "deeply_nested": b"[" * 1100 + b"]" * 1100 + b"\n",
            "later_invalid_utf8": json.dumps(valid).encode() + b"\n\xff\n",
            "empty": b"\n\n",
            "unknown": json.dumps(unknown).encode() + b"\n",
        }
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            data = self.write_data(directory_path, [source_record])
            for name, contents in cases.items():
                with self.subTest(name=name):
                    prediction_path = directory_path / f"{name}.jsonl"
                    prediction_path.write_bytes(contents)
                    result = self.run_cli("--data", str(data), "--predictions", str(prediction_path))
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(str(prediction_path), result.stderr)
                    expected_line = 2 if name in {"duplicate", "later_invalid_utf8"} else 1
                    self.assertIn(f"line {expected_line}", result.stderr)
                    if name in {"nan", "infinity", "negative_infinity"}:
                        self.assertIn("invalid JSON constant", result.stderr)
                    self.assertNotIn("Traceback", result.stderr)

    def test_output_direct_aliases_and_late_failures_preserve_existing_output(self) -> None:
        source_record = record("valid")
        valid = prediction(source_record, source_record["dimension_results"])
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            data = self.write_data(directory_path, [source_record])
            predictions = self.write_predictions(directory_path, [valid])
            original_data_contents = data.read_bytes()
            original_prediction_contents = predictions.read_bytes()
            output = directory_path / "output.json"
            output.write_text("preserve me", encoding="utf-8")
            malformed_source = directory_path / "malformed.json"
            malformed_source.write_text(json.dumps([source_record])[:-1], encoding="utf-8")
            late_source = self.run_cli(
                "--data", str(malformed_source), "--predictions", str(predictions), "--output", str(output)
            )
            unknown = dict(valid)
            unknown["record_id"] = "0" * 64
            unknown_predictions = self.write_predictions(directory_path, [unknown], "unknown.jsonl")
            late_prediction = self.run_cli(
                "--data", str(data), "--predictions", str(unknown_predictions), "--output", str(output)
            )
            same_path = self.run_cli(
                "--data", str(data), "--predictions", str(predictions), "--output", str(data)
            )
            prediction_direct = self.run_cli(
                "--data", str(data), "--predictions", str(predictions), "--output", str(predictions)
            )
            contents = output.read_text(encoding="utf-8")
            data_contents = data.read_bytes()
            prediction_contents = predictions.read_bytes()

        for result in (
            late_source,
            late_prediction,
            same_path,
            prediction_direct,
        ):
            with self.subTest(arguments=result.args):
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(contents, "preserve me")
        self.assertEqual(data_contents, original_data_contents)
        self.assertEqual(prediction_contents, original_prediction_contents)

    def test_output_hard_link_aliases_preserve_every_input(self) -> None:
        source_record = record("valid")
        valid = prediction(source_record, source_record["dimension_results"])
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            data = self.write_data(directory_path, [source_record])
            predictions = self.write_predictions(directory_path, [valid])
            data_contents = data.read_bytes()
            prediction_contents = predictions.read_bytes()
            data_alias = directory_path / "data-alias.json"
            prediction_alias = directory_path / "prediction-alias.json"
            try:
                os.link(data, data_alias)
                os.link(predictions, prediction_alias)
            except OSError as error:
                self.skipTest(f"hard links are unsupported: {error}")
            data_result = self.run_cli(
                "--data", str(data), "--predictions", str(predictions), "--output", str(data_alias)
            )
            prediction_result = self.run_cli(
                "--data", str(data), "--predictions", str(predictions), "--output", str(prediction_alias)
            )
            data_after = data.read_bytes()
            predictions_after = predictions.read_bytes()
            data_alias_contents = data_alias.read_bytes()
            prediction_alias_contents = prediction_alias.read_bytes()

        for result in (data_result, prediction_result):
            with self.subTest(arguments=result.args):
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(data_after, data_contents)
        self.assertEqual(predictions_after, prediction_contents)
        self.assertEqual(data_alias_contents, data_contents)
        self.assertEqual(prediction_alias_contents, prediction_contents)

    def test_print_failure_preserves_existing_metrics_output(self) -> None:
        source_record = record("valid")
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            data = self.write_data(directory_path, [source_record])
            predictions = self.write_predictions(
                directory_path, [prediction(source_record, source_record["dimension_results"])]
            )
            output = directory_path / "metrics.json"
            output.write_text("preserve me", encoding="utf-8")
            module = load_score_module()

            def fail_print(_: object) -> None:
                raise BrokenPipeError("simulated closed stdout")

            module.print_metrics = fail_print
            with contextlib.redirect_stderr(io.StringIO()):
                result = module.main(["--data", str(data), "--predictions", str(predictions), "--output", str(output)])
            contents = output.read_text(encoding="utf-8")

        self.assertEqual(result, 2)
        self.assertEqual(contents, "preserve me")

    def test_publish_permission_error_preserves_output_and_cleans_staged_file(self) -> None:
        source_record = record("valid")
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            data = self.write_data(directory_path, [source_record])
            predictions = self.write_predictions(
                directory_path, [prediction(source_record, source_record["dimension_results"])]
            )
            output = directory_path / "metrics.json"
            output.write_text("preserve me", encoding="utf-8")
            module = load_score_module()

            def fail_replace(_: object, __: object) -> None:
                raise PermissionError("simulated blocked publish")

            with mock.patch.object(module.os, "replace", side_effect=fail_replace):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    result = module.main(
                        ["--data", str(data), "--predictions", str(predictions), "--output", str(output)]
                    )
            contents = output.read_text(encoding="utf-8")
            staged = list(directory_path.glob(".metrics.json.*.tmp"))

        self.assertEqual(result, 2)
        self.assertEqual(contents, "preserve me")
        self.assertEqual(staged, [])

    def test_module_imports_with_stringio_streams_and_exposes_typed_results(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            module = load_score_module()

        self.assertTrue(typing.is_typeddict(module.ValidatedPrediction))
        self.assertTrue(typing.is_typeddict(module.ScoreMetrics))
        self.assertTrue(issubclass(module.PredictionError, PreferenceDataError))
        self.assertEqual(typing.get_type_hints(module.read_predictions)["return"], tuple[dict[str, module.ValidatedPrediction], dict[str, int]])
        self.assertEqual(typing.get_type_hints(module.score_predictions)["return"], module.ScoreMetrics)

    def test_unicode_metadata_and_paths_work_from_another_cwd_under_legacy_encoding(self) -> None:
        labels = {dimension: "BothBad" for dimension in DIMENSIONS}
        source_record = record("中文提示 🚀", labels)
        task = prediction(source_record, labels)
        task["metadata"] = {"note": "判决 😀"}
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as elsewhere:
            directory_path = Path(directory)
            data = self.write_data(directory_path, [source_record], "数据 🚀.json")
            predictions = self.write_predictions(directory_path, [task], "预测 😀.jsonl")
            output = directory_path / "指标 😀.json"
            result = self.run_cli(
                "--data", str(data), "--predictions", str(predictions), "--output", str(output), cwd=Path(elsewhere)
            )
            metrics = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Macro average: 100.00%", result.stdout)
        self.assertEqual(metrics["macro_average"], 1.0)


if __name__ == "__main__":
    unittest.main()
