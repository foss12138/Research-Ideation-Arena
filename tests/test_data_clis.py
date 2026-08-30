"""End-to-end tests for the preference-data command line tools."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
from pathlib import Path

from utils.preference_data import DIMENSIONS, stable_record_id


REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = REPO_ROOT / "examples" / "preference_sample.json"
INSPECT = REPO_ROOT / "scripts" / "inspect_preferences.py"
PREPARE = REPO_ROOT / "scripts" / "prepare_judge_input.py"


def record(query: str, label: str = "A") -> dict[str, object]:
    return {
        "query_text": query,
        "agent_a_name": "Agent A",
        "agent_b_name": "Agent B",
        "response_a": "Response A",
        "response_b": "Response B",
        "dimension_results": {dimension: label for dimension in DIMENSIONS},
    }


class PreferenceCliTests(unittest.TestCase):
    def run_cli(self, script: Path, *args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        environment = os.environ.copy()
        environment["PYTHONIOENCODING"] = "ascii:strict"
        return subprocess.run(
            [sys.executable, str(script), *args],
            cwd=cwd,
            text=True,
            encoding="utf-8",
            env=environment,
            capture_output=True,
            check=False,
        )

    def test_inspect_sample_reports_counts_from_any_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_cli(INSPECT, cwd=Path(directory))

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Preference records: 1", result.stdout)
        self.assertIn("Unique judge tasks: 1", result.stdout)
        self.assertIn("Repeated annotation rows: 0", result.stdout)
        self.assertIn("Systems: 2", result.stdout)
        expected_dimension_lines = [
            "D0 (Overall Quality): A=1, B=0, Tie=0, BothBad=0",
            "D1 (Novelty): A=0, B=0, Tie=1, BothBad=0",
            "D2 (Feasibility): A=0, B=1, Tie=0, BothBad=0",
            "D3 (Significance): A=1, B=0, Tie=0, BothBad=0",
            "D4 (Specificity): A=0, B=0, Tie=1, BothBad=0",
        ]
        self.assertEqual(result.stdout.splitlines()[4:9], expected_dimension_lines)

    def test_inspect_show_truncates_responses_without_changing_source(self) -> None:
        original = record("long responses")
        original["response_a"] = "a" * 241
        original["response_b"] = "b" * 500
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "data.json"
            data.write_text(json.dumps([original]), encoding="utf-8")
            result = self.run_cli(INSPECT, "--data", str(data), "--show", "1")
            after = json.loads(data.read_text(encoding="utf-8"))

        self.assertEqual(result.returncode, 0, result.stderr)
        shown = json.loads(result.stdout[result.stdout.index("[\n") :])
        self.assertEqual(len(shown[0]["response_a"]), 240)
        self.assertEqual(len(shown[0]["response_b"]), 240)
        self.assertTrue(shown[0]["response_a"].endswith("…"))
        self.assertTrue(shown[0]["response_b"].endswith("…"))
        self.assertEqual(after, [original])

    def test_invalid_numeric_arguments_fail_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out.jsonl"
            negative_show = self.run_cli(INSPECT, "--show", "-1")
            zero_limit = self.run_cli(PREPARE, "--output", str(output), "--limit", "0")
            negative_limit = self.run_cli(PREPARE, "--output", str(output), "--limit", "-3")

        for result in (negative_show, zero_limit, negative_limit):
            with self.subTest(arguments=result.args):
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("Traceback", result.stderr)

    def test_prepare_sample_writes_label_free_task(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested" / "tasks.jsonl"
            result = self.run_cli(PREPARE, "--output", str(output), cwd=Path(directory))
            lines = output.read_text(encoding="utf-8").splitlines()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(lines), 1)
        task = json.loads(lines[0])
        self.assertEqual(
            set(task),
            {"record_id", "query_text", "agent_a_name", "agent_b_name", "response_a", "response_b"},
        )
        self.assertNotIn("dimension_results", task)
        self.assertEqual(task["record_id"], stable_record_id(json.loads(SAMPLE_PATH.read_text())[0]))
        self.assertIn("Source annotation rows: 1", result.stdout)
        self.assertIn("Unique judge tasks: 1", result.stdout)
        self.assertIn("Repeated annotation rows skipped: 0", result.stdout)
        self.assertIn(f"Wrote 1 judge tasks to {output}", result.stdout)

    def test_prepare_deduplicates_content_and_limits_unique_tasks(self) -> None:
        duplicate_a = record("duplicate", "A")
        duplicate_b = record("duplicate", "BothBad")
        unique = record("unique", "Tie")
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "data.json"
            output = Path(directory) / "tasks.jsonl"
            limited = Path(directory) / "limited.jsonl"
            data.write_text(json.dumps([duplicate_a, duplicate_b, unique]), encoding="utf-8")
            result = self.run_cli(PREPARE, "--data", str(data), "--output", str(output))
            limited_result = self.run_cli(
                PREPARE, "--data", str(data), "--output", str(limited), "--limit", "1"
            )

            tasks = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            limited_tasks = [json.loads(line) for line in limited.read_text(encoding="utf-8").splitlines()]

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(tasks), 2)
        self.assertEqual(result.stdout.splitlines(), [
            "Source annotation rows: 3",
            "Unique judge tasks: 2",
            "Repeated annotation rows skipped: 1",
            f"Wrote 2 judge tasks to {output}",
        ])
        self.assertEqual(limited_result.returncode, 0, limited_result.stderr)
        self.assertEqual(len(limited_tasks), 1)
        self.assertEqual(limited_result.stdout.splitlines(), [
            "Source annotation rows: 3",
            "Unique judge tasks: 2",
            "Repeated annotation rows skipped: 1",
            f"Wrote 1 judge tasks to {limited}",
        ])

    def test_clis_use_utf8_for_chinese_and_emoji(self) -> None:
        unicode_record = record("中文提示 🚀")
        unicode_record["response_a"] = "来自系统甲的回答 😊"
        unicode_record["response_b"] = "来自系统乙的回答 🌟"
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            data = directory_path / "unicode.json"
            output = directory_path / "judge.jsonl"
            data.write_text(json.dumps([unicode_record], ensure_ascii=False), encoding="utf-8")
            inspected = self.run_cli(INSPECT, "--data", str(data), "--show", "1")
            exported = self.run_cli(PREPARE, "--data", str(data), "--output", str(output))
            jsonl = output.read_text(encoding="utf-8")

        self.assertEqual(inspected.returncode, 0, inspected.stderr)
        self.assertIn("中文提示 🚀", inspected.stdout)
        self.assertIn("来自系统甲的回答 😊", inspected.stdout)
        self.assertEqual(exported.returncode, 0, exported.stderr)
        self.assertIn("中文提示 🚀", jsonl)
        self.assertIn("来自系统乙的回答 🌟", jsonl)
        self.assertNotIn("\\u4e2d", jsonl)

    def test_prepare_rejects_hard_linked_input_and_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            data = directory_path / "input.json"
            alias = directory_path / "output.jsonl"
            original = json.dumps([record("hard link")])
            data.write_text(original, encoding="utf-8")
            try:
                os.link(data, alias)
            except OSError as error:
                self.skipTest(f"hard links are unsupported: {error}")

            result = self.run_cli(PREPARE, "--data", str(data), "--output", str(alias))
            data_contents = data.read_text(encoding="utf-8")
            alias_contents = alias.read_text(encoding="utf-8")

        self.assertEqual(result.returncode, 2)
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(data_contents, original)
        self.assertEqual(alias_contents, original)

    def test_prepare_does_not_retain_full_unique_task_contents(self) -> None:
        spec = importlib.util.spec_from_file_location("prepare_judge_input_test", PREPARE)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        response = "x" * (256 * 1024)
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            data = directory_path / "large.json"
            output = directory_path / "tasks.jsonl"
            with data.open("w", encoding="utf-8") as stream:
                stream.write("[")
                for index in range(40):
                    if index:
                        stream.write(",")
                    large_record = record(f"unique-{index}")
                    large_record["response_a"] = f"{index}:{response}"
                    json.dump(large_record, stream)
                stream.write("]")

            tracemalloc.start()
            try:
                source_rows, unique_tasks, repeated_rows, written_tasks = module.export_tasks(
                    data, output, None
                )
                _, peak_bytes = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()

        self.assertEqual((source_rows, unique_tasks, repeated_rows, written_tasks), (40, 40, 0, 40))
        self.assertLess(peak_bytes, 6 * 1024 * 1024)

    def test_user_data_errors_leave_no_partial_output_or_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            malformed = directory_path / "broken.json"
            malformed.write_text("[{", encoding="utf-8")
            output = directory_path / "output.jsonl"
            output.write_text("keep me\n", encoding="utf-8")
            malformed_result = self.run_cli(
                PREPARE, "--data", str(malformed), "--output", str(output)
            )
            same_path = directory_path / "same.json"
            same_path.write_text(json.dumps([record("same")]), encoding="utf-8")
            same_result = self.run_cli(PREPARE, "--data", str(same_path), "--output", str(same_path))

            output_contents = output.read_text(encoding="utf-8")
            same_contents = same_path.read_text(encoding="utf-8")

        for result in (malformed_result, same_result):
            with self.subTest(arguments=result.args):
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(output_contents, "keep me\n")
        self.assertEqual(same_contents, json.dumps([record("same")]))
