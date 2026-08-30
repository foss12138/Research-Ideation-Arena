"""Tests for the reproducible leaderboard command."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scripts import reproduce_leaderboard as leaderboard
from utils.bt_model import BradleyTerryModel


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = ROOT / "examples" / "preference_sample.json"
SCRIPT_PATH = ROOT / "scripts" / "reproduce_leaderboard.py"


def make_record(
    a: str = "Alpha",
    b: str = "Beta",
    result: str = "A",
) -> dict[str, object]:
    return {
        "query_text": "prompt",
        "agent_a_name": a,
        "agent_b_name": b,
        "response_a": "answer a",
        "response_b": "answer b",
        "dimension_results": {dimension: result for dimension in leaderboard.DIMENSIONS},
    }


def write_records(directory: Path, records: object, name: str = "records.json") -> Path:
    path = directory / name
    path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    return path


class ReproduceLeaderboardTests(unittest.TestCase):
    def run_cli(self, *args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT_PATH), *args],
            cwd=cwd or ROOT,
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=False,
        )

    def test_script_and_json_use_the_exact_paper_dimension_names(self) -> None:
        expected_dimensions = {
            "D0": "Overall Quality",
            "D1": "Novelty",
            "D2": "Feasibility",
            "D3": "Significance",
            "D4": "Specificity",
        }
        self.assertEqual(dict(leaderboard.DIMENSIONS), expected_dimensions)

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            data = write_records(directory, [make_record()])
            for dimension, name in expected_dimensions.items():
                with self.subTest(dimension=dimension):
                    output = directory / f"{dimension}.json"
                    completed = self.run_cli("--data", str(data), "--dimension", dimension, "--n-bootstrap", "0", "--output", str(output))
                    self.assertEqual(completed.returncode, 0, completed.stderr)
                    self.assertIn(f"Dimension: {dimension} ({name})", completed.stdout)
                    payload = json.loads(output.read_text(encoding="utf-8"))
                    self.assertEqual((payload["dimension"], payload["dimension_name"]), (dimension, name))

    def test_parser_protocol_defaults_and_no_tie_parameter(self) -> None:
        defaults = leaderboard.parse_args([])

        self.assertEqual(defaults.dimension, "D0")
        self.assertEqual(defaults.n_bootstrap, 1000)
        self.assertEqual(defaults.random_seed, 42)
        self.assertGreater(defaults.regularization, 0)
        self.assertEqual(Path(defaults.data).resolve(), SAMPLE_PATH.resolve())
        self.assertIsNone(defaults.output)
        self.assertFalse(hasattr(defaults, "tie_param"))
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as context:
                leaderboard.parse_args(["--tie-param", "0.5"])
        self.assertEqual(context.exception.code, 2)

    def test_script_uses_centered_paper_elo_scale(self) -> None:
        captured: dict[str, float] = {}

        class ControlledModel:
            def __init__(self, **_: object) -> None:
                pass

            def fit(self, *_: object, **__: object) -> "ControlledModel":
                return self

            def get_ratings(self, *, scale: float, base: float) -> dict[int, dict[str, float]]:
                captured.update(scale=scale, base=base)
                return {
                    0: {"rating": base - scale, "beta": -1.0},
                    1: {"rating": base + scale, "beta": 1.0},
                }

        battles = [make_record("Alpha", "Beta", "A")]
        slim_battles = [
            {"agent_a_name": battle["agent_a_name"], "agent_b_name": battle["agent_b_name"], "result": battle["dimension_results"]["D0"]}
            for battle in battles
        ]
        with mock.patch("scripts.reproduce_leaderboard.BradleyTerryModel", ControlledModel):
            ratings = leaderboard.fit_ratings(slim_battles)

        expected_scale = 400.0 / math.log(10)
        self.assertEqual(captured, {"scale": expected_scale, "base": 1000.0})
        self.assertAlmostEqual((float(ratings["Alpha"]["rating"]) + float(ratings["Beta"]["rating"])) / 2, 1000.0)
        self.assertAlmostEqual(float(ratings["Beta"]["rating"]) - 1000.0, expected_scale)

    def test_real_connected_three_system_fit_is_centered_in_beta_and_elo(self) -> None:
        comparisons = [
            (0, 1, "A", 1.0),
            (0, 1, "A", 1.0),
            (1, 2, "A", 1.0),
            (1, 2, "A", 1.0),
            (2, 0, "A", 1.0),
            (0, 2, "A", 1.0),
        ]
        model = BradleyTerryModel(tie_param=0.0, regularization=0.001).fit(comparisons)
        ratings = model.get_ratings(scale=400.0 / math.log(10), base=1000.0)

        self.assertIsNotNone(model.beta)
        self.assertAlmostEqual(float(np.mean(model.beta)), 0.0, places=12)
        self.assertAlmostEqual(
            float(np.mean([rating["rating"] for rating in ratings.values()])),
            1000.0,
            places=10,
        )

    def test_bootstrap_uses_replacement_and_percentile_summary(self) -> None:
        battles = [
            {"agent_a_name": "Alpha", "agent_b_name": "Beta", "result": "A"},
            {"agent_a_name": "Alpha", "agent_b_name": "Beta", "result": "B"},
        ]
        draws = iter((np.array([0, 0]), np.array([1, 1]), np.array([0, 1]), np.array([1, 0])))
        case = self

        class FakeRng:
            def integers(self, low: int, high: int, size: int) -> np.ndarray:
                case.assertEqual((low, high, size), (0, 2, 2))
                return next(draws)

        def fake_fit(sample: list[dict[str, str]], **_: object) -> dict[str, dict[str, float | int]]:
            results = tuple(row["result"] for row in sample)
            alpha_rating = {("A", "A"): 1300.0, ("B", "B"): 900.0}.get(results, 1100.0)
            return {
                "Alpha": {"rating": alpha_rating, "battles": 2, "wins": 0, "losses": 0, "draws": 0},
                "Beta": {"rating": 2000.0 - alpha_rating, "battles": 2, "wins": 0, "losses": 0, "draws": 0},
            }

        with mock.patch("scripts.reproduce_leaderboard.np.random.default_rng", return_value=FakeRng()), mock.patch("scripts.reproduce_leaderboard.fit_ratings", side_effect=fake_fit):
            rankings = leaderboard.build_rankings(battles, n_bootstrap=4, random_seed=7, regularization=0.001)

        alpha = next(row for row in rankings if row["system"] == "Alpha")
        self.assertEqual(alpha["rating"], 1100.0)
        self.assertEqual(alpha["ci_low"], 915.0)
        self.assertEqual(alpha["ci_high"], 1285.0)

    def test_equal_ratings_break_ties_by_system_name(self) -> None:
        battles = [{"agent_a_name": "Zulu", "agent_b_name": "Alpha", "result": "Tie"}]

        def equal_ratings(_: list[dict[str, str]], **__: object) -> dict[str, dict[str, float | int]]:
            return {
                "Alpha": {"rating": 1000.0, "battles": 1, "wins": 0, "losses": 0, "draws": 1},
                "Zulu": {"rating": 1000.0, "battles": 1, "wins": 0, "losses": 0, "draws": 1},
            }

        with mock.patch("scripts.reproduce_leaderboard.fit_ratings", side_effect=equal_ratings):
            rankings = leaderboard.build_rankings(battles, n_bootstrap=0, random_seed=42, regularization=0.001)

        self.assertEqual([(row["rank"], row["system"]) for row in rankings], [(1, "Alpha"), (2, "Zulu")])

    def test_sample_d0_point_estimate_ranks_gpt_above_claude_with_stats(self) -> None:
        completed = self.run_cli("--data", str(SAMPLE_PATH), "--n-bootstrap", "0")

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("Dimension: D0 (Overall Quality)", completed.stdout)
        self.assertIn("Annotations: 1", completed.stdout)
        self.assertIn("Bootstrap samples: 0", completed.stdout)
        self.assertIn("Point Elo", completed.stdout)
        self.assertLess(completed.stdout.index("GPT-5.1"), completed.stdout.index("Claude Sonnet 4.5"))
        self.assertIn("1 | GPT-5.1", completed.stdout)
        self.assertIn("1 | 0 | 0", completed.stdout)

    def test_tie_and_bothbad_are_full_weight_equivalent_draws(self) -> None:
        tie = [make_record(result="A"), make_record(result="Tie")]
        both_bad = [make_record(result="A"), make_record(result="BothBad")]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            tie_ratings = leaderboard.fit_ratings(leaderboard.load_battles(write_records(directory, tie)))
            bad_ratings = leaderboard.fit_ratings(leaderboard.load_battles(write_records(directory, both_bad, "bad.json")))

        self.assertEqual(tie_ratings, bad_ratings)
        self.assertEqual(tie_ratings["Alpha"]["draws"], 1)
        self.assertEqual(tie_ratings["Beta"]["draws"], 1)

    def test_bt_model_treats_bothbad_exactly_like_tie(self) -> None:
        tie_model = BradleyTerryModel().fit([(0, 1, "A", 1.0), (0, 1, "Tie", 1.0)])
        bad_model = BradleyTerryModel().fit([(0, 1, "A", 1.0), (0, 1, "BothBad", 1.0)])

        self.assertEqual(tie_model.beta.tolist(), bad_model.beta.tolist())

    def test_bootstrap_is_seed_deterministic_and_single_sample_is_finite(self) -> None:
        records = [make_record("Alpha", "Beta", "A"), make_record("Gamma", "Alpha", "B")]
        with tempfile.TemporaryDirectory() as temporary:
            battles = leaderboard.load_battles(write_records(Path(temporary), records))
        first = leaderboard.build_rankings(battles, n_bootstrap=1, random_seed=7, regularization=0.001)
        second = leaderboard.build_rankings(battles, n_bootstrap=1, random_seed=7, regularization=0.001)

        self.assertEqual(first, second)
        for item in first:
            self.assertTrue(all(isinstance(item[key], float) for key in ("rating", "ci_low", "ci_high", "std")))
            self.assertTrue(all(math.isfinite(item[key]) for key in ("rating", "ci_low", "ci_high", "std")))

    def test_invalid_inputs_are_clean_usage_errors(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            empty = write_records(directory, [])
            one_system = write_records(directory, [make_record("Only", "Only")], "one.json")
            malformed = write_records(directory, [{"agent_a_name": "A"}], "malformed.json")
            missing = directory / "missing.json"
            cases = [
                ("--dimension", "DX"),
                ("--n-bootstrap", "-1"),
                ("--regularization", "0"),
                ("--data", str(empty)),
                ("--data", str(one_system)),
                ("--data", str(malformed)),
                ("--data", str(missing)),
            ]
            for args in cases:
                with self.subTest(args=args):
                    completed = self.run_cli(*args)
                    self.assertEqual(completed.returncode, 2)
                    self.assertNotIn("Traceback", completed.stderr)

    def test_json_output_schema_is_deterministic_and_omits_unneeded_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            data = write_records(directory, [make_record("Å", "中", "A"), make_record("Å", "中", "Tie")])
            output = directory / "ranking.json"
            command = ("--data", str(data), "--n-bootstrap", "1", "--output", str(output))
            self.assertEqual(self.run_cli(*command).returncode, 0)
            first_bytes = output.read_bytes()
            self.assertEqual(self.run_cli(*command).returncode, 0)
            self.assertEqual(first_bytes, output.read_bytes())
            self.assertTrue(first_bytes.endswith(b"\n"))
            self.assertFalse(first_bytes.endswith(b"\n\n"))
            payload = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(set(payload), {"source", "dimension", "dimension_name", "annotation_count", "system_count", "n_bootstrap", "seed", "tie_handling", "rankings"})
        self.assertEqual(payload["dimension_name"], "Overall Quality")
        self.assertTrue(payload["rankings"])
        self.assertNotIn("elo_distribution", json.dumps(payload))
        self.assertEqual(set(payload["rankings"][0]), {"rank", "system", "rating", "battles", "wins", "losses", "draws", "ci_low", "ci_high"})

    def test_point_only_json_omits_confidence_intervals(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            data = write_records(directory, [make_record()])
            output = directory / "ranking.json"
            self.assertEqual(self.run_cli("--data", str(data), "--n-bootstrap", "0", "--output", str(output)).returncode, 0)
            payload = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(set(payload["rankings"][0]), {"rank", "system", "rating", "battles", "wins", "losses", "draws"})

    def test_output_alias_and_failures_preserve_existing_file_and_cleanup_temp(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            data = write_records(directory, [make_record()])
            original = data.read_bytes()
            alias_result = self.run_cli("--data", str(data), "--output", str(data))
            self.assertEqual(alias_result.returncode, 2)
            self.assertEqual(data.read_bytes(), original)

            hard_link = directory / "data-hard-link.json"
            os.link(data, hard_link)
            hard_link_result = self.run_cli("--data", str(data), "--output", str(hard_link))
            self.assertEqual(hard_link_result.returncode, 2)
            self.assertEqual(data.read_bytes(), original)

            output = directory / "output.json"
            output.write_text("old", encoding="utf-8")
            args = leaderboard.parse_args(["--data", str(data), "--n-bootstrap", "0", "--output", str(output)])
            with mock.patch("scripts.reproduce_leaderboard.Path.replace", side_effect=OSError("replace failed")):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(leaderboard.run(args), 2)
            self.assertEqual(output.read_text(encoding="utf-8"), "old")
            self.assertEqual(list(directory.glob(".output.json.*.tmp")), [])

    def test_print_failure_preserves_output_and_no_temp_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            data = write_records(directory, [make_record()])
            output = directory / "output.json"
            output.write_text("old", encoding="utf-8")
            args = leaderboard.parse_args(["--data", str(data), "--n-bootstrap", "0", "--output", str(output)])
            with mock.patch("sys.stdout.write", side_effect=OSError("print failed")):
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(leaderboard.run(args), 2)
            self.assertEqual(output.read_text(encoding="utf-8"), "old")
            self.assertEqual(list(directory.glob(".output.json.*.tmp")), [])

    def test_runs_from_another_working_directory_with_unicode_names(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            data = write_records(directory, [make_record("模型甲", "Model β")])
            completed = self.run_cli("--data", str(data), "--n-bootstrap", "0", cwd=directory)

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("模型甲", completed.stdout)
        self.assertIn("Model β", completed.stdout)


if __name__ == "__main__":
    unittest.main()
