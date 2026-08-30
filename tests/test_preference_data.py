"""Tests for streaming preference-data utilities."""

from __future__ import annotations

import copy
import json
import tempfile
import unicodedata
import unittest
from collections.abc import Iterator
from pathlib import Path
from typing import get_type_hints

from utils.preference_data import (
    DIMENSIONS,
    JudgeTask,
    PreferenceDataError,
    PreferenceRecord,
    REQUIRED_FIELDS,
    iter_preferences,
    make_judge_task,
    stable_record_id,
    validate_preference,
)


SAMPLE_PATH = Path(__file__).resolve().parents[1] / "examples" / "preference_sample.json"
IDENTITY_FIELDS = (
    "query_text",
    "agent_a_name",
    "agent_b_name",
    "response_a",
    "response_b",
)
SAMPLE_RECORD_ID = "8df479dd217b9a116cf740c8c6b625e3ffddb5f821aec50547f61b532279a96e"


def make_record(**overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "query_text": "A research prompt",
        "agent_a_name": "Agent A",
        "agent_b_name": "Agent B",
        "response_a": "First proposed idea",
        "response_b": "Second proposed idea",
        "dimension_results": {
            "D0": "A",
            "D1": "B",
            "D2": "Tie",
            "D3": "BothBad",
            "D4": "A",
        },
    }
    record.update(overrides)
    return record


class PreferenceDataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.record = make_record()

    def test_dimensions_are_read_only(self) -> None:
        original = DIMENSIONS["D0"]
        try:
            DIMENSIONS["D0"] = "Changed"  # type: ignore[index]
        except TypeError:
            return
        DIMENSIONS["D0"] = original  # type: ignore[index]
        self.fail("DIMENSIONS must be read-only")

    def test_required_fields_is_the_public_schema_tuple(self) -> None:
        self.assertEqual(REQUIRED_FIELDS, (*IDENTITY_FIELDS, "dimension_results"))

    def test_streams_bundled_record_with_golden_content_id(self) -> None:
        records = list(iter_preferences(SAMPLE_PATH))

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["agent_a_name"], "GPT-5.1")
        self.assertEqual(stable_record_id(records[0]), SAMPLE_RECORD_ID)

    def test_stable_record_id_is_a_lowercase_sha256_hex_digest(self) -> None:
        record_id = stable_record_id(self.record)

        self.assertRegex(record_id, r"^[0-9a-f]{64}$")
        self.assertEqual(record_id, stable_record_id(copy.deepcopy(self.record)))

    def test_changing_each_identity_field_changes_content_id(self) -> None:
        original_id = stable_record_id(self.record)

        for field in IDENTITY_FIELDS:
            with self.subTest(field=field):
                changed = copy.deepcopy(self.record)
                changed[field] = f"{changed[field]} changed"
                self.assertNotEqual(stable_record_id(changed), original_id)

    def test_stable_record_id_ignores_labels_and_unrelated_fields(self) -> None:
        changed = copy.deepcopy(self.record)
        changed["dimension_results"] = {dimension: "BothBad" for dimension in DIMENSIONS}
        changed["annotation_source"] = "second pass"

        self.assertEqual(stable_record_id(self.record), stable_record_id(changed))

    def test_stable_record_id_preserves_exact_unicode_and_newlines(self) -> None:
        nfc = make_record(query_text="Caf\u00e9\nquestion")
        nfd = make_record(query_text="Cafe\u0301\nquestion")

        self.assertEqual(
            unicodedata.normalize("NFC", nfc["query_text"]),
            unicodedata.normalize("NFC", nfd["query_text"]),
        )
        self.assertNotEqual(stable_record_id(nfc), stable_record_id(nfd))

    def test_stable_record_id_distinguishes_lf_and_crlf(self) -> None:
        lf = make_record(query_text="line one\nline two")
        crlf = make_record(query_text="line one\r\nline two")

        self.assertNotEqual(stable_record_id(lf), stable_record_id(crlf))

    def test_public_result_types_use_typed_dicts(self) -> None:
        self.assertEqual(get_type_hints(iter_preferences)["return"], Iterator[PreferenceRecord])
        self.assertEqual(get_type_hints(make_judge_task)["return"], JudgeTask)

    def test_content_id_helpers_accept_label_free_identity_records(self) -> None:
        identity_only = {field: self.record[field] for field in IDENTITY_FIELDS}

        self.assertEqual(stable_record_id(identity_only), stable_record_id(self.record))
        self.assertEqual(set(make_judge_task(identity_only)), {"record_id", *IDENTITY_FIELDS})

    def test_content_id_helpers_reject_malformed_identity_fields(self) -> None:
        malformed_records = []
        missing = make_record()
        del missing["response_b"]
        malformed_records.append(missing)
        malformed_records.append(make_record(agent_a_name=7))

        for helper in (stable_record_id, make_judge_task):
            for record in malformed_records:
                with self.subTest(helper=helper.__name__, record=record):
                    with self.assertRaises(PreferenceDataError):
                        helper(record)

    def test_judge_task_contains_exactly_identity_fields_and_record_id(self) -> None:
        task = make_judge_task(self.record)

        self.assertEqual(set(task), {"record_id", *IDENTITY_FIELDS})
        self.assertNotIn("dimension_results", task)
        self.assertEqual(task["record_id"], stable_record_id(self.record))
        for field in IDENTITY_FIELDS:
            self.assertEqual(task[field], self.record[field])

    def test_validation_rejects_missing_required_field_with_record_index(self) -> None:
        missing = copy.deepcopy(self.record)
        del missing["response_b"]

        with self.assertRaisesRegex(PreferenceDataError, r"record 1.*response_b"):
            validate_preference(missing, 0)

    def test_validation_rejects_non_string_identity_field_with_record_index(self) -> None:
        invalid = copy.deepcopy(self.record)
        invalid["agent_a_name"] = 7

        with self.assertRaisesRegex(PreferenceDataError, r"record 2.*agent_a_name.*string"):
            validate_preference(invalid, 1)

    def test_validation_rejects_missing_dimension(self) -> None:
        invalid = copy.deepcopy(self.record)
        del invalid["dimension_results"]["D4"]

        with self.assertRaisesRegex(PreferenceDataError, r"record 1.*D4"):
            validate_preference(invalid, 0)

    def test_validation_rejects_invalid_dimension_label(self) -> None:
        invalid = copy.deepcopy(self.record)
        invalid["dimension_results"]["D2"] = "Draw"

        with self.assertRaisesRegex(PreferenceDataError, r"record 1.*D2.*Draw"):
            validate_preference(invalid, 0)

    def test_validation_rejects_non_string_dimension_label(self) -> None:
        invalid = copy.deepcopy(self.record)
        invalid["dimension_results"]["D2"] = ["A"]

        with self.assertRaisesRegex(PreferenceDataError, r"record 1.*D2"):
            validate_preference(invalid, 0)

    def test_streaming_surfaces_path_and_record_index_for_schema_errors(self) -> None:
        invalid = make_record()
        del invalid["response_b"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid-schema.json"
            path.write_text(json.dumps([self.record, invalid]), encoding="utf-8")

            with self.assertRaisesRegex(
                PreferenceDataError, r"invalid-schema\.json.*record 2.*response_b"
            ) as context:
                list(iter_preferences(path))
            self.assertIsInstance(context.exception.__cause__, PreferenceDataError)
            self.assertIn("record 2", str(context.exception.__cause__))

    def test_streaming_is_lazy_before_a_malformed_distant_tail(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "late-tail.json"
            path.write_text(
                f"[{json.dumps(self.record)}, " + (" " * 131_072), encoding="utf-8"
            )
            records = iter_preferences(path)

            self.assertEqual(next(records), self.record)
            with self.assertRaisesRegex(PreferenceDataError, r"late-tail\.json.*malformed"):
                next(records)

    def test_streaming_rejects_malformed_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.json"
            path.write_text("[{", encoding="utf-8")

            with self.assertRaisesRegex(PreferenceDataError, r"broken\.json.*malformed"):
                list(iter_preferences(path))

    def test_streaming_rejects_non_array_top_level(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "object.json"
            path.write_text("{}", encoding="utf-8")

            with self.assertRaisesRegex(PreferenceDataError, r"object\.json.*top-level JSON array"):
                list(iter_preferences(path))
