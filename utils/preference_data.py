"""Streaming utilities for released preference-data records."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, TypedDict, cast

import ijson


DimensionName = Literal["D0", "D1", "D2", "D3", "D4"]
PreferenceLabel = Literal["A", "B", "Tie", "BothBad"]


class DimensionResults(TypedDict):
    """Labels assigned to the five released evaluation dimensions."""

    D0: PreferenceLabel
    D1: PreferenceLabel
    D2: PreferenceLabel
    D3: PreferenceLabel
    D4: PreferenceLabel


class PreferenceRecord(TypedDict):
    """One fully annotated preference row in the released schema."""

    query_text: str
    agent_a_name: str
    agent_b_name: str
    response_a: str
    response_b: str
    dimension_results: DimensionResults


class JudgeTask(TypedDict):
    """The label-free content supplied to a judge."""

    record_id: str
    query_text: str
    agent_a_name: str
    agent_b_name: str
    response_a: str
    response_b: str


DIMENSIONS: Final[Mapping[DimensionName, str]] = MappingProxyType(
    {
        "D0": "Overall Quality",
        "D1": "Novelty",
        "D2": "Feasibility",
        "D3": "Significance",
        "D4": "Specificity",
    }
)
VALID_LABELS: Final[frozenset[PreferenceLabel]] = frozenset({"A", "B", "Tie", "BothBad"})
_IDENTITY_FIELDS: Final[tuple[str, str, str, str, str]] = (
    "query_text",
    "agent_a_name",
    "agent_b_name",
    "response_a",
    "response_b",
)
REQUIRED_FIELDS: Final[tuple[str, str, str, str, str, str]] = (
    *_IDENTITY_FIELDS,
    "dimension_results",
)


class PreferenceDataError(ValueError):
    """Raised when preference data is unreadable or does not match the schema."""


def validate_preference(record: Mapping[str, Any], index: int) -> None:
    """Validate one released preference record."""
    record_number = index + 1
    if not isinstance(record, Mapping):
        raise PreferenceDataError(f"record {record_number}: expected an object")

    for field in REQUIRED_FIELDS:
        if field not in record:
            raise PreferenceDataError(f"record {record_number}: missing required field {field!r}")

    for field in _IDENTITY_FIELDS:
        if not isinstance(record[field], str):
            raise PreferenceDataError(f"record {record_number}: field {field!r} must be a string")

    dimension_results = record["dimension_results"]
    if not isinstance(dimension_results, Mapping):
        raise PreferenceDataError(
            f"record {record_number}: field 'dimension_results' must be an object"
        )

    for dimension in DIMENSIONS:
        if dimension not in dimension_results:
            raise PreferenceDataError(f"record {record_number}: missing dimension {dimension!r}")
        label = dimension_results[dimension]
        if not isinstance(label, str) or label not in VALID_LABELS:
            raise PreferenceDataError(
                f"record {record_number}: dimension {dimension!r} has invalid label {label!r}"
            )


def iter_preferences(path: str | Path) -> Iterator[PreferenceRecord]:
    """Yield validated annotation rows from a top-level JSON array.

    Parsing is streaming: a valid row can be yielded before a malformed later
    portion of the source is encountered. Read, JSON, and schema failures
    include the source path; schema failures additionally include a one-based
    record index and retain their original exception as the cause.
    """
    data_path = Path(path)
    try:
        with data_path.open("rb") as stream:
            events = ijson.parse(stream)
            try:
                prefix, event, _ = next(events)
            except StopIteration as error:
                raise PreferenceDataError(f"{data_path}: malformed JSON (empty file)") from error

            if prefix != "" or event != "start_array":
                raise PreferenceDataError(f"{data_path}: expected a top-level JSON array")

            for index, record in enumerate(ijson.items(events, "item")):
                try:
                    validate_preference(record, index)
                except PreferenceDataError as error:
                    raise PreferenceDataError(f"{data_path}: {error}") from error
                # Runtime validation establishes the PreferenceRecord schema.
                yield cast(PreferenceRecord, dict(record))
    except PreferenceDataError:
        raise
    except OSError as error:
        raise PreferenceDataError(f"{data_path}: unable to read preference data ({error})") from error
    except (ijson.JSONError, UnicodeDecodeError) as error:
        raise PreferenceDataError(f"{data_path}: malformed JSON ({error})") from error


def _identity_fields(record: Mapping[str, Any]) -> dict[str, str]:
    """Validate and extract the content fields required for a judge task."""
    if not isinstance(record, Mapping):
        raise PreferenceDataError("identity record: expected an object")

    identity: dict[str, str] = {}
    for field in _IDENTITY_FIELDS:
        if field not in record:
            raise PreferenceDataError(f"identity record: missing required field {field!r}")
        value = record[field]
        if not isinstance(value, str):
            raise PreferenceDataError(f"identity record: field {field!r} must be a string")
        identity[field] = value
    return identity


def _content_id(identity: Mapping[str, str]) -> str:
    payload = json.dumps(
        identity,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def stable_record_id(record: Mapping[str, Any]) -> str:
    """Return the content-level ID for a label-free judge task.

    The digest covers only query text, system names, and responses. It is not
    a unique annotation-row ID: duplicate rows with the same five fields
    deliberately share an ID even when their human labels differ. Canonical
    JSON preserves exact Unicode code points and newlines; this function does
    not normalize either before hashing.
    """
    return _content_id(_identity_fields(record))


def make_judge_task(record: Mapping[str, Any]) -> JudgeTask:
    """Return the label-free content for judging, with its content-level ID.

    This accepts records containing only the five identity fields, so tasks
    remain usable without annotations. Its ``record_id`` has the duplicate
    semantics of :func:`stable_record_id`: equal query/system/response content
    shares an ID despite differing labels. Exact Unicode code points and
    newlines are retained without normalization.
    """
    identity = _identity_fields(record)
    return JudgeTask(
        record_id=_content_id(identity),
        query_text=identity["query_text"],
        agent_a_name=identity["agent_a_name"],
        agent_b_name=identity["agent_b_name"],
        response_a=identity["response_a"],
        response_b=identity["response_b"],
    )
