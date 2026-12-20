"""Run from the app folder after saving the model:  pytest -q"""
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import inference as inf  # noqa: E402

bundle = inf.load_bundle()
schema = bundle.schema


def good():
    return inf._example_record(schema)


def test_schema_matches_pipeline():
    assert inf.check_schema(bundle) == []


def test_valid_record_scores_between_0_and_1():
    clean, errors, _ = inf.validate_record(good(), schema)
    assert errors == []
    s = inf.score_frame(bundle, inf.build_row(clean, schema)).iloc[0]
    assert 0 <= s.shown_score <= 1


def test_rejects_bad_input_without_crashing():
    bad = good() | {"adults": 0, "children": 0, "adr": -1, "country": "???",
                    "arrival_date": date(2000, 1, 1)}
    clean, errors, _ = inf.validate_record(bad, schema)
    assert clean is None and len(errors) >= 4


def test_missing_required_fields():
    assert any("required" in e for e in inf.validate_record({}, schema)[1])
