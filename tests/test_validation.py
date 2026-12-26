import pytest

from idp_agent.llm import parse_json
from idp_agent.schemas import COMMON, Classification
from idp_agent.validation import (check_across_fields, check_field, derive, parse_date,
                                  parse_health_card, parse_name)

DOB = next(s for s in COMMON if s.name == "date_of_birth")


@pytest.mark.parametrize("raw, document, expected", [
    ("1961-07-23", "", "1961-07-23"),
    ("March 14, 2017", "", "2017-03-14"),
    ("22 Aug 1956", "", "1956-08-22"),
    ("09/11/1974", "All dates DD/MM/YYYY", "1974-11-09"),
    ("09/11/1974", "MM/DD/YYYY", "1974-09-11"),
    ("25/12/1980", "", "1980-12-25"),
])
def test_dates(raw, document, expected):
    assert parse_date(raw, document) == expected


@pytest.mark.parametrize("raw", ["1987-02-30", "03/04/1979", "31/02/2020", "unknown"])
def test_bad_or_ambiguous_dates_are_refused(raw):
    with pytest.raises(ValueError):
        parse_date(raw, "")


def test_invalid_value_is_kept_as_written_and_flagged():
    result = check_field(DOB, {"value": "1987-02-30", "evidence": "DOB: 1987-02-30",
                               "confidence": 1.0}, "DOB: 1987-02-30")
    assert result["value"] == "1987-02-30"
    assert result["confidence"] < 0.7


def test_value_must_match_whole_words():
    result = check_field(DOB, {"value": "987-02-03", "evidence": "987-02-03",
                               "confidence": 1.0}, "DOB: 1987-02-03")
    assert "evidence is not an exact quote from the document" in result["issues"]


def test_health_card_check_digit():
    assert parse_health_card("9999-999-999 ab") == "9999999999AB"
    with pytest.raises(ValueError, match="check digit"):
        parse_health_card("9999-999-998")


@pytest.mark.parametrize("raw, expected", [
    ("Whitlock, Marguerite", "Marguerite Whitlock"),
    ("Dr. Anton Reyes, MD", "Anton Reyes"),
    ("Dre Camille Beaulieu", "Camille Beaulieu"),
    ("Drew Marsh", "Drew Marsh"),
])
def test_names(raw, expected):
    assert parse_name(raw) == expected


def test_birth_after_referral_is_flagged():
    def field(value):
        return {"value": value, "evidence": value, "confidence": 1.0, "issues": []}
    fields = {"date_of_birth": field("2026-05-01"), "referral_date": field("2026-01-01")}
    check_across_fields(fields)
    assert all(f["issues"] and f["confidence"] < 0.7 for f in fields.values())


def test_age_turns_on_the_birthday():
    assert derive({"date_of_birth": "2008-03-10", "referral_date": "2026-03-09"}) == {
        "age_at_referral": 17, "is_paediatric": True}
    assert derive({"date_of_birth": "2008-03-10", "referral_date": "2026-03-10"}) == {
        "age_at_referral": 18, "is_paediatric": False}


def test_plain_json_mode_parsing():
    reply = 'Here:\n```json\n{"reason": "r", "doc_type": "other", "confidence": 0.9}\n```'
    assert parse_json(reply, Classification).doc_type == "other"
    assert parse_json('{"doc_type": "other"', Classification) is None
