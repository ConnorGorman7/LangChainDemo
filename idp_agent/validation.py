"""Deterministic post-processing. No LLM calls: every failure here is reproducible."""

import re
from datetime import date, datetime
from typing import TypedDict

from .schemas import FieldSpec

THRESHOLD = 0.7
FAILED_CHECK_PENALTY = 0.3


class FieldResult(TypedDict):
    value: str | None
    evidence: str | None
    confidence: float
    issues: list[str]


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def contains_words(haystack: str, needle: str) -> bool:
    """Exact word-level containment, ignoring only case and whitespace."""
    needle = squash(needle)
    return bool(needle) and bool(
        re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", squash(haystack))
    )


def parse_date(raw: str, document: str) -> str:
    """Return an ISO date, or raise ValueError. Never guesses day/month order."""
    text = re.sub(r"(?<=\d)(st|nd|rd|th)\b", "", raw.strip(), flags=re.I).replace(".", "")
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d %b %Y", "%d %B %Y", "%b %d, %Y", "%B %d, %Y",
                "%d-%b-%Y"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            pass
    match = re.fullmatch(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", text)
    if not match:
        raise ValueError(f"'{raw}' is not a valid date")
    first, second, year = map(int, match.groups())
    day_first = bool(re.search(r"DD\s*[/-]\s*MM", document, re.I))
    month_first = bool(re.search(r"MM\s*[/-]\s*DD\s*[/-]\s*YYYY", document, re.I))
    if day_first == month_first:  # the form does not settle the order
        if first <= 12 and second <= 12 and first != second:
            raise ValueError(f"'{raw}' is ambiguous: the form does not state day/month order")
        day_first = first > 12
    day, month = (first, second) if day_first else (second, first)
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        raise ValueError(f"'{raw}' is not a valid date") from None


def parse_health_card(raw: str) -> str:
    match = re.fullmatch(r"(\d{10})([A-Z]{0,2})", re.sub(r"[\s-]", "", raw.upper()))
    if not match:
        raise ValueError(f"'{raw}' is not a 10-digit health card number")
    digits, version = match.groups()
    total = 0
    for i, char in enumerate(digits):
        n = int(char) * (2 if i % 2 == 0 else 1)
        total += n - 9 if n > 9 else n
    if total % 10:
        raise ValueError(f"'{raw}' fails the health card check digit")
    return digits + version


def parse_name(raw: str) -> str:
    text = re.sub(r"^\s*(dre?|mrs?|ms)\b\.?\s*", "", raw, flags=re.I)
    text = re.sub(r"(,?\s*\b(MD|NP|RN|FRCPC|CCFP|FRCSC)\b\.?)+\s*$", "", text)
    parts = [p.strip() for p in text.split(",")]
    if len(parts) == 2:
        text = f"{parts[1]} {parts[0]}"
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        raise ValueError(f"'{raw}' is not a name")
    return text


def normalise(spec: FieldSpec, raw: str, document: str) -> str:
    if spec.kind == "date":
        return parse_date(raw, document)
    if spec.kind == "health_card":
        return parse_health_card(raw)
    if spec.kind == "name":
        return parse_name(raw)
    if spec.kind == "choice":
        for choice in spec.choices:
            if squash(raw) == choice.casefold():
                return choice
        raise ValueError(f"'{raw}' is not one of {', '.join(spec.choices)}")
    return re.sub(r"\s+", " ", raw).strip()


def check_field(spec: FieldSpec, raw: dict | None, document: str) -> FieldResult:
    """Normalise one extracted field and score it.

    The model's own confidence is only a starting point. Failing a check we can run
    ourselves pulls the score below the threshold however sure the model was.
    """
    if raw is None:
        return FieldResult(value=None, evidence=None, confidence=0.0,
                           issues=["the model returned no usable output"])
    value, evidence = raw["value"], raw["evidence"]
    confidence = min(max(raw["confidence"], 0.0), 1.0)
    issues: list[str] = []
    if value is None or not value.strip():
        if spec.required:
            issues.append("required field not found")
        return FieldResult(value=None, evidence=None, issues=issues,
                           confidence=0.0 if spec.required else confidence)

    if not evidence or not contains_words(document, evidence):
        issues.append("evidence is not an exact quote from the document")
    elif spec.kind != "choice" and not contains_words(evidence, value):
        issues.append(f"'{value}' does not appear in its evidence as written")
    try:
        value = normalise(spec, value, document)
    except ValueError as error:
        issues.append(str(error))  # keep the raw value: never silently "fix" it
    return FieldResult(value=value, evidence=evidence, issues=issues,
                       confidence=confidence * FAILED_CHECK_PENALTY ** len(issues))


def check_across_fields(fields: dict[str, FieldResult]) -> None:
    """Checks needing more than one field. Mutates the results in place."""
    born, referred = fields["date_of_birth"], fields["referral_date"]
    if born["issues"] or referred["issues"]:
        return
    if born["value"] > referred["value"]:
        for field in (born, referred):
            field["issues"].append("date of birth is after the referral date")
            field["confidence"] *= FAILED_CHECK_PENALTY


def derive(values: dict[str, str | None]) -> dict:
    """Date maths belongs in code, not in a prompt."""
    try:
        born = date.fromisoformat(values["date_of_birth"])
        referred = date.fromisoformat(values["referral_date"])
    except (KeyError, TypeError, ValueError):
        return {}
    age = referred.year - born.year - ((referred.month, referred.day) < (born.month, born.day))
    return {"age_at_referral": age, "is_paediatric": age < 18}
