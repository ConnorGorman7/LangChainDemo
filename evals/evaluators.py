"""Scores for one document. `outputs` comes from the agent, `reference_outputs` from labels.json."""

import re

from idp_agent.schemas import EXTRACTORS

TEXT_F1 = 0.8  # free text may differ by a trailing word; everything else must match exactly
KINDS = {s.name: s.kind for specs in EXTRACTORS.values() for s in specs}


def field_matches(name: str, actual: str | None, expected: str | None) -> bool:
    if actual is None or expected is None:
        return actual == expected
    got, want = (re.findall(r"\w+", s.casefold()) for s in (actual, expected))
    if KINDS[name] != "text":
        return got == want
    shared = sum(min(got.count(w), want.count(w)) for w in set(want))
    return 2 * shared / (len(got) + len(want) or 1) >= TEXT_F1


def wrong_fields(outputs: dict, reference_outputs: dict) -> list[str]:
    actual = outputs["fields"]
    return [name for name, value in reference_outputs["fields"].items()
            if name not in actual or not field_matches(name, actual[name], value)]


def doc_type_correct(outputs: dict, reference_outputs: dict) -> bool:
    return outputs["doc_type"] == reference_outputs["doc_type"]


def review_decision_correct(outputs: dict, reference_outputs: dict) -> bool:
    """Right status, and at least the fields that needed a human were flagged."""
    return (outputs["status"] == reference_outputs["status"]
            and set(reference_outputs["review_fields"]) <= set(outputs["flagged"]))


def silent_errors(outputs: dict, reference_outputs: dict) -> int:
    """Wrong values nobody was asked to check: the failure that matters in a hospital."""
    if outputs["status"] == "auto_approved" and not doc_type_correct(outputs, reference_outputs):
        return max(1, len(reference_outputs["fields"]))
    if outputs["doc_type"] != reference_outputs["doc_type"]:
        return 0  # the whole document went to a person
    return len(set(wrong_fields(outputs, reference_outputs)) - set(outputs["flagged"]))


def field_accuracy(outputs: dict, reference_outputs: dict) -> dict:
    total = len(reference_outputs["fields"])
    wrong = len(wrong_fields(outputs, reference_outputs))
    return {"key": "field_accuracy", "score": (total - wrong) / total if total else None}


def overall_field_accuracy(outputs: list[dict], reference_outputs: list[dict]) -> dict:
    total = sum(len(r["fields"]) for r in reference_outputs)
    wrong = sum(len(wrong_fields(o, r)) for o, r in zip(outputs, reference_outputs))
    return {"key": "overall_field_accuracy", "score": (total - wrong) / total}


EVALUATORS = [doc_type_correct, review_decision_correct, silent_errors, field_accuracy]
