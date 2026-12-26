"""Check the labels: a model that reads every document perfectly must score perfectly.

This tests the dataset and the validators against each other. It says nothing about how
accurate a real model is; that is what evals/run_eval.py measures.
"""

import re

import pytest

from evals.evaluators import EVALUATORS, silent_errors
from evals.run_eval import load_examples, make_target
from idp_agent.schemas import EXTRACTORS, Classification
from idp_agent.validation import normalise, squash

EXAMPLES = load_examples()


def find_as_written(spec, expected, document):
    """Find the span of the document that normalises to the expected value."""
    if spec.kind == "text":
        return expected
    for line in document.splitlines():
        words = [m.span() for m in re.finditer(r"\S+", line)]
        for i in range(len(words)):
            for j in range(i, min(i + 5, len(words))):
                span = line[words[i][0]:words[j][1]].strip(" ,.;()")
                try:
                    if squash(normalise(spec, span, document)) == squash(expected):
                        return span
                except ValueError:
                    if span == expected:
                        return span
    raise AssertionError(f"{spec.name}={expected!r} is not in the document")


def perfect_model(example):
    label, document = example["outputs"], example["inputs"]["document"]

    def ask(step, system, user, schema):
        if step == "classifier":
            return Classification(reason="r", doc_type=label["doc_type"], confidence=1.0)
        answers = {}
        for spec in EXTRACTORS[label["doc_type"]]:
            if spec.name not in schema.model_fields:
                continue
            value = evidence = label["fields"][spec.name]
            if value is not None and spec.kind == "choice":
                evidence = document.strip().splitlines()[0]
            elif value is not None:
                value = evidence = find_as_written(spec, value, document)
            answers[spec.name] = {"value": value, "evidence": evidence, "confidence": 1.0}
        return schema.model_validate(answers)

    return ask


def test_twenty_documents():
    assert len(EXAMPLES) == 20


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda e: e["metadata"]["doc_id"])
def test_labels_are_reachable(example):
    outputs = make_target(perfect_model(example))(example["inputs"])
    kind, review, silent, fields = (e(outputs, example["outputs"]) for e in EVALUATORS)
    assert (kind, review, silent, fields["score"]) in [(True, True, 0, 1.0), (True, True, 0, None)]
    assert outputs["flagged"] == example["outputs"]["review_fields"] or \
        example["outputs"]["doc_type"] == "other"


def test_silent_errors_count_only_unflagged_mistakes():
    reference = {"doc_type": "specialist_consult", "fields": {"urgency": "urgent"}}
    out = {"doc_type": "specialist_consult", "status": "needs_review",
           "fields": {"urgency": "routine"}}
    assert silent_errors(out | {"flagged": []}, reference) == 1
    assert silent_errors(out | {"flagged": ["urgency"]}, reference) == 0
