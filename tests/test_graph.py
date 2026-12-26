"""Graph behaviour with scripted model answers: routing, retries, interrupts."""

from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from idp_agent.graph import build_graph
from idp_agent.schemas import Classification

DOC = (Path(__file__).parents[1] / "evals/docs/08.txt").read_text()
GOOD = {
    "patient_name": "Desmond Okafor",
    "date_of_birth": "1953-10-17",
    "health_card_number": next(l for l in DOC.splitlines() if "Health card" in l).split(": ")[1],
    "referring_provider": "Dr. Hannah Lindqvist, MD",
    "referral_date": "2026-01-08",
    "urgency": "urgent",
    "specialty": "Cardiology",
    "reason_for_referral": "New atrial fibrillation with exertional dyspnea",
}
CONFIG = {"configurable": {"thread_id": "t"}}


def answer(value, evidence=None, confidence=0.95):
    if value == "urgent":
        evidence = "[X] Urgent"
    return {"value": value, "evidence": evidence or value, "confidence": confidence}


class FakeModel:
    """Plays back one dict of overrides (or None for an unusable reply) per extractor call."""

    def __init__(self, *rounds, doc_type="specialist_consult", confidence=0.95):
        self.rounds, self.asked, self.prompts = list(rounds), [], []
        self.classification = Classification(reason="r", doc_type=doc_type, confidence=confidence)

    def __call__(self, step, system, user, schema):
        if step == "classifier":
            return self.classification
        self.asked.append(list(schema.model_fields))
        self.prompts.append(user)
        overrides = self.rounds.pop(0)
        if overrides is None:
            return None
        return schema.model_validate(
            {n: overrides.get(n, answer(GOOD[n])) for n in schema.model_fields})


def run(model):
    graph = build_graph(model, checkpointer=InMemorySaver())
    graph.invoke({"document": DOC}, CONFIG)
    return graph, graph.get_state(CONFIG)


def test_clean_document_is_approved_in_one_pass():
    _, state = run(FakeModel({}))
    assert state.values["status"] == "auto_approved"
    assert state.values["attempts"] == 1
    assert state.values["output"]["referring_provider"] == "Hannah Lindqvist"
    assert state.values["output"]["age_at_referral"] == 72


def test_retry_asks_only_for_the_failed_field_and_says_why():
    model = FakeModel({"specialty": answer("Cardio", evidence="Specialty: Cardio")}, {})
    _, state = run(model)
    assert model.asked[1] == ["specialty"]
    assert "not an exact quote" in model.prompts[1]
    assert state.values["status"] == "auto_approved"
    assert state.values["output"]["specialty"] == "Cardiology"


def test_low_model_confidence_alone_triggers_a_retry():
    model = FakeModel({"specialty": answer("Cardiology", confidence=0.4)}, {})
    _, state = run(model)
    assert model.asked[1] == ["specialty"]
    assert state.values["status"] == "auto_approved"


def test_same_wrong_answer_twice_stops_retrying():
    bad = {"date_of_birth": answer(None)}
    model = FakeModel(bad, bad)
    _, state = run(model)
    assert state.values["attempts"] == 2
    assert state.values["status"] == "needs_review"
    assert state.values["review_reasons"] == ["date_of_birth: required field not found"]


def test_attempts_are_capped():
    model = FakeModel(*[{"specialty": answer(f"guess {i}")} for i in range(3)])
    _, state = run(model)
    assert state.values["attempts"] == 3
    assert state.values["status"] == "needs_review"


def test_unusable_reply_is_retried_in_full():
    model = FakeModel(None, {})
    _, state = run(model)
    assert model.asked[1] == list(GOOD)
    assert state.values["status"] == "auto_approved"


@pytest.mark.parametrize("kwargs", [{"doc_type": "other"}, {"confidence": 0.5}])
def test_unsupported_or_uncertain_type_skips_extraction(kwargs):
    model = FakeModel(**kwargs)
    _, state = run(model)
    assert model.asked == []
    assert state.next == ("human_review",)


def test_clerk_correction_resumes_the_graph():
    bad = {"date_of_birth": answer(None)}
    graph, state = run(FakeModel(bad, bad))
    assert state.interrupts[0].value["reasons"]
    graph.invoke(Command(resume={"date_of_birth": "17 Oct 1953"}), CONFIG)
    values = graph.get_state(CONFIG).values
    assert values["status"] == "human_reviewed"
    assert values["output"]["date_of_birth"] == "1953-10-17"
    assert values["output"]["is_paediatric"] is False
