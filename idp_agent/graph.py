"""classify -> route to extractor -> validate -> (retry | finalize | human review)"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy, interrupt

from idp_agent import llm
from idp_agent.schemas import EXTRACTORS, Classification, extraction_schema
from idp_agent.validation import (THRESHOLD, FieldResult, check_across_fields, check_field,
                                  derive, normalise)

MAX_ATTEMPTS = 3

CLASSIFY_PROMPT = """You sort faxed documents arriving at a hospital's referral intake.

- diagnostic_imaging: a request for an MRI or CT scan to be performed
- specialist_consult: a request for a specialist physician to see a patient
- mental_health: a referral to a mental health or addictions program
- other: anything that is not a new referral, such as results, reports of completed \
imaging, prescription requests or administrative letters

Classify by what the sender is asking for, not by the topics mentioned."""

EXTRACT_PROMPT = """You extract fields from a hospital referral that has been through OCR.

For each field return:
- value: exactly as written in the document. Do not reformat, correct or complete it, even \
when it looks wrong; later steps handle that. For a field with listed options, return the \
option instead.
- evidence: a short verbatim quote from the document that contains the value (for a \
checkbox, the ticked box and its label).
- confidence: 0 to 1. Go below 0.7 when the text is illegible or could be read two ways.

If a field is absent, or the document contradicts itself about it (such as two boxes ticked \
where one is expected), return null for value and evidence."""


class Input(TypedDict):
    document: str


class State(Input, total=False):
    doc_type: str
    classification: dict
    raw: dict[str, dict | None]    # latest model answer per field
    previous: dict[str, dict | None]  # answers the last retry replaced
    settled: list[str]             # failing fields where asking again changed nothing
    fields: dict[str, FieldResult]
    attempts: int
    retry_fields: list[str]
    review_reasons: list[str]
    status: str                    # processing | auto_approved | needs_review | human_reviewed
    output: dict


def build_graph(ask: llm.Ask = llm.ask, checkpointer=None):
    def classify(state: State) -> State:
        result = ask("classifier", CLASSIFY_PROMPT, state["document"], Classification)
        if result is None:
            doc_type, reasons = "other", ["the classifier returned no usable output"]
        elif result.doc_type == "other":
            doc_type, reasons = "other", [f"not a supported referral: {result.reason}"]
        elif result.confidence < THRESHOLD:
            doc_type, reasons = result.doc_type, [f"unsure of document type: {result.reason}"]
        else:
            doc_type, reasons = result.doc_type, []
        return {
            "doc_type": doc_type,
            "classification": result.model_dump() if result else {},
            "status": "needs_review" if reasons else "processing",
            "review_reasons": reasons,
            "raw": {}, "previous": {}, "settled": [], "fields": {}, "retry_fields": [],
            "attempts": 0,
        }

    def route_document(state: State) -> str:
        return "human_review" if state["status"] == "needs_review" else state["doc_type"]

    def make_extractor(doc_type: str):
        def extract(state: State) -> State:
            retrying = state["retry_fields"]
            specs = [s for s in EXTRACTORS[doc_type] if not retrying or s.name in retrying]
            lines = []
            for spec in specs:
                line = f"- {spec.name}: {spec.description}"
                if spec.choices:
                    line += f" Options: {', '.join(spec.choices)}."
                if retrying:
                    field = state["fields"][spec.name]
                    problem = "; ".join(field["issues"]) or "low confidence"
                    line += f" Your last answer was {field['value']!r}; problem: {problem}."
                lines.append(line)
            user = f"<document>\n{state['document']}\n</document>\n\nFields:\n" + "\n".join(lines)
            if retrying:
                user += ("\n\nRe-read the document for these fields. If your last answer is what "
                         "the document really says, return it again unchanged.")
            result = ask("extractor", EXTRACT_PROMPT, user, extraction_schema(specs))
            answers = result.model_dump() if result else {s.name: None for s in specs}
            return {
                "raw": state["raw"] | answers,
                "previous": {name: state["raw"][name] for name in retrying},
                "attempts": state["attempts"] + 1,
            }

        return extract

    def validate(state: State) -> State:
        raw, document = state["raw"], state["document"]
        fields = {s.name: check_field(s, raw[s.name], document)
                  for s in EXTRACTORS[state["doc_type"]]}
        check_across_fields(fields)
        failing = [name for name, f in fields.items() if f["confidence"] < THRESHOLD]
        # The same answer twice means the document is the problem, not the model.
        repeated = [name for name, before in state["previous"].items()
                    if before and raw[name] and before["value"] == raw[name]["value"]]
        settled = [n for n in failing if n in state["settled"] or n in repeated]
        retry = [n for n in failing if n not in settled]
        if state["attempts"] >= MAX_ATTEMPTS:
            retry = []
        status = "processing" if retry else "needs_review" if failing else "auto_approved"
        return {
            "fields": fields, "settled": settled, "retry_fields": retry, "status": status,
            "review_reasons": [
                f"{n}: {'; '.join(fields[n]['issues']) or 'low confidence'}" for n in failing
            ] if status == "needs_review" else [],
        }

    def route_validation(state: State) -> str:
        return {"processing": state["doc_type"], "needs_review": "human_review",
                "auto_approved": "finalize"}[state["status"]]

    def finalize(state: State) -> State:
        values = {name: f["value"] for name, f in state["fields"].items()}
        return {"output": values | derive(values)}

    def human_review(state: State) -> State:
        """Pause until a clerk resumes with {field: corrected value} (empty to accept as is)."""
        corrections = interrupt({
            "doc_type": state["doc_type"],
            "reasons": state["review_reasons"],
            "fields": {name: f["value"] for name, f in state["fields"].items()},
        }) or {}
        specs = {s.name: s for s in EXTRACTORS.get(state["doc_type"], ())}
        values = {name: f["value"] for name, f in state["fields"].items()}
        for name, value in corrections.items():
            if name not in specs:
                raise ValueError(f"unknown field: {name}")
            values[name] = normalise(specs[name], value, state["document"])
        return {"output": values | derive(values), "status": "human_reviewed"}

    builder = StateGraph(State, input_schema=Input)
    transient = RetryPolicy(max_attempts=3)  # network and 5xx errors, not wrong answers
    builder.add_node("classify", classify, retry_policy=transient)
    for doc_type in EXTRACTORS:
        builder.add_node(doc_type, make_extractor(doc_type), retry_policy=transient)
        builder.add_edge(doc_type, "validate")
    builder.add_node("validate", validate)
    builder.add_node("finalize", finalize)
    builder.add_node("human_review", human_review)
    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", route_document, [*EXTRACTORS, "human_review"])
    builder.add_conditional_edges("validate", route_validation,
                                  [*EXTRACTORS, "finalize", "human_review"])
    builder.add_edge("finalize", END)
    builder.add_edge("human_review", END)
    return builder.compile(checkpointer=checkpointer)


graph = build_graph()  # for `langgraph dev`, which supplies its own checkpointer
