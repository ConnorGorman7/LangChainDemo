"""Run the 20-document eval.

    python -m evals.run_eval           # LangSmith dataset + experiment
    python -m evals.run_eval --local   # same scores printed here, nothing uploaded
"""

import argparse
import json
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver

from idp_agent import llm
from idp_agent.graph import build_graph

from .evaluators import EVALUATORS, overall_field_accuracy

HERE = Path(__file__).parent
DATASET = "hospital-referrals-20"


def load_examples() -> list[dict]:
    labels = json.loads((HERE / "labels.json").read_text())
    return [{
        # Stable IDs make re-uploading after a label fix an update, not a duplicate.
        "id": uuid.uuid5(uuid.NAMESPACE_URL, f"{DATASET}/{doc_id}"),
        "inputs": {"document": (HERE / "docs" / f"{doc_id}.txt").read_text()},
        "outputs": {k: label[k] for k in ("doc_type", "status", "review_fields", "fields")},
        "metadata": {"doc_id": doc_id, "note": label["note"]},
    } for doc_id, label in labels.items()]


def make_target(ask: llm.Ask = llm.ask):
    graph = build_graph(ask, checkpointer=InMemorySaver())

    def target(inputs: dict) -> dict:
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        graph.invoke(inputs, config)  # stops at the interrupt when a person is needed
        state = graph.get_state(config).values
        return {
            "doc_type": state["doc_type"],
            "status": state["status"],
            "attempts": state["attempts"],
            "fields": {name: f["value"] for name, f in state["fields"].items()},
            "flagged": [r.split(":")[0] for r in state["review_reasons"]],
            "review_reasons": state["review_reasons"],
        }

    return target


def sync_dataset(client) -> None:
    if not client.has_dataset(dataset_name=DATASET):
        client.create_dataset(DATASET, description="Synthetic hospital referrals, 20 documents.")
    dataset = client.read_dataset(dataset_name=DATASET)
    existing = {e.id for e in client.list_examples(dataset_id=dataset.id)}
    examples = load_examples()
    if new := [e for e in examples if e["id"] not in existing]:
        client.create_examples(dataset_id=dataset.id, examples=new)
    if old := [e for e in examples if e["id"] in existing]:
        client.update_examples(dataset_id=dataset.id, updates=old)


def run_local() -> None:
    examples = load_examples()
    with ThreadPoolExecutor(4) as pool:
        outputs = list(pool.map(make_target(), [e["inputs"] for e in examples]))
    references = [e["outputs"] for e in examples]
    print(f"{'doc':4}{'type':6}{'review':8}{'silent':8}{'fields':8}{'attempts':10}note")
    for example, out, ref in zip(examples, outputs, references):
        kind, review, silent, fields = (e(out, ref) for e in EVALUATORS)
        score = "-" if fields["score"] is None else f"{fields['score']:.0%}"
        print(f"{example['metadata']['doc_id']:4}{'ok' if kind else 'WRONG':6}"
              f"{'ok' if review else 'WRONG':8}{silent:<8}{score:8}{out['attempts']:<10}"
              f"{example['metadata']['note']}")
    n = len(examples)
    print(f"\ndoc type         {sum(EVALUATORS[0](o, r) for o, r in zip(outputs, references))}/{n}")
    print(f"review decision  {sum(EVALUATORS[1](o, r) for o, r in zip(outputs, references))}/{n}")
    print(f"silent errors    {sum(EVALUATORS[2](o, r) for o, r in zip(outputs, references))}")
    print(f"field accuracy   {overall_field_accuracy(outputs, references)['score']:.1%}")


def run_langsmith() -> None:
    from langsmith import Client

    client = Client()
    sync_dataset(client)
    mode = os.getenv("IDP_OUTPUT_MODE", "structured")
    client.evaluate(
        make_target(), data=DATASET, evaluators=EVALUATORS,
        summary_evaluators=[overall_field_accuracy], experiment_prefix=f"referral-idp-{mode}",
        max_concurrency=4,
        metadata={"output_mode": mode} | {
            step: os.getenv(f"IDP_{step.upper()}_MODEL") or llm.DEFAULT_MODEL
            for step in ("classifier", "extractor")},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--local", action="store_true", help="skip the LangSmith dataset")
    load_dotenv()
    run_local() if parser.parse_args().local else run_langsmith()
