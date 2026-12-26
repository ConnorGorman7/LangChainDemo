"""Process one document: python -m idp_agent evals/docs/04.txt"""

import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from .graph import build_graph


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    load_dotenv()
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "cli"}}
    document = Path(sys.argv[1]).read_text()
    for update in graph.stream({"document": document}, config, stream_mode="updates"):
        for node, change in update.items():
            if node == "__interrupt__":
                continue
            retry = change.get("retry_fields")
            print(f"[{node}]" + (f" retrying {', '.join(retry)}" if retry else ""))

    state = graph.get_state(config)
    if state.interrupts:
        print("\nNeeds review:")
        print(json.dumps(state.interrupts[0].value, indent=2))
        answer = input('\nCorrections as JSON, e.g. {"date_of_birth": "1987-02-03"} '
                       "(Enter to accept): ").strip()
        # LangGraph needs some value to resume with, so accepting as is sends False
        graph.invoke(Command(resume=json.loads(answer) if answer else False), config)
    values = graph.get_state(config).values
    print(f"\nStatus: {values['status']}\n{json.dumps(values['output'], indent=2)}")


if __name__ == "__main__":
    main()
