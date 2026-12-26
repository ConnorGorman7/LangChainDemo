"""Model calls. Everything provider-specific stays behind `ask`."""

import json
import os
import re
from functools import lru_cache
from typing import Protocol

from langchain.chat_models import init_chat_model
from pydantic import BaseModel, ValidationError

DEFAULT_MODEL = "anthropic:claude-opus-5-6"


class Ask(Protocol):
    def __call__(self, step: str, system: str, user: str,
                 schema: type[BaseModel]) -> BaseModel | None:
        """Return a parsed `schema`, or None when the reply was unusable."""


@lru_cache
def _model(step: str):
    name = os.getenv(f"IDP_{step.upper()}_MODEL") or DEFAULT_MODEL
    return init_chat_model(name, max_tokens=16_000, timeout=240)


def parse_json(text: str, schema: type[BaseModel]) -> BaseModel | None:
    match = re.search(r"\{.*\}", text, re.S)
    try:
        return schema.model_validate_json(match.group()) if match else None
    except ValidationError:
        return None


def ask(step: str, system: str, user: str, schema: type[BaseModel]) -> BaseModel | None:
    model = _model(step)
    if os.getenv("IDP_OUTPUT_MODE", "structured") == "json":
        system += "\n\nReply with only a JSON object matching this schema:\n" + json.dumps(
            schema.model_json_schema())
        return parse_json(model.invoke([("system", system), ("user", user)]).text, schema)
    # include_raw returns parsing failures (refusals, truncation) instead of raising
    result = model.with_structured_output(
        schema, method="json_schema", include_raw=True
    ).invoke([("system", system), ("user", user)])
    return result["parsed"]
