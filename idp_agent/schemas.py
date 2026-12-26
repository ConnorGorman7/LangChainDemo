"""What each referral type needs extracted. Adding a form type means adding data here."""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field, create_model

Kind = Literal["name", "date", "health_card", "choice", "text"]


@dataclass(frozen=True)
class FieldSpec:
    name: str
    kind: Kind
    description: str
    required: bool = True
    choices: tuple[str, ...] = ()


COMMON = (
    FieldSpec("patient_name", "name", "The patient's full name."),
    FieldSpec("date_of_birth", "date", "The patient's date of birth."),
    FieldSpec("health_card_number", "health_card",
              "The patient's Ontario health card number, with version code if present."),
    FieldSpec("referring_provider", "name",
              "The clinician making this referral (not a cc'd or receiving clinician)."),
    FieldSpec("referral_date", "date", "The date the referral was made."),
    FieldSpec("urgency", "choice", "The requested priority.", required=False,
              choices=("routine", "urgent", "emergent")),
)

EXTRACTORS: dict[str, tuple[FieldSpec, ...]] = {
    "diagnostic_imaging": COMMON + (
        FieldSpec("modality", "choice", "The imaging modality requested.", choices=("MRI", "CT")),
        FieldSpec("body_part", "text", "The body part to be imaged, including side."),
        FieldSpec("clinical_indication", "text", "The clinical indication or history."),
        FieldSpec("contrast", "choice", "Whether contrast is requested.", required=False,
                  choices=("yes", "no")),
    ),
    "specialist_consult": COMMON + (
        FieldSpec("specialty", "text", "The medical specialty the patient is referred to."),
        FieldSpec("reason_for_referral", "text", "The reason for the referral."),
    ),
    "mental_health": COMMON + (
        FieldSpec("program_requested", "text", "The program or service requested."),
        FieldSpec("presenting_concern", "text", "The presenting concern."),
        FieldSpec("safety_concern", "choice",
                  "Whether the referrer reports a current safety concern.",
                  choices=("yes", "no")),
    ),
}

DocType = Literal["diagnostic_imaging", "specialist_consult", "mental_health", "other"]


class Classification(BaseModel):
    reason: str = Field(description="One short sentence citing what in the document decided it.")
    doc_type: DocType
    confidence: float = Field(description="Between 0 and 1.")


class ExtractedField(BaseModel):
    value: str | None
    evidence: str | None
    confidence: float


def extraction_schema(specs: list[FieldSpec]) -> type[BaseModel]:
    """A schema holding only the requested fields, so retries stay small."""
    return create_model("Extraction", **{s.name: (ExtractedField, ...) for s in specs})
