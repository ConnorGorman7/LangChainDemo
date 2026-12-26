# Hospital referral IDP, rebuilt on LangGraph

During my internship I built a hospital referral processing system in C# on Azure OpenAI. One deployment has processed more than 300,000 referral PDFs ([case study](https://connorgorman.ca/work/hospital-referral-idp)). This repo rebuilds a slice of it as a LangGraph agent, with LangSmith tracing and a 20-document eval.

It is a clean-room rebuild: no code, prompts, forms or patient data from the original. Every document here is synthetic.

```mermaid
graph LR
    doc([OCR text]) --> classify
    classify -->|MRI / CT| imaging[diagnostic_imaging]
    classify -->|consult| specialist[specialist_consult]
    classify -->|mental health| mh[mental_health]
    classify -->|other or unsure| review[human_review]
    imaging & specialist & mh --> validate
    validate -->|low confidence: re-ask those fields| imaging & specialist & mh
    validate -->|all fields pass| finalize
    validate -->|still failing| review
```

## How it works

1. **Classify.** Anything that isn't a new referral, or that the model is unsure about, goes to a person instead of an extractor.
2. **Extract.** Each referral type has its own field list in [`schemas.py`](idp_agent/schemas.py). The model returns the value as written, a verbatim quote as evidence, and a confidence.
3. **Validate.** Plain code checks that the quote is really in the document, parses dates and health card check digits, and lowers the confidence of anything that fails.
4. **Retry.** Only the failing fields are asked again, with the reason they failed. The same answer twice means the document is the problem, so it stops. The cap is three attempts.
5. **Review.** The graph pauses with `interrupt()`. A clerk's corrections resume it from the checkpoint.

A birth date of `1987-02-30` therefore reaches a clerk as written. It is never quietly "fixed".

## Compared with the C# version

| | C# in production | LangGraph rebuild |
|---|---|---|
| Input | PDFs, scans and faxes through Azure Content Understanding | OCR text (layout step left out) |
| Models | Azure OpenAI: non-reasoning for classification, reasoning for extraction | Any `init_chat_model` provider, set separately per step |
| Transient failures | Polly around layout and LLM calls | `RetryPolicy` on each LLM node |
| Human review | Clerk reviews every pre-filled referral | Graph pauses on documents with failing fields |
| Observability | Structured logs and per-step token tracking that we built | LangSmith traces for every node and model call |
| Evaluation | 50 labeled documents, plus a parallel 32-form regression run | 20 labeled documents as a LangSmith experiment |
| Field accuracy | 98.7% on its test set | See [Results](#results); the test sets differ, so the numbers aren't comparable |
| Semantic matching to hospital lookup lists | Batched, with SQL caching | Not rebuilt |

**Kept from production, because it was learned the hard way**

- Deterministic work (date maths, paediatric flag, formatting) stays out of the prompt.
- Grounding is an exact word-level match. No highlight is better than a confident one in the wrong place.
- Structured outputs are a choice. In production they roughly doubled output tokens and pushed requests past a 240-second timeout, so we dropped them. Here `IDP_OUTPUT_MODE=structured|json` runs the same eval both ways, so the trade-off can be measured again for each model.

**What LangGraph made easier:** the control flow is a graph you can draw, pausing for a person is one function call, and every retry is visible in the trace.

**What I'd still want before production:** real scans and a layout step, a durable checkpointer (this uses memory), a test set built from each hospital's own forms, and patient data kept in-tenant. For that last one, traces need self-hosted LangSmith or `LANGSMITH_HIDE_INPUTS` and `LANGSMITH_HIDE_OUTPUTS`.

## Run it

Needs Python 3.11 or later.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
cp .env.example .env          # add ANTHROPIC_API_KEY and LANGSMITH_API_KEY

pytest                                  # graph logic with scripted answers, no keys needed
python -m idp_agent evals/docs/04.txt   # one document, with the review prompt
python -m evals.run_eval                # LangSmith dataset and experiment
python -m evals.run_eval --local        # same scores in the terminal
langgraph dev                           # open the graph in Studio
```

The default model is Claude Opus 5.6, which needs an Anthropic organization with 30-day data retention. Change it in `.env`.

## The eval set

Eleven documents should pass untouched and nine should reach a person. Most of the hard ones target a specific failure:

- an impossible birth date, an ambiguous `03/04/1979`, a failed check digit
- both MRI and CT ticked, or a safety question left blank
- distractors such as a parent's birth date or a cc'd physician
- look-alikes that aren't referrals, such as a finished MRI report

| Score | Question it answers |
|---|---|
| `doc_type_correct` | Did it go to the right extractor? |
| `field_accuracy` | How many fields match the label? |
| `review_decision_correct` | Did it ask for help exactly when it should? |
| `silent_errors` | How many wrong values was nobody asked to check? The target is zero. |

`tests/test_dataset.py` checks that a perfect reader would score 100%, so a lower score is not caused by an unreachable label.

## Results

No live model run has been recorded yet. Run `python -m evals.run_eval` to produce one.

Whatever the score, 20 synthetic documents that I wrote alongside the validators can show regressions and failure modes. They can't establish production accuracy.
