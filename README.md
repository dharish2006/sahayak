# Sahayak — AI Teaching Assistant

Most AI teaching tools are vending machines: type a topic, get a lesson plan. Sahayak
closes the loop instead.

> A teacher generates a quiz, conducts it, uploads the marks. Sahayak works out that
> the class failed one specific concept, and writes a 20-minute re-teaching plan for
> exactly that — grounded in the same chapter, using a different approach, because the
> first explanation already failed.

That loop is the product. Everything else supports it.

---

## Run it

```bash
pip install -r requirements.txt

python demo.py                    # whole product in one command, no server needed

python seed.py                    # or: set up the demo tenant
uvicorn app.main:app --reload     # then open http://127.0.0.1:8000
pytest -q                         # 16 tests, ~1 second, no network
```

Demo API keys after seeding: `demo-teacher-key` (School A) and `other-school-key`
(School B — used to show tenant isolation live).

**It runs completely offline.** `LLM_PROVIDER=mock` returns schema-valid output for
every task, so the full pipeline — retrieval, validation, critic, persistence,
analytics — is exercised with no API key and no network. Set `LLM_PROVIDER=anthropic`
and a key in `.env` to switch to a real model. Nothing else changes.

---

## Architecture

```
static/index.html          browser UI (vanilla, no build step)
        │  JSON over HTTP, X-API-Key
app/api/v1/routes.py       validate input → call one service → shape response
        │
app/services/              business logic. no SQL, no vendor SDKs
   generation.py             retrieve → prompt → model → validate → critic → persist
   analytics.py              marks → concept mastery → remediation trigger
   ingestion.py              chapter text → chunks → embeddings
   retrieval.py              hybrid search → fenced context + citations
   validation.py             deterministic checks on model output
   privacy.py                pseudonymisation, PII scrub, injection defence
   llm/gateway.py            provider adapter + cache + retries
   prompts/registry.py       versioned prompts, loaded from the DB
        │
app/repositories/repos.py  every query is tenant-scoped by construction
        │
app/db/models.py           SQLAlchemy models
```

**Four rules the code actually follows:**

1. Routes hold no business logic. Services hold no SQL. Repositories hold no
   decisions. Each layer is testable without the one above it.
2. No module outside `llm/gateway.py` imports a vendor SDK.
3. Every repository method takes `institution_id` as an argument, so the tenant
   filter cannot be forgotten.
4. Nothing reaches the database without passing `validation.py`.

---

## Key decisions

| Decision | Why |
|---|---|
| **FastAPI** | The workload is I/O-bound on model calls; async holds hundreds of open requests per worker. Pydantic also validates model JSON for free. |
| **Postgres + pgvector** (SQLite in the prototype) | The domain is deeply relational — teacher → class → quiz → question → attempt. One store for both relational and vector work beats bolting on a separate vector DB at this scale. |
| **Prompts in the database, versioned** | A prompt is a release artefact. Versioning makes a bad output traceable to a specific change and reversible without a deploy. |
| **Generator + critic, two calls** | A model reviewing output against an explicit rubric catches ambiguity and answer leakage it will not catch while generating. Junior writer, then sub-editor. |
| **Batch generation, count in Python** | Ask for "exactly 25 questions" and you get 22 or 27. Generate in fives, validate, loop until the count is met. |
| **Pseudonyms, not names** | Analytics need a stable per-student key over time; they never need the name. So the name never leaves the database. |
| **Mock provider** | Demos survive bad wifi, and CI runs with no API key and no cost. |

---

## Prompt engineering

Every template follows the same shape — role, hard constraints, fenced context,
task, exact JSON schema — and lives in `app/services/prompts/templates.py`.

- **Grounding**: "use only the provided context; if it isn't covered, list it under
  `coverage_gaps`." Output carries citations back to chapter and chunk.
- **Temperature by task**: `0.2` for quizzes and answer keys, `0.8` for activities.
- **Distractor rationale**: every wrong option must name the misconception it catches,
  which forces the model to design distractors rather than pad.
- **Bloom's tagging**: makes "your quiz is 80% recall" a visible number, not a hunch.
- **Concept tags**: reused consistently, because they are the join key for gap analysis.
- **Untrusted content is fenced** in `<SOURCE>` tags and stripped of instruction-like
  text before it ever enters a prompt.

---

## Testing

Deterministic tests first, because they catch most real failures in microseconds:
two correct answers, empty stems, timings that don't add up, a leaked tenant row,
an injection that got through. Then a golden dataset of fixed requests with approved
outputs, run on every prompt version bump. Then LLM-as-judge scoring on grounding and
clarity, tracked per prompt version so a regression is visible before it ships.

```
16 passed in 0.86s
```

---

## Security and PII

Students are minors, so this is the part that has to be right.

- **Names never reach the model.** Roll numbers are hashed with a per-deployment salt
  at the API boundary and discarded. Everything downstream sees `a3f9…`.
- **Tenant isolation** by construction in the repository layer; on Postgres this is
  backed by row-level security so an application bug still can't cross tenants.
- **Prompt injection** in uploaded documents is stripped and logged, not executed.
- **PII sweep** for emails, phone numbers and ID numbers before text is stored.
- **Append-only audit log**: who generated what, from which sources, when.
- **Zero-retention** flag on the model API; no training on customer data.

Relevant regime: India's DPDP Act 2023 (children's data, verifiable parental consent,
no behavioural tracking of minors). FERPA/COPPA apply for US deployments.

---

## What's stubbed in this prototype

Named honestly, because judges ask:

- **Embeddings** use a local hashing bag-of-words model, not a trained encoder. It sits
  behind an `Embedder` interface; swapping in a real one is a single class.
- **Async jobs**: generation is synchronous. Production puts it on Celery + Redis,
  since a 30-question quiz with a critic pass takes ~40s and HTTP requests time out.
- **PDF ingestion** takes pasted text; the parse step (Docling or similar) is the only
  missing piece before it takes files.
- **Auth** is API keys. Production swaps `resolve_current_user` for OIDC/JWT.
- **Style memory** is seeded, not yet learned — the field is wired through generation,
  the update-on-accept step is not built.

---

## Business case

A teacher spends 8–10 hours a week on preparation. A 40% cut returns roughly 4 hours
per teacher per week — for a 60-teacher school, about 240 hours a week redirected from
paperwork to teaching.

The metric that matters more is in `concept_mastery`: mastery percentage per class per
concept over time. Because it's stored, you can show the curve rising after remedial
lessons — the difference between claiming impact and measuring it.

Next: regional-language voice input, parent progress summaries, Google Classroom
integration, district-level curriculum gap analytics.
