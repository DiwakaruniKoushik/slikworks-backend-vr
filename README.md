# slikworks-verificationreview-backend

Standalone verification review service for SlikWorks. Runs alongside the
HARA / FMEA / FMEDA backends, reads their data directly from the shared
`fmea_db` MongoDB, and owns its own `verification_reviews` collection.

## What this service does

- Lets reviewers and admins verify any safety analysis (HARA today,
  FMEA / STPA / TARA / FTA later) against a standard's criteria
  (ISO 26262 today, ISO 21448 / ISO 12100 / others later).
- Stores one shared verification doc per analysis (per HARA, per FMEA,
  etc.) so multiple reviewers see the same review state.
- Lets reviewers add custom questions per criterion; built-in questions
  are immutable.
- Provides a `Start Verification` endpoint that future work will wire to
  an LLM verification pass.

Editors and non-members cannot read or write verification data.

## Architecture

```
app/
├── api/v1/verification_review.py       routes (all under /projects/{project_id}/...)
├── models/verification_review.py       Pydantic v2 models
├── services/
│   ├── verification_review_service.py  CRUD on verification_reviews
│   └── verification_templates/
│       ├── __init__.py                 (standard, analysis_type) → template registry
│       └── iso26262/hara.py            built-in criteria + questions for ISO 26262 HARA
├── config.py                           env-only configuration, fail-fast on missing vars
├── db.py                               Motor connection lifecycle
├── deps.py                             Supabase auth + reviewer/admin role check
└── main.py                             FastAPI app + lifespan + CORS
```

Adding a new analysis (e.g. FMEA) is one template module + one line in
`services/verification_templates/__init__.py`. No new routes, no new service code.

## Setup

```bash
# 1. Create venv (Python 3.12 — set this up manually)
python3.12 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy env file and fill in values
cp .env.example .env
# edit .env with your Mongo URL, Supabase keys, etc.

# 4. Run
uvicorn app.main:app --reload --port 5007
```

The app refuses to start if any required env var is missing — see
`.env.example` for the full list.

## Routes

All routes are prefixed `/api/v1/projects/{project_id}/verification-reviews/`
and require the caller to be an accepted member with role `reviewer` or
`admin` on the given project.

| Method | Path | Purpose |
|---|---|---|
| GET    | `/templates?standard=...&analysisType=...` | Built-in criteria + questions for a (standard, analysis) pair |
| GET    | `/by-analysis?analysisType=...&analysisId=...` | Existing review for an analysis, or null |
| POST   | `/` | Create (or return existing) review |
| GET    | `/{review_id}` | Fetch by id |
| POST   | `/{review_id}/criteria/{criterion_id}/questions` | Add custom question |
| PATCH  | `/{review_id}/criteria/{criterion_id}/questions/{question_id}` | Edit custom question |
| DELETE | `/{review_id}/criteria/{criterion_id}/questions/{question_id}` | Delete custom question |
| POST   | `/{review_id}/start` | Transition `configuring → in_progress` |

## MongoDB collection

Collection: `verification_reviews` (in `fmea_db`)

Indexes:
- `(analysis_type, analysis_id)` unique — one shared doc per analysis
- `project_id` — for project-scoped lookups