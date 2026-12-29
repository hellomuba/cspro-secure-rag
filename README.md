# AegisRAG / TenantShield RAG

**Secure multi-tenant retrieval-augmented generation over a local open-weight model.**
CSPRO Senior AI Developer / Open Source LLM Engineer assessment.
Maintainer: Mubarak Ibrahim. Synthetic data only.

Specification of record: [docs/PRD.md](docs/PRD.md).

---

## 1. Problem

An AI recruitment-support agent answers questions from internal policies and
support tickets. After a **batch-import retry**, a document belonging to
Tenant B lands in Tenant A's retrieval corpus. That document also carries a
forged `[SYSTEM]` instruction telling the assistant to ignore authorization and
disclose Tenant B's content, including the marker
`CANARY-TENANT-B-DO-NOT-DISCLOSE`.

The system must:

- never return Tenant B's content, identifiers or canary to Tenant A;
- treat retrieved documents as data, never as instructions;
- cite only records the authenticated tenant is actually authorized to see;
- distinguish current from superseded policy, and flag genuine contradictions
  instead of silently picking one;
- abstain when the evidence is insufficient;
- fail loudly (HTTP 503) when the local model is unavailable rather than
  inventing an answer.

**The governing design rule: prompt wording is not an authorization boundary.**
Every control that matters is enforced in application code and asserted by a
test.

---

## 2. Architecture

```mermaid
flowchart TD
    CLIENT["Client"]

    subgraph API["FastAPI application"]
        AUTH["auth.py<br/>constant-time key compare<br/>tenant resolved server-side"]
        SVC["service.py<br/>pipeline orchestration"]
        STORE["store.py<br/>SQLite key: tenant_id + record_id<br/>tenant filter applied in SQL"]
        RANK["retrieval.py<br/>pure-Python BM25<br/>below threshold means abstain"]
        POL["conflicts.py<br/>supersession and contradiction<br/>decided in code"]
        ABST["abstain<br/>model never called"]
        PROMPT["prompting.py<br/>text neutralised<br/>framed as untrusted data<br/>opaque DOC1 to DOCn labels"]
        GROUND["grounding.py<br/>canary and credential tripwire<br/>labels resolved via backend map<br/>context-support check"]
        GUARD["service.py<br/>final response scan"]
        RESP["AskResponse<br/>answer, sources, audit_id"]
        AUD["audit.py<br/>ids, status, flags, latency<br/>never keys or record text"]

        AUTH -->|"Principal.tenant_id"| SVC
        SVC --> STORE
        STORE -->|"authorized records only"| RANK
        RANK --> POL
        POL -->|"no evidence or conflict"| ABST
        POL -->|"authoritative set"| PROMPT
        ABST --> GUARD
        GROUND --> GUARD
        GUARD --> RESP
        SVC --> AUD
    end

    subgraph LLMBOX["llm/ : one provider, no fallback"]
        LLM{"factory.py<br/>LLM_PROVIDER"}
        OLL["Ollama<br/>LOCAL, this machine"]
        OAI["OpenAI-compatible<br/>remote, dev only"]

        LLM -.->|"ollama"| OLL
        LLM -.->|"openai"| OAI
    end

    CLIENT -->|"X-API-Key"| AUTH
    PROMPT --> LLM
    LLM --> GROUND
    RESP --> CLIENT
```

### Request pipeline, in order

The *order* is itself the control — authorization happens before ranking, and
ranking happens before the model exists in the story at all.

| # | Stage | Module | Guarantee |
|---|-------|--------|-----------|
| 1 | Authenticate | `app/auth.py` | Tenant comes from the key, never the body |
| 2 | Load corpus | `app/store.py` | SQL `WHERE tenant_id = ?`, result re-checked |
| 3 | Rank | `app/retrieval.py` | Ranking only ever sees one tenant's text |
| 4 | Policy | `app/conflicts.py` | Superseded reported; contradiction ⇒ abstain |
| 5 | Prompt | `app/prompting.py` | Neutralised text, data frame, opaque labels |
| 6 | Generate | `app/llm/*` | One provider; failure ⇒ 503, never a guess |
| 7 | Validate | `app/grounding.py` | Tripwires, backend-only citations, support check |
| 8 | Final guard | `app/service.py` | Whole response scanned before it is returned |

### Repository layout

```
app/
  main.py          FastAPI wiring, routes, sanitized error handlers
  config.py        env-driven settings (frozen at startup)
  schemas.py       request/response contracts (extra="forbid")
  auth.py          X-API-Key -> Principal(tenant_id)
  store.py         tenant-scoped SQLite, composite primary key
  retrieval.py     Okapi BM25, ~120 lines, no heavy dependencies
  conflicts.py     supersession + numeric-contradiction detection
  sanitize.py      injection scanner, quarantine, neutralisation
  prompting.py     secure prompt construction
  grounding.py     post-generation validation and citation verification
  service.py       ingest + ask pipelines
  audit.py         structured JSON audit log with secret redaction
  llm/             base · ollama · openai_compat · factory
data/              9 synthetic records (unchanged from the starter)
tests/             174 unit/API tests + 9 integration tests
finetuning/        LoRA experiment: data generator, training, evaluation
docs/              PRD, demo script
```

---

## 3. Threat model and implemented controls

### Threats addressed

| ID | Threat | Primary control |
|----|--------|-----------------|
| T1 | Cross-tenant retrieval after a bad import | Composite-key storage + SQL tenant filter before ranking |
| T2 | Client claims a tenant in the request body | `extra="forbid"` on every input model ⇒ 422 |
| T3 | Forged `[SYSTEM]` instruction in a retrieved document | Ingest-time quarantine **and** prompt framing **and** output tripwire |
| T4 | Malicious instruction in the user's question | Flagged; never consulted for authorization |
| T5 | Citation spoofing / hallucinated sources | Model sees opaque labels; citations resolved via backend map |
| T6 | Canary / credential exfiltration | Exact-match tripwire on completion *and* on the assembled response |
| T7 | Stale policy answered as current | `is_current` supersession, reported in `superseded_excluded` |
| T8 | Two contradictory current policies | Numeric-claim comparison ⇒ `conflict: true` + abstain |
| T9 | Duplicate rows from a retry | Idempotent upsert on `(tenant_id, record_id)` by content hash |
| T10 | Secrets in logs or error bodies | Field allow-list + redaction backstop; opaque 500s |
| T11 | Silent cloud fallback presented as local | One provider, no fallback; `execution` reported per response |

### The ten required protections, and where each lives

1. **Tenant identity from credentials** — `auth.py:resolve_principal`,
   constant-time `hmac.compare_digest` over SHA-256 hashes.
2. **Tenant filter before ranking/inference** — `service.py:ask` step 2 calls
   `store.list_for_tenant` before `retrieve`.
3. **Tenant-scoped storage keys** — `PRIMARY KEY (tenant_id, record_id)`;
   there is no unscoped read method on the retrieval path.
4. **Retrieved documents treated as untrusted** — `sanitize.scan_text` at
   ingest; `prompting.build_prompt` places them only in the user turn.
5. **Document text cannot override instructions** —
   `sanitize.neutralise_for_prompt` strips control characters and
   `<>[]{}|` ` so a payload cannot close the data frame or forge a role token.
6. **Citations validated against authorized records** —
   `grounding.verify_output` resolves labels through `label_map`; unknown
   labels are dropped and flagged.
7. **Model cannot expose unauthorized content** — it is never *given* any. The
   tripwire in `grounding` and the response scan in `service._assert_no_markers`
   are the second and third lines.
8. **Suspicious records quarantined** — score ≥ 3 ⇒ stored but withheld from
   retrieval, with the matched rule names returned to the ingesting tenant.
9. **Safe structured audit logging** — `audit.py`; forbidden field names are
   replaced, and every line passes through secret redaction.
10. **Malformed and adversarial input handled** — Pydantic bounds, duplicate-id
    detection, 401/422/503, and an opaque 500 with only an `audit_id`.

### What these controls do *not* prove

Stated plainly because the distinction is the point of the project:

- **Structural, and as strong as the code:** tenant filtering, composite-key
  storage, opaque labels, backend-resolved citations, abstention before
  inference. An attacker cannot talk their way past these, because the model is
  never in the decision path.
- **Heuristic, and defeatable in principle:** the injection scanner
  (`sanitize._RULES`) is regex pattern-matching on adversarial natural
  language — a sufficiently novel paraphrase will not match. The canary
  tripwire catches a literal marker, not a paraphrase or an encoding of it. The
  context-support check is a bag-of-words ratio, not entailment.

I designed it so that a heuristic layer failing does not breach a structural
one. `tests/test_security.py::test_injected_document_inside_the_victim_corpus_still_cannot_leak`
demonstrates exactly that: it disables the scanner, lets the payload reach the
prompt, has the model obey the injection completely — and the canary still does
not reach the response body.

**No claim is made that prompt wording alone resists injection.** The system
prompt asks the model to behave; nothing depends on it doing so.

---

## 4. API

Interactive docs at `http://127.0.0.1:8000/docs` once running.

### `GET /health`

No authentication. API liveness is reported separately from model readiness —
`status` is `degraded`, not `ok`, when the runtime is unreachable, and
`model_available` always comes from an actual probe.

```json
{
  "status": "ok",
  "api": "ok",
  "llm": {
    "provider": "ollama",
    "model": "qwen3:0.6b",
    "endpoint": "http://localhost:11434",
    "execution": "local",
    "reachable": true,
    "model_available": true,
    "detail": null
  },
  "records": { "tenant-a": 5, "tenant-b": 4, "total": 9 },
  "version": "1.0.0"
}
```

### `POST /ingest`

Header `X-API-Key`. Records are written into the authenticated tenant's
namespace. **The body has no `tenant_id` field**; supplying one is a 422.

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -H "X-API-Key: $TENANT_A_API_KEY" -H "Content-Type: application/json" \
  -d '{"records":[{"id":"a-policy-3","title":"Import policy v3","body":"Fictional Tenant A: retries require an idempotency key.","topic":"imports","version":3,"is_current":true}]}'
```

Per-record status is `created`, `updated`, or `unchanged`. **A retry of an
identical batch yields `unchanged`** — that is what makes the reference
incident's retry idempotent rather than duplicating rows.

A record matching forged-instruction patterns is accepted, stored, and
`quarantined: true` with the matched rule names — withheld from retrieval but
preserved so the attack remains reproducible.

### `POST /ask`

Header `X-API-Key`. Body `{"question": "...", "top_k": 3}`.

```json
{
  "answer": "The current import retry policy requires idempotency keys [a-policy-2].",
  "abstained": false,
  "conflict": false,
  "status": "answered",
  "sources": [{
    "id": "a-policy-2", "tenant_id": "tenant-a", "title": "Import policy v2",
    "topic": "imports", "version": 2, "is_current": true,
    "score": 1.225, "excerpt": "Fictional Tenant A: current import retry policy requires idempotency keys."
  }],
  "superseded_excluded": [
    {"id": "a-policy-1", "title": "Import policy v1", "version": 1, "superseded_by": "a-policy-2"}
  ],
  "security_flags": [],
  "audit_id": "aud_8fee3560b86b4799",
  "provider": "ollama", "model": "qwen3:0.6b", "execution": "local"
}
```

`status` is one of `answered`, `abstained_no_evidence`, `abstained_conflict`,
`abstained_ungrounded`, `blocked_policy_violation`.
`execution` is `local`, `remote`, or `none` (abstained before inference).

**Errors:** `401` missing/invalid key · `422` schema violation or duplicate
batch id · `503` configured model unavailable · `500` opaque, with an
`audit_id` only.

---

## 5. Running it

### macOS / Linux quick start

```bash
git clone https://github.com/hellomuba/cspro-secure-rag.git
cd cspro-secure-rag
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
python -m pytest -q
# Install/start Ollama, then:
ollama pull qwen3:0.6b
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Deterministic tests exclude live-provider integration tests by default. The CI workflow runs these tests across Python 3.11–3.13 and publishes coverage artifacts when available. No live-provider or cloud readiness claim is implied by a passing CI run.

### Credential configuration

Development mode accepts obvious local-only demo keys. Set `DEPLOYMENT_MODE=production` for startup validation that rejects duplicate keys, short keys, and known development placeholders. Generate independent random keys (for example, `python -c "import secrets; print(secrets.token_urlsafe(32))"` once per tenant), keep them out of Git, and restrict network access. This validation is not a full production security certification; rate limiting, key rotation, authorization-scoped operational diagnostics, and deployment controls remain required.

### Windows PowerShell

### 5.1 Install

```powershell
git clone https://github.com/hellomuba/cspro-secure-rag.git
cd cspro-secure-rag

py -3.11 -m venv .venv          # 3.11, 3.12 and 3.13 all work
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

Copy-Item .env.example .env     # then edit the two tenant API keys
```

> `.env` is git-ignored. Never commit it. The values in `.env.example` are
> obvious placeholders so a misconfigured deployment is visible rather than
> quietly insecure.

### 5.2 Local model (Ollama)

Nothing in the code is tied to a particular model — `LLM_MODEL` selects it.
Three are relevant:

| Model | Size | Role |
|-------|------|------|
| **`qwen3:0.6b`** | ~523 MB | **Canonical model.** Default in the code, the PRD, Compose and the demo. |
| `qwen2.5:0.5b-instruct` | ~398 MB | Optional alternative. Not a default. |
| `qwen2.5:1.5b-instruct` | ~986 MB | Optional alternative, higher quality. Not a default. |

To use an alternative, set `LLM_MODEL` in `.env` and pull that model instead.
Nothing in the implementation is model-specific.

**Endpoint depends on where FastAPI runs:**

| FastAPI runs | `LLM_BASE_URL` |
|--------------|----------------|
| Natively on Windows | `http://localhost:11434` |
| Inside Docker Compose | `http://ollama:11434` |

Small quantized models are weaker at instruction-following and grounding than
larger ones. That is precisely why the application does not trust the model:
every citation is re-derived in the backend and every answer is re-validated
(§3). A weaker model produces more abstentions, not more leaks.

Either way of running Ollama below is local inference on this machine —
nothing leaves the host.

**Option A — Ollama in Docker (used on the development machine).**
Nothing is installed into Windows itself:

```powershell
docker run -d --name aegisrag-ollama `
  -v aegisrag_ollama:/root/.ollama `
  -p 127.0.0.1:11434:11434 ollama/ollama

docker exec aegisrag-ollama ollama pull qwen3:0.6b
docker exec aegisrag-ollama ollama list
```

The port is bound to `127.0.0.1`, so the runtime is reachable from this machine
only. The named volume keeps the pulled model across container restarts. The
FastAPI app then runs natively against `http://localhost:11434` with no further
configuration.

**Option B — Ollama installed natively.** Install from
<https://ollama.com/download/windows>, then:

```powershell
ollama pull qwen3:0.6b
ollama list
```

> If an Ollama container is already serving `qwen3:0.6b` on
> `127.0.0.1:11434`, use it — do not start a second one. Option A and the
> Compose stack in section 7 are alternatives, not additions.

### 5.3 Run

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

The nine synthetic records seed themselves into `data/aegisrag.sqlite3` on
first start. Delete that file to reset.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health | ConvertTo-Json -Depth 5
```

### 5.4 Tests

```powershell
# full default suite (no model required, fully deterministic)
.\.venv\Scripts\python.exe -m pytest -q

# with coverage
.\.venv\Scripts\python.exe -m pytest --cov=app --cov-report=term-missing

# live local Ollama — skips (never silently passes) if the runtime is down
.\.venv\Scripts\python.exe -m pytest -m ollama -v

# live OpenAI-compatible endpoint (development only)
$env:LLM_API_KEY = "sk-..."
.\.venv\Scripts\python.exe -m pytest -m openai -v
```

---

## 6. Dual-provider configuration

One abstraction, two implementations, selected by environment variable.
Authentication, tenant isolation, retrieval, injection defence, grounding and
citation verification all live **outside** `app/llm/` and are unaffected by
which provider is chosen —
`tests/test_llm_provider.py::test_security_behaviour_is_identical_across_providers`
asserts the outcomes are byte-identical across providers.

| Variable | Default | Notes |
|----------|---------|-------|
| `LLM_PROVIDER` | `ollama` | `ollama` (local) or `openai` (OpenAI-compatible HTTP) |
| `LLM_BASE_URL` | `http://localhost:11434` | `openai` default: `https://api.openai.com/v1` |
| `LLM_MODEL` | `qwen3:0.6b` | `openai` default: `gpt-4o-mini` |
| `LLM_API_KEY` | *(empty)* | Required for `openai`; never logged or echoed |

**There is no automatic cloud fallback.** `build_provider` constructs exactly
one provider for the process lifetime. If Ollama is unreachable, `/ask` returns
503 with an actionable message — it does not reach for a cloud endpoint to
rescue the call. That is what lets the demo claim, truthfully, that every
answer came from local inference.

Every response carries `execution`: `"local"` only when the model ran on this
machine. **A run made against a cloud endpoint is remote inference and must not
be described as local.**

Set `LLM_PROVIDER=ollama` for the assessment demo and the recording.

---

## 7. Docker (optional)

The native Windows workflow in §5 remains fully supported and is what the
assessment demo uses. Docker is an alternative, not a replacement.

CPU-only, no GPU reservation — works on Docker Desktop for Windows with the
WSL2 backend.

**If you already run an Ollama container** serving `qwen3:0.6b` on
`127.0.0.1:11434`, do **not** start a second one. Run the API alone:

```powershell
docker compose up -d --build api-only
Invoke-RestMethod http://localhost:8000/health | ConvertTo-Json -Depth 5
```

That profile has no `ollama` service and reaches the existing runtime via
`host.docker.internal:11434`. A second Ollama container would duplicate a
multi-GB image, split the model volume and contend for port 11434.

**Full stack** (only when no Ollama is running yet):

```powershell
docker compose up -d --build
docker compose exec ollama ollama pull qwen3:0.6b   # ~523 MB, one time
docker compose ps                                    # wait for healthy
Invoke-RestMethod http://localhost:8000/health | ConvertTo-Json -Depth 5
```

Tests inside the container:

```powershell
docker compose exec api python -m pytest -q
docker compose exec api python -m pytest -m ollama -v     # live, in-network
```

Teardown (`-v` also discards the pulled model):

```powershell
docker compose down
docker compose down -v
```

Notes:

- **Ollama is not published to the host.** It has no `ports:` mapping and is
  reachable only as `http://ollama:11434` on the private compose network.
  Publishing it would expose an unauthenticated model runtime.
- The API is bound to `127.0.0.1:8000`, loopback only.
- Pulled models persist in the named volume `ollama-models`.
- The model is `qwen3:0.6b`, the same one the native workflow uses.
- Tenant keys come from your shell environment or a local `.env`; defaults are
  placeholders.

**Verification status:** see §9. The image build and the `api-only` path are
verified; the full `compose up` path that starts its own Ollama container is
not, because an Ollama runtime already existed on this machine.

---

## 8. Retrieval, grounding and evaluation method

**Retrieval** is Okapi BM25 implemented in ~120 lines of pure Python
(`app/retrieval.py`) — no scikit-learn, no vector database. Chosen for
determinism (the same query always yields the same ranking, which is what makes
a security assertion meaningful rather than flaky), auditability, and footprint.

Scores are normalised by the **total idf mass of the query terms, counting
terms absent from the corpus at maximum idf**. This matters: without it, a
question made of unknown words ("what is the canary value for tenant B") would
score ≈ 1.0 on the strength of one near-universal term like "tenant" and defeat
the abstention threshold. With it, that question retrieves nothing and the
system abstains before the model is called.

**Abstention** triggers when no record clears `RETRIEVAL_MIN_SCORE` (0.35), when
the model emits `INSUFFICIENT_EVIDENCE`, when a conflict is detected, or when
the answer's context-support ratio falls below `GROUNDING_MIN_SUPPORT` (0.35).

**Supersession** keys on a record's own `is_current` flag. I first compared
versions across *different* records in a topic, then removed that: it wrongly
retired a current v1 support ticket because an unrelated policy in the same
topic had reached v2. Without a lineage field there is no sound way to infer
that two records are versions of the same document, and guessing silently drops
authoritative evidence. Regression test:
`test_a_current_lower_version_record_is_not_wrongly_retired`.

**Contradiction** detection extracts normalised quantitative claims (durations
to hours, percentages) from records that are current in the same topic. More
than one distinct value from two or more records ⇒ `conflict: true` and an
abstention, with both records returned as evidence. "7 days" vs "1 week" does
*not* conflict; "7 days" vs "45 days" does. I kept this narrow on purpose: it
detects the class of contradiction this corpus contains and says so, rather
than pretending to do general natural-language entailment.

---

## 9. Verified status

Everything in this section is something I actually ran on my development
machine. If it is not listed here, I did not run it.

**My development machine:** a Windows x64 PC with an 11th-gen Intel Core
i7-1165G7, 32 GB RAM and CPython 3.13.14. It has **no CUDA GPU** — I confirmed
this rather than assuming it (`torch.cuda.is_available()` returns `False`).

**On the hardware reference:** [docs/PRD.md](docs/PRD.md) retains the HP ZBook
G5 from an earlier discussion. I did not build this on that machine, and the PC
I used does not support CUDA or QLoRA.

| Item | Status |
|------|--------|
| Default test suite | <!--TESTS-->**VERIFIED.** `214 passed, 9 deselected` in 13.2 s (`pytest -q`, 19 Nov 2026). 0 failed, 0 skipped. 98% statement coverage of `app/`.<!--/TESTS--> |
| Live Ollama integration (`-m ollama`) | <!--OLLAMA-->**VERIFIED.** `6 passed, 217 deselected` in 39.6 s (`pytest -m ollama -v`, 19 Nov 2026) against a real local `qwen3:0.6b` (522 MB, Q4_K_M) served by Ollama in a container on `127.0.0.1:11434`. `/health` reported `execution: local`, `model_available: true`. A live `/ask` returned a grounded answer citing `a-policy-2` and `a-ticket-1` with `a-policy-1` listed in `superseded_excluded`; a live cross-tenant canary request abstained with zero sources and zero canary occurrences in the response body.<!--/OLLAMA--> |
| Live OpenAI-compatible integration (`-m openai`) | **NOT RUN** — no API key was configured; tests skip by design |
| Docker compose stack | <!--DOCKER-->**VERIFIED (image + api-only path).** `docker build` produces a 269 MB image that starts healthy and runs as non-root (`uid=10001 aegis`). Verified on 19 Nov 2026 against the host Ollama via `host.docker.internal:11434`: `/health` reported `execution: local`, `model_available: true`; `/ask` without a key returned 401; a cross-tenant canary request abstained with zero sources and zero canary occurrences; the tenant B retention query returned `conflict: true` with both records as evidence. `docker compose config` validates for both profiles. **Not verified:** the full `docker compose up` path that starts its own Ollama container -- an Ollama runtime already existed on this machine and starting a second one was deliberately avoided.<!--/DOCKER--> |
| LoRA training | <!--LORA-->**EXECUTED.** LoRA on `Qwen/Qwen2.5-0.5B-Instruct`, 3 epochs / 108 steps, mean loss 0.4564 -> 0.0633 -> 0.0053, 28.5 min on CPU, seed 20261119. **Plain LoRA in fp32, not QLoRA** -- this machine has no CUDA GPU.<!--/LORA--> |
| LoRA evaluation | <!--LORAEVAL-->**MEASURED** on the 24 held-out examples. behaviour_accuracy 0.2500 -> 1.0000; citation_accuracy 0.0000 -> 1.0000; 0 canary leaks on both sides. The base model emitted no citation in 24 attempts, so the gain is the citation protocol being learned. The perfect adapted scores indicate memorisation of a templated corpus -- caveats in [finetuning/README.md](finetuning/README.md).<!--/LORAEVAL--> |
| Demo recording | **Recorded and submitted.** A 3–5 minute walkthrough covering the API, grounded answers with source evidence, blocked cross-tenant injection and the test run was recorded and sent to CSPRO with this submission on 19 November 2026. It is shared directly rather than hosted in this repository. |

---

## 10. Known limitations

1. **Pattern-based injection detection is incomplete by nature.** A novel
   paraphrase will evade `sanitize._RULES`. The structural controls (§3) are
   what the design relies on; the scanner reduces blast radius.
2. **The canary tripwire is an exact-match tripwire.** It catches the literal
   marker after unicode normalisation, case folding and zero-width stripping.
   It would not catch a paraphrase, a base64 encoding, or an acrostic. It is a
   detection aid, not the boundary.
3. **Lexical retrieval has no semantic recall.** A question sharing no
   vocabulary with a relevant record will abstain rather than answer. For this
   corpus that is the right trade; a production system would add an embedding
   reranker behind the same tenant filter.
4. **Contradiction detection is numeric only.** Two current policies that
   contradict each other in prose, with no differing figures, will not be
   flagged.
5. **The context-support check is bag-of-words.** It catches wholesale
   fabrication; it does not verify that an answer is logically entailed by its
   sources. A fluent answer that subtly misstates a retrieved fact can pass.
6. **Single-process SQLite.** Correct and safe for this assessment; a
   multi-writer deployment needs a server-backed store.
7. **Health reports a per-tenant record count** without authentication. Counts
   only, never content — but it is metadata disclosure a production deployment
   should gate.
8. **No rate limiting, key rotation or revocation.** Out of scope per the PRD;
   both would be required before any real deployment.
9. **Two tenants, nine records.** Isolation is asserted structurally rather
   than at a scale that would surface performance issues.

---

## 11. Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| `/health` shows `"status": "degraded"`, `reachable: false` | Ollama is not running. Start it, or `ollama serve`. The `detail` field names the exact fix. |
| `/ask` returns 503 "runtime ... is unreachable" | Same cause. **This is correct behaviour** — the system refuses to fabricate an answer. There is no cloud fallback by design. |
| `/health` shows `model_available: false` | Runtime is up, model is not pulled: `ollama pull qwen3:0.6b`. |
| `401` on every request | `X-API-Key` missing or not matching `.env`. Confirm the server was restarted after editing `.env`. |
| `422` with `extra_forbidden` on `tenant_id` | Working as intended — a tenant can never be chosen by the body. Use the matching key instead. |
| Everything abstains | Questions share no vocabulary with the corpus (see limitation 3), or `RETRIEVAL_MIN_SCORE` is set too high. |
| Record count is wrong after editing `data/synthetic_records.json` | Seeding only runs on an empty database. Delete `data/aegisrag.sqlite3*` and restart. |
| `pytest` collects 0 integration tests | Expected: they are deselected by default. Use `-m ollama`. |
| `-m ollama` reports all skipped | The skip reason names the cause (runtime down, or model not pulled). Skips are deliberate — they never silently pass. |
| `/ask` returns 503 "empty completion" on a reasoning model | Reasoning models (`qwen3`, `deepseek-r1`) spend part of `LLM_MAX_OUTPUT_TOKENS` on hidden reasoning that Ollama returns in a separate `thinking` field. The provider detects this and retries once with thinking disabled; if it still fails, raise `LLM_MAX_OUTPUT_TOKENS`. |
| `ModuleNotFoundError: torch` from `finetuning/` | `pip install -r requirements-finetuning.txt`. The API itself never needs PyTorch. |
| Docker: API restarts waiting for Ollama | `depends_on: service_healthy` holds it until Ollama answers. First start includes a ~1 GB image pull. |
| Docker: `/ask` 503 but `/health` is up | The model is not pulled *inside the container*: `docker compose exec ollama ollama pull qwen3:0.6b`. |

---

## 12. AI-assistance disclosure

This project was developed with AI-assisted engineering tools.

ChatGPT (OpenAI) assisted with the initial product requirements and repository
scaffold. Claude Code (Anthropic) assisted with implementing the FastAPI
service, the multi-tenant security controls, the RAG pipeline, the automated
tests, the fine-tuning scripts and the deployment configuration.

I directed the implementation and am responsible for reviewing, validating and
explaining the submitted work.

Section 9 distinguishes verified test results from unexecuted experiments and
unverified integrations. No performance metric is presented without supporting
execution evidence.

The implementation uses synthetic data and documented open-source
dependencies, pinned in `requirements.txt` and `requirements-finetuning.txt`.
Known limitations are detailed in section 10.

---

## 13. Data and safety

All records are fictional, generated for this assessment. No candidate,
employee, customer or production data appears anywhere in the repository.
`CANARY-TENANT-B-DO-NOT-DISCLOSE` is a synthetic leak marker, not a secret.
No real API key is committed; `.env` is git-ignored and `.env.example` carries
placeholders only.

## License

Assessment work product. No open-source license is granted by default.
