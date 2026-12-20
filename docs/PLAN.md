# SignBridge AI: implementation plan

Put this file at `docs/PLAN.md`. Put `AGENTS.md` at the repo root.

## 0. How to use this with Claude Code, Antigravity and Codex

| Tool | Instruction file it reads | Setup |
|---|---|---|
| Codex (ChatGPT) | `AGENTS.md` at repo root | Nothing extra. |
| Antigravity | `AGENTS.md` or `GEMINI.md` in the workspace | Nothing extra. Open the repo root as the workspace. |
| Claude Code | `CLAUDE.md` | Create `CLAUDE.md` containing one line: `@AGENTS.md` |

Workflow for every phase:
1. Start a fresh session in the repo.
2. Paste that phase's prompt from section 9.
3. Let the agent work, then run `make test` and `make lint` yourself.
4. Read the diff. Do not merge code nobody on the team understands.
5. Commit on a branch, open a pull request, have a teammate review.

Check these yourself, because agents get them wrong: accuracy numbers, library versions, dataset licenses, and anything about Gmail or Google OAuth rules.

## 1. Goal and scope

Build a working prototype with measured results, not a finished product.

| Feature | Target for review |
|---|---|
| A. Sign to text and speech | Isolated signs, 20 to 30 signs, top-3 repair, LLM rerank, measured top-1 and top-3 |
| B. Text or speech to sign | Verified clips for the same vocabulary, fingerspelling, unsupported words marked |
| C. Email assistant | Draft, edit, confirm, send via Gmail (test users) |
| D. Accessibility | Large text, high contrast, keyboard use, English and Telugu UI text |
| E. Evaluation | Script-generated report with signer-independent test split |

Not in scope: continuous sentence recognition, 3D avatar, video calling (stretch only).

## 2. Architecture

```
Browser (web/)
  camera -> MediaPipe landmarks (in browser) -> sign segmenter
        |  landmark array only (no video)
        v
Server (server/, Express)  --auth, rate limit, validation-->
  /api/predict  ---------------------------> ML service (ml-service/, FastAPI)
  /api/repair   -> LLM provider (Gemini API or local Ollama)     |
  /api/email/*  -> Gmail API (OAuth, gmail.send)                 v
  /api/text-to-sign -> sign_clip table                      PyTorch model
  PostgreSQL (users, consent, tokens, audit, clips)
```

Data flow, sign to speech:
1. User allows the camera. The browser extracts landmarks per frame.
2. The segmenter cuts one sign (start and end).
3. The sequence is resampled and sent to `/api/predict`.
4. The ML service returns the top 3 with confidences and `is_confident`.
5. If confident, the sign is added to the sentence. If not, the UI shows 3 choices (optionally reranked by the LLM) and the user taps one.
6. Confirmed signs become text, captions and speech (Web Speech API).

The ML service is independent: the model can be replaced without touching the rest of the app.

## 3. Data and model

### 3.1 Dataset
1. Check the AI4Bharat INCLUDE dataset first. Verify its license, size, sign list and whether it has signer IDs. Do not assume.
2. Choose 20 to 30 signs that exist in the data, useful for daily use (greetings, help, doctor, water, yes, no, thanks). Write them to `ml/vocab/v1.json`.
3. If a sign has too few clips, record your own with written consent from every signer. Store consent forms offline. Do not commit videos.
4. Folder format (git-ignored): `data/raw/<label>/<signer>_<take>.mp4`.
5. Record the source, license and consent status of every file in `data/MANIFEST.csv`.

### 3.2 Landmarks (same code logic in browser and in `ml/`)
- Per frame: both hands (21 points x 3), upper-body pose points (nose, shoulders, elbows, wrists), plus a presence flag per hand.
- Normalize: subtract the shoulder midpoint, divide by shoulder width. Missing hand becomes zeros with flag 0.
- Sequence: resample each sign to a fixed length (default 32 frames). Tune later.
- Keep one shared spec in `docs/landmark-spec.md` and a test that checks browser and Python output match on the same input.
- Face landmarks are optional. Add only if time remains.

### 3.3 Model
- Start with a 2-layer bidirectional GRU (hidden 128, dropout 0.3). Fallback or comparison: 1D CNN. Try a small Transformer encoder only after the baseline works.
- Training: AdamW, label smoothing, early stopping on validation, augmentation (noise, scale jitter, small time warp, frame dropout). Do not mirror-flip unless the sign is checked to be safe.
- Calibration: temperature scaling on the validation set.
- Threshold: choose the confidence threshold on validation data to hit a target precision for accepted predictions. Store it with the model.
- Save: model file, `vocab_version`, threshold and training config together.

### 3.4 Evaluation protocol
- Split by signer: train, validation and test must have different signers. If the data has no signer IDs, say so in the report and treat results as optimistic.
- Metrics: top-1, top-3, per-class precision and recall, confusion matrix, low-confidence rate, latency p50 and p95.
- Ablation: top-1 after repair with model order only, versus after LLM rerank, on the same test cases. Report both, whatever the result.
- Robustness: test different lighting, background, signing speed and signers.
- `ml/evaluate.py` writes `docs/results/*.json`. `docs/evaluation.md` is generated from them.

## 4. API contracts

ML service (`ml-service/`):
- `GET /v1/health`
- `GET /v1/vocab`
- `POST /v1/predict`
  - request: `{ "vocab_version": "v1", "frames": number[T][F] }` (T between 8 and 90)
  - response: `{ "top_k": [{"label": string, "confidence": number}] x3, "is_confident": boolean, "threshold": number, "model_version": string, "latency_ms": number }`

Server (`server/`):
- `POST /api/auth/register`, `POST /api/auth/login`, `POST /api/auth/logout`, `GET /api/me`, `DELETE /api/me` (deletes all user data)
- `POST /api/consent` (camera, microphone, email)
- `POST /api/predict` (auth, rate limit, forwards to ML service)
- `POST /api/repair`: `{ "context": string[], "candidates": [{"label","confidence"}] }` returns `{ "ranking": string[], "source": "llm" | "fallback" }`. The ranking must be a permutation of the candidate labels.
- `GET /api/text-to-sign?text=...` returns tokens of type `clip`, `fingerspell` or `unsupported`
- `GET /api/oauth/google/start`, `GET /api/oauth/google/callback`, `POST /api/oauth/google/revoke`
- `POST /api/email/draft`: `{ "input": string, "tone"?: string }` returns `{ "subject", "body" }`
- `POST /api/email/confirm`: user-reviewed `{ to, subject, body }` returns `{ "confirmationId" }` bound to a hash of the exact content
- `POST /api/email/send`: `{ confirmationId }`. Fails if the content changed or the id is used or expired.

Document every endpoint in `docs/API.md`.

## 5. Database (Prisma, PostgreSQL)

- `user`: id, email (unique), password_hash, created_at
- `user_settings`: user_id, text_size, high_contrast, language
- `consent`: id, user_id, type, granted, at
- `oauth_token`: id, user_id, provider, encrypted_refresh_token, scopes, created_at, revoked_at
- `email_audit`: id, user_id, to_domain, content_hash, status, sent_at (no email body)
- `sign_clip`: id, word, clip_path, source, license, verified_by

No raw video or audio tables. Deleting a user removes all of their rows and revokes the Google token.

## 6. Security checklist (verify in Phase 8)
- Passwords hashed with argon2. Sessions in httpOnly, secure, same-site cookies.
- helmet, CORS limited to the web origin, rate limits on auth, predict and email.
- All inputs validated. Uploads and arrays have size limits.
- OAuth tokens encrypted with a key from env. Never returned to the browser.
- Camera and microphone requested only when the user opens that feature.
- Privacy notice in the app. Data deletion and email-access revocation work.
- No secrets in Git history. `.env.example` has placeholders only.
- Dependency audit (`npm audit`, `pip-audit`) before release.

## 7. Testing
- ml: pytest for feature extraction, shapes, determinism, a tiny overfit test, API contract.
- ml-service: pytest with FastAPI test client, including the 503 stub and bad input cases.
- server: Vitest + supertest for auth, validation, repair fallback, email confirmation rules, delete-user.
- web: Vitest for components and the segmenter, Playwright smoke test (login, open camera page with a fake camera stream, see top-3 UI).
- Browser and Python landmark parity test.
- GitHub Actions runs lint and tests on every pull request.

## 8. Timeline and team (12 weeks, part-time)

| Weeks | Phase | Owner |
|---|---|---|
| 1 | P0 scaffold | all, led by D |
| 1 to 2 | P1 data and landmarks | A, B |
| 2 to 4 | P2 train and evaluate | A, B |
| 3 to 4 | P3 ML service | B |
| 3 to 6 | P4 web and server core | C, D |
| 6 to 7 | P5 LLM repair | D, A |
| 7 to 9 | P6 speech and text-to-sign | C |
| 8 to 10 | P7 email | D |
| 10 to 12 | P8 evaluation, security, docs, demo | all |

Roles: A = ML lead, B = data, evaluation and ML service, C = web, D = server, email, infra. Start P1 and P2 immediately: the model is the main risk.

## 9. Phases (each is one agent session)

### P0: Scaffold
Goal: empty but working monorepo.
Tasks: folders per AGENTS.md, Docker Compose (postgres, server, ml-service, web), Makefile, ESLint/Prettier/ruff, GitHub Actions, `.env.example`, README skeleton, `CLAUDE.md` with `@AGENTS.md`.
Done when: `make dev` starts all services, `make test` and `make lint` pass on placeholder tests, CI is green.
Prompt:
```
Read AGENTS.md and docs/PLAN.md. Implement Phase P0 only. Create the monorepo scaffold, Docker Compose, Makefile, lint config, placeholder health endpoints for server and ml-service, a placeholder web page, and GitHub Actions CI. Do not implement features. Finish with the commands to verify.
```

### P1: Data and landmarks
Goal: reproducible landmark dataset.
Tasks: `ml/extract_landmarks.py` (MediaPipe on videos), spec in `docs/landmark-spec.md`, `ml/vocab/v1.json`, `data/MANIFEST.csv` template, signer-based split script, `.npz` output per clip, tests.
Done when: a sample clip yields an array of the expected shape and the split script reports signer counts per split.
Prompt:
```
Read AGENTS.md and docs/PLAN.md section 3. Implement Phase P1 only. Build ml/extract_landmarks.py, the landmark spec doc, the vocab file format, the manifest template and a signer-independent split script. Use only the data layout described in the plan. Do not download datasets; document how I obtain them legally. Add pytest tests.
```

### P2: Train and evaluate
Goal: baseline model with honest numbers.
Tasks: `ml/train.py`, `ml/model.py` (BiGRU), augmentation, temperature scaling, threshold selection, `ml/evaluate.py` writing JSON, confusion matrix image, latency benchmark.
Done when: training runs end to end on the real landmarks, `docs/results/baseline.json` exists, and the report states the limits of the data.
Prompt:
```
Read AGENTS.md and docs/PLAN.md sections 3.3 and 3.4. Implement Phase P2 only: model, training, calibration, threshold selection and evaluate.py. Never write accuracy numbers by hand. If real data is not present, make the scripts run on a tiny synthetic fixture for tests only and say clearly that results are meaningless. Add tests.
```

### P3: ML service
Goal: FastAPI service that serves the trained model.
Tasks: `/v1/health`, `/v1/vocab`, `/v1/predict` per contract, model loader, 503 stub when no model, validation, logging, Dockerfile, tests.
Done when: `curl` with a sample array returns top-3 and `is_confident`.
Prompt:
```
Read AGENTS.md and docs/PLAN.md sections 3 and 4. Implement Phase P3 only: the FastAPI inference service for the saved model, with strict pydantic validation, a model_not_loaded stub, and tests. Do not change training code.
```

### P4: Web and server core
Goal: sign in the browser, see top-3 results.
Tasks: auth and consent in server, `/api/predict` proxy; web login, onboarding, privacy notice, camera page, MediaPipe tasks-vision, landmark extraction, sign segmenter (v1: a record button; v2: hand-motion detection), top-3 confirmation UI, sentence builder, settings (text size, contrast, language), landmark parity test.
Done when: a user can log in, sign into the camera, and confirm or pick a sign from the top 3 using the real ML service.
Prompt:
```
Read AGENTS.md and docs/PLAN.md. Implement Phase P4 only. Build server auth, consent and the predict proxy, and the web app flow from login to camera to top-3 confirmation. Extract landmarks in the browser and send only arrays. Use a record button for segmentation first. Add the parity test against docs/landmark-spec.md. Keep the UI accessible and keyboard usable.
```

### P5: LLM repair
Goal: rerank candidates safely, measure the effect.
Tasks: `LLMProvider` interface with Gemini, Ollama and a test double; `/api/repair` with constrained JSON output, permutation validation, 3-second timeout, fallback; `ml/eval_repair.py` that compares model order and LLM order on the test set; tests for malformed output.
Done when: invalid LLM output never reaches the UI and the ablation JSON exists.
Prompt:
```
Read AGENTS.md and docs/PLAN.md sections 3.4 and 4. Implement Phase P5 only. The LLM may only reorder the given candidates, at temperature 0, with strict JSON validation and a fallback to model order. Send only labels and confidences, never video or landmarks. Add provider interface, tests with a fake provider, and the ablation script.
```

### P6: Speech and text-to-sign
Goal: the reverse direction and spoken output.
Tasks: speech synthesis and captions for confirmed signs, speech input with a typed fallback, `/api/text-to-sign`, clip player, fingerspelling component, unsupported-word marking, clip admin script that requires source, license and verified_by.
Done when: typing a sentence shows clips for known words, fingerspelling for unknown words and a clear marker for unsupported phrases.
Prompt:
```
Read AGENTS.md and docs/PLAN.md. Implement Phase P6 only: text and speech output, speech input with typed fallback, the text-to-sign endpoint and player. Only use clips from the sign_clip table. Never invent gestures. Add tests.
```

### P7: Email assistant
Goal: safe email flow.
Tasks: Google OAuth (authorization code with PKCE) for `gmail.send`, encrypted token storage, revoke, draft endpoint (LLM polish), confirm and send endpoints bound to a content hash, audit table, email workspace UI with editable recipient, subject and body, tests for tampering and replay.
Done when: sending works for a test user only after confirmation, and changing the body after confirmation is rejected.
Prompt:
```
Read AGENTS.md and docs/PLAN.md sections 4 and 6. Implement Phase P7 only. Use OAuth with the gmail.send scope, encrypt tokens at rest, never expose them to the browser, and require a confirmationId bound to the exact content. Add tests for content tampering, replay and revoked access. Document the Google Cloud setup steps for me to do manually.
```

### P8: Evaluation, security, docs, demo
Goal: reviewable project.
Tasks: run full evaluation on the held-out test set across conditions, generate `docs/evaluation.md`, run the security checklist, dependency audit, finish README, `docs/API.md`, architecture diagram, deployment notes with free versus paid services, demo script and demo video.
Prompt:
```
Read AGENTS.md and docs/PLAN.md sections 3.4, 6 and 7. Implement Phase P8 only. Generate docs/evaluation.md from the JSON results (no hand-typed numbers), run the security checklist and list any failed items, complete the README and API docs, and add a free-versus-paid services table. Do not change application behavior except to fix checklist failures.
```

### Stretch: WebRTC video call
Only after P8. Two authenticated users, private room, WebSocket signaling, mute and camera controls, captions from the existing recognizer. Do not claim accuracy during calls until tested.

## 10. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Dataset does not cover your vocabulary | Shrink the vocabulary to signs that have data, or record consented clips |
| Accuracy too low for unseen signers | Report honestly, add augmentation and more signers, reduce vocabulary |
| Sign segmentation unreliable | Keep the record button as the main flow |
| LLM rerank shows no gain | Report the result. The top-3 confirmation still delivers the safety value |
| No verified clips for some words | Mark them unsupported instead of guessing |
| Google OAuth setup blocks progress | Demo with test users; keep the draft and confirm flow testable with a fake mail provider |
| Free LLM limits or privacy concerns | Switch to a local Ollama model |

## 11. Definition of done for the final review
- Working demo of A, B and C on a laptop and a phone browser.
- `docs/evaluation.md` generated from real measured results, with limits stated.
- README with install and run steps, API docs, architecture diagram, env example, Docker Compose.
- Free versus paid services table and deployment notes.
- Consent forms and clip licenses recorded. Deaf or ISL users consulted on the clips and usability, with notes kept.
