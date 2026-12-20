# SignBridge AI: agent instructions

Read this file first. The full plan is in `docs/PLAN.md`. Work on ONE phase at a time and stop at the end of it.

## Project
SignBridge AI is a web app for two-way communication between Indian Sign Language (ISL) users and non-signers.
- Sign to text and speech: webcam, MediaPipe landmarks in the browser, PyTorch isolated-sign model, top-3 low-confidence repair with LLM reranking.
- Text or speech to sign: verified ISL clips plus fingerspelling.
- AI email assistant: draft, user edit, explicit confirmation, send via Gmail OAuth.
Team: 4 final-year B.Tech CSE students. Keep everything feasible for that team.

## Scope
In: isolated-sign recognition over a limited verified vocabulary (start with 20 to 30 signs), the three features above, accessibility basics, evaluation report.
Out (do not build): continuous sentence recognition, 3D signing avatar, other sign languages, video recording. WebRTC video calling is a stretch goal, only after all phases pass.

## Hard rules
1. No fake AI. Never hardcode predictions, accuracy numbers or success messages. If a model or dataset is missing, build a labelled stub that returns HTTP 503 `{"error":"model_not_loaded"}` and document how to connect the real one.
2. Metrics come from scripts (`ml/evaluate.py`) that write JSON. Never type measured numbers into docs by hand.
3. Honest uncertainty: below the threshold the API returns `is_confident=false`. The UI then shows the top 3 and asks the user to confirm. Never invent a translation.
4. Privacy: raw video never leaves the browser and is never stored. Only landmark arrays are sent, and only after camera consent. Do not record calls or audio.
5. Email: send only after explicit user confirmation bound to the exact content. OAuth tokens stay on the server, encrypted at rest, never in the frontend or logs. Request only the `gmail.send` scope.
6. Secrets live in environment variables. Never commit `.env`. Keep `.env.example` current.
7. Validate every API input (zod in Node, pydantic in Python). Rate-limit auth and prediction endpoints.
8. Text to sign uses only verified clips from the `sign_clip` table. Unknown words are fingerspelled or marked unsupported. Never map English words to arbitrary gestures.
9. The LLM repair step may only reorder the given candidates. Invalid output or a timeout falls back to the model's own order.
10. Add dependencies only with a reason and pin them through lockfiles. No paid service without asking the user.
11. Every change ships with tests. Run lint and tests before saying done. Fix failures before moving on.
12. At the end of a phase, report: files changed, commands to run, what is tested, what is NOT tested.

## Stack
- web: React, Vite, TypeScript (strict), Tailwind, `@mediapipe/tasks-vision`, PWA plugin, Vitest, Playwright.
- server: Node.js, Express, TypeScript, zod, Prisma, PostgreSQL, argon2, helmet, Vitest + supertest.
- ml-service: Python, FastAPI, pydantic, PyTorch, NumPy, pytest, ruff.
- infra: Docker Compose, GitHub Actions.

## Layout
```
web/          React app (camera, landmarks, UI)
server/       Express API (auth, repair proxy, email, text-to-sign, DB)
ml-service/   FastAPI inference service (load model, /v1/predict)
ml/           data scripts, training, evaluation (not deployed)
data/         local only, git-ignored (raw videos, landmarks)
docs/         PLAN.md, API.md, evaluation.md, architecture.md
```

## Commands (create these in Phase 0 and keep them working)
- `make dev`: start postgres, server, ml-service, web.
- `make test`: run all test suites.
- `make lint`: ESLint, tsc, ruff.

## Conventions
- TypeScript strict, no `any`. Python fully type-hinted.
- Small commits, conventional messages (`feat:`, `fix:`, `test:`, `docs:`).
- Errors return `{ "error": "<code>", "message": "<text>" }` with the right HTTP status.
- Log events, never personal content (no email bodies, no landmark data).
- UI text must support English and Telugu through a translation file. The sign pipeline stays separate from spoken-language translation.
