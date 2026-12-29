# SignBridge AI

SignBridge AI is a student prototype for two-way communication between Indian Sign Language users and non-signers.

## Status

Phase P4 recognizes one Indian Sign Language sign at a time. The React app runs MediaPipe locally. Express verifies login and camera consent before forwarding landmarks to FastAPI. The sentence stays in memory in the current page.

## Try the camera

Keep the trusted `data/models/holistic_landmarker.task` and `data/models/pooled.pt` files on the host. See the data and training instructions below. With Docker Desktop running, run `make dev` at the repository root. Compose starts PostgreSQL, applies the Prisma migration, and mounts models read-only. Open [localhost:5173](http://localhost:5173) in a current Chromium browser. Use localhost for local secure cookies and camera access. A remote deployment requires HTTPS.

1. Create a local account with a password of 10 to 128 characters. Use the header to switch English/Telugu, text size and contrast.
2. Read the notice, check the consent box, choose **Enable camera**, then allow camera access. Keep shoulders and hands in view. The preview is mirrored for you. Extraction uses the original frame. The app never requests the microphone.
3. Choose **Start sign**, perform one [supported sign](ml/vocab/v1.json), then **Finish sign**. The app needs at least eight usable frames and stops at 90. Alternatively, **Detect one sign** waits for hand motion and finishes after a pause. Use manual controls for subtle movements or noisy tracking.
4. A confident result adds one word. Pick a different suggestion to replace it. For uncertainty, choose one of three matches or retry. Tab and Enter operate the controls. Undo and Clear edit the sentence. Switching away stops the camera. Refreshing the page clears the sentence.

Recognition covers the pilot vocabulary. Suggestions can be wrong, especially with unseen people, unfamiliar signs or poor lighting. A high score does not establish that a sign belongs to the vocabulary.

### Without Compose

Use Node 22, the project Python environment and a running PostgreSQL instance. Set `DATABASE_URL` in the server shell to a dedicated PostgreSQL database URL. The server uses `http://127.0.0.1:8000` for ML by default. Set `WEB_ORIGIN` if changing the web origin. Use three terminals from the root after installing dependencies.

1. Run the FastAPI command below.
2. Run `npm run migrate -w server`, then `npm run dev -w server`.
3. Run `npm run dev -w web`. Vite proxies `/api` to Express at port 3000. Use `API_TARGET` to override this target.

## Run the ML service

With the project environment active and dependencies installed, run this from the repository root.

```sh
python -m uvicorn app.main:app --app-dir ml-service --no-access-log --no-proxy-headers
```

Use `docker compose up --build ml-service` for the containerized version. Both use the trusted local `data/models/pooled.pt` checkpoint. If it is missing, follow the signer study instructions below to train it with prepared data, then restart the service. See the [API contract and curl example](docs/API.md).

## Train and evaluate

Use Python 3.11 in the project virtual environment with the prepared local ISL500 data. Run from the repository root. Training overwrites the local baseline checkpoint.

```sh
python -m ml.check_dataset
python -m ml.train
python -m ml.evaluate
```

Training uses a fixed seed on CPU. The checkpoint in `data/models/baseline.pt` contains weights, vocabulary, split fingerprint, configuration, epoch history, temperature and acceptance cutoff. Evaluation reloads it and generates [the evaluation report](docs/evaluation.md), `docs/results/baseline.json` and `docs/results/confusion.png`. The checkpoint and results folder stay local. Keep the held-out set separate from model selection. Benchmark timings vary by machine and load.

### P2 signer study

Keep the original baseline checkpoint for comparison. The optional pooled model treats the two arms as an unordered pair and uses the same 149-value input layout. It writes `data/models/pooled.pt` separately. Run both commands to reproduce the [signer comparison](docs/signer-study.md), or just evaluate if both checkpoints exist.

```sh
python -m ml.train --pooled
python -m ml.evaluate --pooled
```

The study reuses previously inspected test signers. Check both models on fresh signers before drawing conclusions, especially for signs where side or direction matters.

## Prerequisites

- Docker Desktop with Docker Compose
- Node.js 22+ and npm
- Python 3.11+
- GNU Make

## Quick start

Use a project virtual environment to isolate Python dependencies. On Windows PowerShell, run `python -m venv .venv` once, then `.\.venv\Scripts\Activate.ps1` in each new session. On Linux or macOS, use `python3 -m venv .venv` and `source .venv/bin/activate`.

```sh
# For a new checkout only, copy .env.example to .env and configure local database credentials.
npm ci
npm run generate -w server
python -m pip install -r ml-service/requirements-dev.txt
python -m pip install -r ml/requirements.txt
make dev
```

Check `GET /health` on the server and `GET /v1/health` on the ML service. The web app is available at `http://localhost:5173`.

## Verification

```sh
make lint
make test
npm run build --workspaces
```

Activate the Python environment first. Vitest calls Python to compare the same landmark fixture across languages. The optional Playwright smoke test needs the running stack, a disposable test database, and a consented local Y4M sample. It creates and deletes a test account, uses Chromium's fake camera and exercises both capture modes against the real model. No video is committed. In PowerShell run the following using your own clip path.

```powershell
npx playwright install chromium --only-shell
$env:P4_CAMERA = (Resolve-Path data/test/sign.y4m).Path
npm run smoke -w web
```

## Repository layout

- `web/` — React user interface
- `server/` — Express API
- `ml-service/` — FastAPI inference service
- `ml/` — data, training, and evaluation scripts
- `data/` — local-only datasets and landmarks
- `docs/` — project documentation and plan

## Data

Do not commit source videos, extracted landmarks, model bundles, or split outputs. They are all ignored under `data/`.

```text
data/
  MANIFEST.csv                         # local only, start from ml/MANIFEST.example.csv
  raw/<label>/<signer_id>_<take>.mp4  # you provide, never committed
  landmarks/<label>/<signer_id>_<take>.npz  # generated, never committed
  models/holistic_landmarker.task      # local MediaPipe bundle, never committed
  splits/                              # generated CSVs, never committed
```

On a fresh checkout, create `data/` and copy `ml/MANIFEST.example.csv` to `data/MANIFEST.csv` if absent. Keep the populated manifest local. For the project dataset, obtain licensed clips, review vocabulary with ISL users and record source, license and consent status per clip. Keep signed consent forms offline. Use verified signer IDs for splitting. An INCLUDE camera filename cannot establish the signer. Keep unresolved samples in a separate pilot folder and out of the split manifest.

With the approved bundle at `data/models/holistic_landmarker.task` and at least three verified signers, run the following from the repository root.

```sh
python ml/validate_manifest.py data/MANIFEST.csv
python ml/extract_landmarks.py
python ml/split.py
```

For the full 20-label ISL500 pilot, run `python -m ml.check_dataset` after splitting. It reads the local source SHA-256 values at the end of manifest notes, checks every video and landmark array, and verifies signer separation. This checks data integrity only. The pilot's `UNVERIFIED` status means individual consent documentation has not been verified. Keep the files local for academic research. The earlier INCLUDE sample stays outside the ISL500 splits.

See [docs/landmark-spec.md](docs/landmark-spec.md) and [docs/dataset-notes.md](docs/dataset-notes.md) before adding data.

## Development plan

See [docs/PLAN.md](docs/PLAN.md). Follow the phase-by-phase instructions in [AGENTS.md](AGENTS.md).
