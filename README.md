# SignBridge AI

SignBridge AI is a student prototype for two-way communication between Indian Sign Language users and non-signers.

## Status

Phase P0 provides only the project scaffold. It contains no recognition, authentication, email, camera, or data-processing features.

## Prerequisites

- Docker Desktop with Docker Compose
- Node.js 22+ and npm
- Python 3.11+
- GNU Make

## Quick start

```sh
cp .env.example .env
npm install
python -m pip install -r ml-service/requirements-dev.txt
python -m pip install -r ml/requirements.txt
make dev
```

The placeholder services expose `GET /health` on the server and `GET /v1/health` on the ML service. The web app is available at `http://localhost:5173`.

## Verification

```sh
make lint
make test
```

## Repository layout

- `web/` — React user interface
- `server/` — Express API
- `ml-service/` — FastAPI inference service
- `ml/` — future data, training, and evaluation scripts
- `data/` — local-only datasets and landmarks
- `docs/` — project documentation and plan

## Data

Do not commit source videos, extracted landmarks, model bundles, or split outputs. They are all ignored under `data/`.

```text
data/
  MANIFEST.csv                         # tracked metadata template only
  raw/<label>/<signer_id>_<take>.mp4  # you provide, never committed
  landmarks/<label>/<signer_id>_<take>.npz  # generated, never committed
  models/holistic_landmarker.task      # local MediaPipe bundle, never committed
  splits/                              # generated CSVs, never committed
```

Before extraction, you must legally obtain videos, choose their labels with ISL users, and add one manifest row per clip with its source, license, and consent status. Keep signed consent forms outside this repository. Download the approved MediaPipe bundle only to `data/models/holistic_landmarker.task`, then run:

```sh
python ml/validate_manifest.py data/MANIFEST.csv
python ml/extract_landmarks.py
python ml/split.py
```

See [docs/landmark-spec.md](docs/landmark-spec.md) and [docs/dataset-notes.md](docs/dataset-notes.md) before adding data.

## Development plan

See [docs/PLAN.md](docs/PLAN.md). Follow the phase-by-phase instructions in [AGENTS.md](AGENTS.md).
