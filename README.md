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

## Development plan

See [docs/PLAN.md](docs/PLAN.md). Follow the phase-by-phase instructions in [AGENTS.md](AGENTS.md).
