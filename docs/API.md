# SignBridge API

## Express endpoints

The browser uses same-origin `/api` routes through Vite. Send JSON for bodies and `X-SignBridge: 1` on all mutations. Express rejects unexpected origins and limits bodies to 512 KiB. The server stores Argon2id password hashes and the digest of a random session identifier. The secure, HTTP-only, same-site strict cookie expires after eight hours.

| Route                   | Input and result                                                                                                                                     |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| POST /api/auth/register | Email and password as `email` and `password`. Creates the user, settings and session. Returns 201 with `authenticated`.                              |
| POST /api/auth/login    | Same fields. Returns 200 with `authenticated` and a new session.                                                                                     |
| POST /api/auth/logout   | Invalidates the current session and clears its cookie. Returns 204.                                                                                  |
| GET /api/me             | Returns email, settings and current session camera permission.                                                                                       |
| DELETE /api/me          | Deletes the account, settings, consent records and sessions. Returns 204.                                                                            |
| PUT /api/settings       | Send `language` (en or te), `textSize` (normal or large) and boolean `highContrast`. Returns 204.                                                    |
| POST /api/consent       | Send `type` equal to camera and a boolean `granted`. Records permission, enabling only the current session or revoking across sessions. Returns 204. |
| GET /api/holistic.task  | Serves the fixed local MediaPipe bundle to an authenticated client. Returns 503 if unavailable.                                                      |
| POST /api/predict       | Requires login and camera consent. Accepts and returns the FastAPI contract below. Forwards only the validated version and numeric frames.           |

Authentication routes share 15 attempts per minute per client address. Predictions allow 60 per minute per address. Clients behind the dev proxy share a quota. Errors have `error` and `message`. Responses include 401 for missing authentication, 403 for consent or origin failures, 409 for duplicate accounts, 413 for oversized payloads, 422 for invalid fields, 429 for rate limits, 502 for invalid or unavailable inference, 503 for missing models and 504 for an eight-second inference timeout.

## ML service

Start from the [repository root](../README.md#run-the-ml-service). The local base URL is `http://127.0.0.1:8000`. This internal service handles one isolated sign per request. Keep it on a trusted network. Only submit normalized landmarks after consent. Never upload video.

## GET /v1/health

Returns HTTP 200 while running. Check `model_loaded` for readiness. The response also contains `service`, `status` (ok or degraded) and `model_version` (null if unavailable).

## GET /v1/vocab

Returns HTTP 200 with `vocab_version` and the ordered string array `labels` from [v1](../ml/vocab/v1.json). Available even without a checkpoint.

## POST /v1/predict

Send a fixed-length JSON body with exactly two fields.

- `vocab_version` must be `"v1"`.
- `frames` contains 8 to 90 rows of 149 finite numbers each, following the [landmark specification](landmark-spec.md). Presence flags are binary. An absent hand has zero coordinates. The service rejects magnitudes above one million and resamples to 32 frames with the P1 algorithm.

HTTP 200 contains the following fields.

| Field           | Meaning                                                                                                                        |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `top_k`         | Three objects with `label` and `confidence`, highest first. Probabilities use temperature scaling across the whole vocabulary. |
| `is_confident`  | True when the best score meets the saved cutoff and at least one resampled frame has a hand. Otherwise ask for confirmation.   |
| `threshold`     | Saved cutoff. A value above one disables automatic acceptance.                                                                 |
| `model_version` | Pooled model and vocabulary version with a checkpoint hash prefix.                                                             |
| `latency_ms`    | Resampling, CPU inference and candidate selection time, excluding HTTP overhead.                                               |

### Try a local clip in PowerShell

With the service running, use a second terminal in the project root with the environment active. This sends one prepared sample to localhost without creating a request file.

```powershell
curl.exe -sS http://127.0.0.1:8000/v1/health
curl.exe -sS http://127.0.0.1:8000/v1/vocab
python -c "import json,numpy as np,pathlib; x=np.load(next(pathlib.Path('data/landmarks').glob('*/*.npz')))['frames']; print(json.dumps(dict(vocab_version='v1',frames=x.tolist())))" | curl.exe -sS -H "Content-Type: application/json" --data-binary "@-" http://127.0.0.1:8000/v1/predict
```

### Errors and limits

Prediction errors return `error` and `message` without the input. A missing or incompatible pooled checkpoint gives HTTP 503 with `model_not_loaded` for a valid request. Restore the trusted P2 checkpoint under `data/models/pooled.pt` and restart. Compose mounts the local models directory read-only. The image contains no training data or weights.

| HTTP | Reason                                                                                                                |
| ---- | --------------------------------------------------------------------------------------------------------------------- |
| 411  | Missing Content-Length or chunked transfer                                                                            |
| 413  | Body above 512 KiB                                                                                                    |
| 415  | Expected application/json                                                                                             |
| 422  | Invalid JSON, vocabulary or landmarks                                                                                 |
| 429  | More than 60 prediction requests per client address in a fixed one-minute window, per worker. Invalid attempts count. |
| 500  | Inference failed                                                                                                      |
| 503  | Model unavailable                                                                                                     |

The service logs operational events and timing. Use the documented launch flags to disable request access logs and forwarded address handling. Clients behind a shared proxy share its quota.
