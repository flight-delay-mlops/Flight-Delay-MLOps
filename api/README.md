# Inference API

FastAPI service that classifies flights by arrival delay severity, with the model
registered in MLflow. This is the endpoint the centralized evaluation calls.

| File | What it holds |
|---|---|
| [main.py](main.py) | The app: loads the model at startup, `GET /health`, `POST /classify`, `POST /labels` |
| [features.py](features.py) | Feature store (Feast): delay rates per airport, airline and route |
| [live.py](live.py) | Keeps each leaderboard request and its true labels in SQLite (`live.db`), and scores them |
| [schemas.py](schemas.py) | Request and response shapes (the 14 BTS columns of a flight) |
| [errors.py](errors.py) | Error responses (422, 503, 500), all as `{"detail": ...}` |
| [requirements.txt](requirements.txt) | The API's packages, same versions as training |
| [Dockerfile](Dockerfile) | The image that runs the API |
| [Dockerfile.dockerignore](Dockerfile.dockerignore) | Which files the image build receives |

## Endpoints

**`GET /health`**: is the service up, and is a model loaded?

```json
{"status": "healthy", "model_loaded": true}
```

**`POST /classify`**: one label per flight, in the order received.

```json
{"instances": [{"FL_DATE": "2025-05-15", "OP_UNIQUE_CARRIER": "9E", "ORIGIN": "DTW", "...": "..."}]}
```

```json
{"classifications": ["on_time"]}
```

Flights use the raw BTS column names. Unknown columns are ignored (the evaluation
may send complete BTS rows) and missing ones count as null.

| Status | When |
|---|---|
| 200 | Classified |
| 422 | Malformed request (says which instance and field), or the model rejected the input (says why) |
| 503 | The app is up but no model is loaded (e.g. MLflow was unreachable at startup) |
| 500 | Anything unexpected; no internal details are returned, the traceback is in the server log |

The leaderboard also sends a `request_id` and a `mode` (`"live"` or `"sandbox"`). When there
is a `request_id`, the flights and our predictions are saved in `live.db` until the labels come.

**`POST /labels`**: the leaderboard sends the true labels of an earlier request, a few hours
later (right away for the sandbox). They are joined to our predictions by `request_id`, and the
request's accuracy and macro-F1 go into `live.db` and the log. Always answers 200, since
anything else counts as a failed delivery.

```json
{"request_id": "6f1c…", "mode": "live", "labels": ["on_time", "..."], "outcomes": [{"ARR_DELAY": -11.0, "...": "..."}]}
```

FastAPI also serves interactive docs at `/docs` while the app runs.

## Feature store

The model also uses how late flights of the flight's origin airport, airline and route
(origin-destination) were in the last 30 days: average arrival delay and share of flights
15+ min late. These are defined once, in [features.py](features.py), and kept in two places:

- **Offline**, for training: `src/features.py` (DVC stage `features`) computes, for every key
  and day of 2022-2023, the rates of the 30 days *before* that day. Training asks
  Feast for each flight's rates as they were on its date (`get_historical_features`, run by
  DuckDB), so its features never include its own delay or anything later.
- **Online**, for serving: a [Feast](https://feast.dev) store (two SQLite files in
  `DATA_DIR/feature_store`). `/classify` reads the latest rates of each flight's keys; keys
  it knows nothing about get none, and the model fills in average values. At startup the API
  fills it with the **base rates**: those of the last 30 days of the 2022-2023 data, which
  training logs in the model's MLflow run (`base_rates.parquet`). `/labels` (live mode only)
  adds the true delays to daily counts and writes the new 30-day rates, so the online values
  follow the 2024 flights we are asked about. Sandbox (January) outcomes are
  left out, and a request's outcomes are only counted once, even if delivered again.

The base rates are added to the live counts as if they were up to 50 more flights: with few live
flights a rate stays near its base, with many it follows the live ones. A key that isn't in the
base data starts from the average rate. Without base rates (a model trained before they existed)
the API still works, with live rates only.

Only outcomes the leaderboard has already sent are used, all from earlier days than the
flights being classified.

## Configuration

Environment variables, read at startup:

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_URI` | `models:/flight-delay@production` | Model to serve: the version the `@production` alias points to |
| `MLFLOW_TRACKING_URI` | – | MLflow server, `http://10.17.0.218:5000` |
| `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | – | MLflow login |
| `DATA_DIR` | `/data` in the image, `.` otherwise | Folder for `live.db`; on VM2 the Docker volume `flight-delay-data` |

The model is loaded **once, at startup**. If loading fails the app still starts and
answers 503, so `/health` shows what's wrong. After moving `@production` to another
version, restart the API to serve it.

Without `MLFLOW_TRACKING_URI`, MLflow doesn't fail: it looks for the model in a local
database file, `mlflow.db`, created in the current folder (don't commit it). In the
container that folder isn't writable, so MLflow retries for about 100 s and the app
answers nothing until then.

## Run it locally

From the repository root, in the project's virtual environment:

```bash
pip install -r requirements-dev.txt
uvicorn api.main:app --reload
```

Then open http://127.0.0.1:8000/docs. Set the three `MLFLOW_*` variables first
(see `.env.template`) to serve the real model; without them it runs with no
model and `/classify` answers 503.

## Run it with Docker

Build from the **repository root** (the code is imported as the `api` package):

```bash
docker build -f api/Dockerfile -t flight-delay-api .
docker run -d --name flight-delay-api -p 8000:8000 \
  -e MLFLOW_TRACKING_URI=http://10.17.0.218:5000 \
  -e MLFLOW_TRACKING_USERNAME=... -e MLFLOW_TRACKING_PASSWORD=... \
  flight-delay-api
```

`docker ps` shows the container as `healthy` once `/health` answers (Docker
checks it every 30 s). `docker logs flight-delay-api` shows the server log.

Choices in the [Dockerfile](Dockerfile):

- **Python 3.12**, like the training image: the model is pickled there, and a
  scikit-learn pickle may not load under another Python version.
- **Requirements installed before the code is copied**: Docker caches that slow
  layer, so changing the code rebuilds in seconds.
- **Only `api/` is sent to the build**: `Dockerfile.dockerignore` (picked up
  automatically because it's named after the Dockerfile) replaces the root
  `.dockerignore`, which only lets the training image see `requirements.txt`.
  This needs BuildKit, Docker's default builder since version 23.
- **Runs as a normal user**, not root.
- **`HEALTHCHECK`** so Docker itself knows when the app stops answering.

## Published images

CI builds this image for every PR and push, and on `main` publishes it to GitHub's
container registry as:

```
ghcr.io/flight-delay-mlops/flight-delay-mlops/api:<commit SHA>
```

One tag per commit, never moved, so any version can be deployed or rolled back
to by its SHA. See [.github/workflows/README.md](../.github/workflows/README.md).

## Deployed API

Every merge into `main` is deployed to VM2 by `deploy.yml`:

**http://10.17.0.217:8080/classify** (docs at `/docs`, status at `/health`)

It serves `models:/flight-delay@production`. A newly trained model that passes the quality gate
is promoted and the API restarted with it automatically (`train.yml` → `promote.yml`);
**Actions → Promote → Run workflow** does the same by hand. How to check the container on VM2: [docs/infrastructure.md](../docs/infrastructure.md#deployment).
