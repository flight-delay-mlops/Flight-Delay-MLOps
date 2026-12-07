# Monitoring

Everything here runs on VM2 next to the API, as four containers in the Docker Compose project
`monitoring`. [monitoring.yml](../../.github/workflows/monitoring.yml) deploys it whenever this
folder or `monitor/` changes on `main` (or by hand: Actions → Monitoring → Run workflow).

```
API (live.db) ──read-only──▶ monitor :9000/metrics ─┐
API :8080/metrics ──────────────────────────────────┤
node-exporter :9100 (VM2's CPU, memory, disk) ──────┴──▶ Prometheus :9090 ──▶ Grafana :3000 ──▶ Discord
                                                                                           └──▶ GitHub: retrain
```

| Service | What it does | Where |
|---|---|---|
| **monitor** ([monitor/main.py](../../monitor/main.py)) | On every scrape, reads the leaderboard's live requests of the last 24 hours from the API's `live.db` and computes performance, subgroup performance and drift. Sandbox requests are left out | inside the stack only |
| **node-exporter** | CPU, memory and disk of VM2, which has 4 GB for the API, this stack and the CI runner | inside the stack only |
| **Prometheus** | Scrapes the three sources above ([prometheus.yml](prometheus.yml)) and keeps every metric for 90 days | http://10.17.0.217:9090 |
| **Grafana** | The dashboard and the alerts | http://10.17.0.217:3000 |

Anyone on the DEI network can open Grafana and see the dashboard without logging in. To change
anything, log in as `admin` with the password in the `GRAFANA_ADMIN_PASSWORD` secret. Grafana
only reads that password the first time it starts; after that it lives in the `grafana-data`
volume, so changing the secret does not change it (use the user menu → Change password instead).

## Why it works this way

The leaderboard sends batches of flights to `/classify` and, a few hours later (once its stream
has moved past those flight dates), the true labels to `/labels`. The API stores both in `live.db`
([api/live.py](../../api/live.py)). The monitor reads that file instead of the API computing
metrics itself, so a slow or failing metric can never slow down or break predictions.

The window is the last 24 hours of requests, the same window the leaderboard ranks teams on, so
our live macro-F1 should match what the leaderboard shows. Labels arrive hours later, so the
newest requests in the window have none yet: performance is computed on the labelled ones only
(`flight_labelled_flights`), and drift of the inputs on all of them.

The assignment asks for performance per airline and per origin airport, because a problem can hit
one group while the overall number looks fine. A group only gets a value once it has 200 labelled
flights in the window: macro-F1 on a few dozen flights, with a rare severe class, is mostly noise.

## Dashboard

"Flight delay service" (Dashboards → Flight delay), refreshed every minute, last 7 days by default.

| Row | Panels |
|---|---|
| **Now** | Current live macro-F1, labelled flights, worst drift, `/classify` latency, share of services up, `@production` version. Green or red against the alert thresholds |
| **Performance** | Macro-F1, accuracy and severe-delay recall over time; flights received and labelled |
| **Subgroups** | Macro-F1 per airline and per origin airport, with the overall one as a reference |
| **Drift** | PSI of every watched column |
| **API** | Requests per minute, 95th-percentile latency, share of failed `/classify` requests |
| **VM2** | CPU, memory and disk |

A red line on a time series marks the threshold of its alert.

## Metrics

| Metric | Source | What |
|---|---|---|
| `flight_live_flights` | monitor | Live flights received in the last 24 h |
| `flight_labelled_flights` | monitor | Of those, how many already have their true label |
| `flight_macro_f1`, `flight_accuracy`, `flight_severe_recall` | monitor | Performance on the labelled ones. Macro-F1 is the leaderboard's metric |
| `flight_macro_f1_by_airline{airline}` | monitor | Macro-F1 per airline (200+ labelled flights) |
| `flight_macro_f1_by_origin{origin}` | monitor | Macro-F1 of the 20 busiest origin airports (200+ labelled flights) |
| `flight_drift_psi{column}` | monitor | Drift of `OP_UNIQUE_CARRIER`, `ORIGIN`, `DEP_TIME_BLK`, `DISTANCE`, `prediction` and `label` |
| `flight_production_version` | monitor | Version of the `@production` model in MLflow |
| `http_requests_total`, `http_request_duration_seconds` | API | Traffic, status codes and latency per endpoint |
| `node_*` | node-exporter | VM2's CPU, memory, disk, network |
| `up` | Prometheus | 1 when a target answered its last scrape |

**Drift** is the PSI (Population Stability Index) between the live flights and the validation
flights of the model in `@production`, computed in [monitor/drift.py](../../monitor/drift.py).
Each column is cut into bins (each category, the 20 busiest airports plus "others", or deciles of
`DISTANCE`), and the PSI adds up how much each bin's share changed. Usual reading: below 0.1 no
change, 0.1–0.25 worth watching, above 0.25 drift.

`train.py` saves the reference bins with each model (`drift_reference.json` in its MLflow run),
so they always match the model being served. Models trained before the reference existed have
none, so drift is missing until a newer model is promoted.

The watched columns cover each kind of change:

| Column | Change it shows |
|---|---|
| `OP_UNIQUE_CARRIER`, `ORIGIN`, `DEP_TIME_BLK`, `DISTANCE` | **Data drift**: the flights asked about are different (new routes, airlines, season) |
| `prediction` | The model answers differently, often the first sign of data drift that matters |
| `label` | **Label shift**: the share of delays changed (e.g. a stormy month) |

`DEP_TIME_BLK` is shown but doesn't raise the drift alert. The leaderboard sends flights in time
order, about 1,000 per request, so the requests of the last 24 hours cover only part of a day's
departures (say, the late evening and early morning) and their time of day always differs from
the whole days the model was validated on. On 30 Nov its PSI was 2.6 while every other column
was below 0.04.

**Concept drift** (the same kind of flight is now delayed more or less) has no input signature.
It shows up only as lower macro-F1 on labelled flights, which is why performance has its own
alerts.

## Alerts

Every alert goes to the team's Discord channel (webhook in the `GRAFANA_DISCORD_WEBHOOK` secret).
Each one fires only after its condition held for the time shown, so one bad scrape doesn't page
anyone, and repeats every 12 hours while it lasts. All rules are in
[grafana/alerting/alerts.yml](grafana/alerting/alerts.yml).

| Alert | Fires when | For | Retrains |
|---|---|---|---|
| Live macro-F1 below 0.30 | `flight_macro_f1` < 0.30 (validation is about 0.37) | 2 h | yes |
| Airline or airport well below overall | a group's macro-F1 is 0.10 below the overall one | 6 h | yes |
| Drift | any `flight_drift_psi` > 0.25, except `DEP_TIME_BLK` (see below) | 1 h | yes |
| /classify failing | more than 5% of `/classify` requests answered 4xx or 5xx (a 422 is a batch the leaderboard can't score) | 10 min | |
| /classify slower than 10 s | 95th-percentile latency of `/classify` (the leaderboard gives up at 30 s) | 10 min | |
| No traffic | no `/classify` request in the last hour (or the API is down) | 1 h | |
| Service down | Prometheus can't scrape the API, the monitor or node-exporter | 5 min | |
| VM2 memory | above 90% | 10 min | |
| VM2 disk | above 85% | 30 min | |

The waiting times follow how fast each problem hurts and how noisy its signal is. A dead service
costs leaderboard points every minute, so 5 minutes. Macro-F1 on a few hours of labels moves a lot
by chance, so 2 hours. A subgroup has even fewer flights, so 6 hours.

**Retraining (continuous training).** The three model alerts also call the GitHub API
(`repository_dispatch`, event `retrain`) with a fine-grained token in the `GRAFANA_GITHUB_TOKEN`
secret (this repository only, Contents: read and write). That starts
[train.yml](../../.github/workflows/train.yml), which writes which alert asked for it in the run's
summary, exports the labelled live flights from the API's `live.db`, retrains on 2022-2023 plus
those flights (all but the last 7 days), pushes the new data and commits `dvc.lock`. The quality
gate then compares the new model with `@production` on the live flights of the last 7 days. If
the new model wins it is promoted to `@production` and the API is redeployed with it, all
automatically; if not, production stays as it was
([docs/infrastructure.md](../../docs/infrastructure.md#live-flights)).

At most one retrain a day: the route repeats every 24 hours, and an alert resolving doesn't call
GitHub. Infrastructure problems only go to Discord, since retraining can't fix them.

## When an alert fires

| Alert | First checks |
|---|---|
| **Live macro-F1 below 0.30** | Look at the Drift row: if inputs drifted, the retrain is the answer; check its run under Actions → Train: if the new model passed the gate it is already in production, if not the old one still serves. If nothing drifted, the relation between features and delays changed (concept drift), which only retraining on recent labelled flights fixes |
| **Airline or airport below overall** | The alert names the group. Check whether it is new or rare in training (its share in the `ORIGIN`/`OP_UNIQUE_CARRIER` drift bins) and whether the retrain improved it |
| **Drift** | The alert names the column. `label` alone (delays became more common) is expected in bad weather and often passes; `ORIGIN` or `OP_UNIQUE_CARRIER` means flights the model barely saw |
| **/classify failing** | `docker logs --tail 100 flight-delay-api` on VM2. Usually a model that didn't load (`/health` shows `model_loaded: false`) or a model whose saved schema rejects the input (422, "Incompatible input types"): point `@production` back to the previous version and restart the API |
| **/classify slower than 10 s** | VM2's CPU and memory panels: training on the same VM's runner competes with the API. Wait for the run to end or move training to VM1 |
| **No traffic** | `curl http://10.17.0.217:8080/health` from the VPN. If it answers, check our registration on the leaderboard page |
| **Service down** | The alert names the job. `docker ps -a` on VM2; `api` → see [Deployment](../../docs/infrastructure.md#deployment), `monitor`/`node` → `docker compose -p monitoring logs <service>` |
| **VM2 memory** | `docker stats --no-stream` on VM2 to see which container; training jobs on the runner are the usual cause |
| **VM2 disk** | `docker system df`, then `docker image prune -a` to delete old API images (the running one is kept) |

## Testing the alerts

- **Discord**: in Grafana, Alerting → Contact points → `discord` → Edit → Test. A test message
  appears in the channel.
- **Retrain**: the same Test on `discord-and-retrain` posts to Discord and starts a Train run on
  GitHub (shown as triggered by `repository_dispatch`).
- **A real alert**: on VM2, `docker compose -p monitoring stop node-exporter`. After 5 minutes,
  "Service down" reaches Discord; `docker compose -p monitoring start node-exporter` resolves it.

## Changing the dashboard or the alerts

Grafana is provisioned from [grafana/](grafana/): the Prometheus data source, the dashboard and
the alert rules are files in this repository, deployed like the code. Changes made by clicking in
the UI are lost on the next deploy. To change the dashboard, edit it in the UI, then Export → Save
to file, and replace [grafana/dashboards/flight-delay.json](grafana/dashboards/flight-delay.json)
with it. Alert rules are edited in `alerts.yml` directly.

A new metric goes into `LiveMetrics.collect()` in [monitor/main.py](../../monitor/main.py),
with a test in [tests/test_monitor.py](../../tests/test_monitor.py).

## By hand (on VM2, from the repository root)

```bash
docker compose -f infra/monitoring/docker-compose.yml -p monitoring up -d --build   # start or update
docker compose -p monitoring ps                                                    # all running?
docker compose -p monitoring logs --tail 50 monitor                                # monitor log
curl -s localhost:9090/api/v1/targets | grep -o '"health":"[a-z]*"'                # all "up"?
curl -s localhost:9000/metrics | grep ^flight_                                     # the monitor's numbers
```

Started by hand, the stack needs the same variables as the workflow: `MLFLOW_TRACKING_USERNAME`,
`MLFLOW_TRACKING_PASSWORD`, `GRAFANA_ADMIN_PASSWORD`, `GRAFANA_DISCORD_WEBHOOK` and
`GRAFANA_GITHUB_TOKEN`.
