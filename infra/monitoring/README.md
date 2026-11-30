# Monitoring

Runs on VM2 next to the API, deployed by [monitoring.yml](../../.github/workflows/monitoring.yml)
whenever this folder or `monitor/` changes on `main`.

```
API (live.db) ──read-only──▶ monitor :9000/metrics ─┐
API :8080/metrics ──────────────────────────────────┤
node-exporter :9100 (VM2's CPU, memory, disk) ──────┴──▶ Prometheus :9090 ──▶ Grafana :3000 ──▶ Discord
                                                                                           └──▶ GitHub: retrain
```

- **monitor** ([monitor/main.py](../../monitor/main.py)): on every scrape, reads the leaderboard's
  live requests of the last 24 hours from the API's `live.db` and computes performance and drift.
  Sandbox requests are left out.
- **node-exporter**: CPU, memory and disk of VM2, which has 4 GB for the API, this stack and the
  CI runner.
- **Prometheus**: stores every metric over time (90 days). UI at http://10.17.0.217:9090.
- **Grafana**: the dashboard and the alerts, at http://10.17.0.217:3000 (user `admin`, password in
  the `GRAFANA_ADMIN_PASSWORD` secret; anyone on the DEI network can view without logging in, but
  not edit). The password is only read the first time Grafana starts. Everything in it comes from [grafana/](grafana/), so it is
  versioned like the code: the Prometheus data source, the dashboard "Flight delay service" and
  the alert rules. Changes made by clicking in the UI are lost on redeploy: export the dashboard
  JSON into `grafana/dashboards/` instead.

## Alerts

All go to the team's Discord channel (webhook in the `GRAFANA_DISCORD_WEBHOOK` secret). Each fires
only after its condition held for the time shown, so one bad scrape doesn't page anyone.

| Alert | Fires when | For | Retrains |
|---|---|---|---|
| Live macro-F1 below 0.30 | `flight_macro_f1` < 0.30 (validation is about 0.37) | 2 h | yes |
| Airline or airport well below overall | a group's macro-F1 is 0.10 below the overall one | 6 h | yes |
| Drift | any `flight_drift_psi` > 0.25 | 1 h | yes |
| API error rate | more than 5% of answers are 5xx | 10 min | |
| No traffic | no `/classify` request in the last hour (or the API is down) | 1 h | |
| Service down | Prometheus can't scrape the API, the monitor or node-exporter | 5 min | |
| VM2 memory | above 90% | 10 min | |
| VM2 disk | above 85% | 30 min | |

**Retraining (continuous training).** The model alerts also call the GitHub API
(`repository_dispatch`, event `retrain`) with a fine-grained token in the `GRAFANA_GITHUB_TOKEN`
secret (this repository only, Contents: read and write). That starts
[train.yml](../../.github/workflows/train.yml), which exports the labelled live flights from the
API's `live.db`, retrains on 2022-2023 plus those flights (all but the last 7 days), pushes the new
data and commits `dvc.lock`. The quality gate then compares the new model with `@production` on
the live flights of the last 7 days. If the new model wins it is promoted to `@production` and
the API is redeployed with it, all automatically; if not, production stays as it was
([docs/infrastructure.md](../../docs/infrastructure.md#live-flights)). At most one retrain a day: the
route repeats every 24 hours, and an alert resolving doesn't call GitHub. Infrastructure problems
only go to Discord, since retraining can't fix them.

## Metrics

| Metric | What |
|---|---|
| `flight_live_flights` | Live flights received in the last 24 h |
| `flight_labelled_flights` | Of those, how many already have their true label |
| `flight_macro_f1`, `flight_accuracy`, `flight_severe_recall` | Performance on the labelled ones |
| `flight_macro_f1_by_airline{airline}` | Macro-F1 per airline (200+ labelled flights) |
| `flight_macro_f1_by_origin{origin}` | Macro-F1 of the 20 busiest origin airports (200+ labelled flights) |
| `flight_drift_psi{column}` | Drift of `OP_UNIQUE_CARRIER`, `ORIGIN`, `DEP_TIME_BLK`, `DISTANCE`, `prediction` and `label` |
| `http_requests_total`, `http_request_duration_seconds` | API traffic and latency, from the API itself |

**Drift** is the PSI (Population Stability Index) between the live flights and the validation
flights of the model in `@production`. `train.py` saves that reference with each model
(`drift_reference.json` in its MLflow run), so it always matches the model being served. Usual
reading: below 0.1 no change, 0.1–0.25 worth watching, above 0.25 drift. Models trained before the
reference existed have none, so their drift metrics are missing until a newer model is promoted.

## By hand (on VM2, from the repository root)

```bash
docker compose -f infra/monitoring/docker-compose.yml -p monitoring up -d --build   # start or update
docker compose -p monitoring logs --tail 50 monitor                                # monitor log
curl -s localhost:9090/api/v1/targets | grep -o '"health":"[a-z]*"'                # all "up"?
```
