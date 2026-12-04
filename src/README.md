# The model

How the flight delay model works, and the two ways it can deal with the rare delay classes:
**weighted gradients** and **decision weights** (the default).

| File | What it holds |
|---|---|
| [prepare.py](prepare.py) | Cleans and labels the flights, splits them by date |
| [features.py](features.py) | Delay rates of the 30 days before each flight |
| [fdt.py](fdt.py), [forest.py](forest.py) | The soft oblique tree, and the forest of them |
| [models.py](models.py) | Every model `train.model` can choose, and the decision weights |
| [train.py](train.py) | Fits, tunes (only decision weights), evaluates and logs the model |
| [retune.py](retune.py) | Daily: re-tunes `@production`'s decision weights on the newest live flights |
| [promote.py](promote.py) | Moves `@production` to the `@staging` model |

## What goes in

All known before departure:

- **Categories**, one-hot encoded: airline, origin, destination, departure hour block.
- **Numbers**, with missing ones replaced by the average, then scaled: distance, and six delay
  rates (average delay and share of flights 15+ minutes late, over the 30 days before the
  flight's date, for its airport, airline and route).
- **Calendar**, from the flight's date: day of the week and month (one-hot), and days to the
  nearest US federal holiday (at most 14, scaled). In the 2022–2023 training flights, 24% of
  Friday flights were late against 18% on Tuesdays, and 27% in December against 16% in October.

The encoding is part of the saved model, so the API applies exactly the same one.

Both sides use the same [Feast](https://feast.dev) definitions (`api/features.py`). Training
gets the delay rates from its historical features and the API from its online store
([api/README.md](../api/README.md#feature-store)).

## The forest

`decision_forest` is five soft, oblique decision trees of depth 5 (`decision_tree` is one of
depth 6).

- **Oblique**: each node looks at a weighted sum of all the inputs, not at a single one.
- **Soft**: a node doesn't send a flight left or right. It sends it left with probability
  `sigmoid(x · W + b)` and right with the rest, so every flight reaches every leaf.

For a flight `x`, with leaves `l` and classes `c`:

```
P(leaf l | x)  = product, over the nodes on the way to l, of the probability of that turn
P(class c | l) = softmax(theta_l)
tree(x)        = sum over l of P(leaf l | x) · P(class c | l)
forest(x)      = average of the five trees
```

The probabilities of a tree's leaves add up to 1, and so do the class probabilities of a leaf.
That makes the output of a tree, and of the forest, real probabilities. In the code each tree
returns `log(probability)`: summing logs is more stable than multiplying many small numbers, and
a softmax over them gives back the same probabilities, so the usual cross-entropy is correct.

Training minimises that cross-entropy with Adam (3 epochs, batches of 1024). All five trees are
trained together on their average; they differ only in their random starting point.

## The rare classes

In the training flights, 78.6% are on time, 14.3% moderately late and 7.2% severely late. A
model that always says "on time" has 81% accuracy on validation, but a macro-F1 (the average F1
of the three classes) of only 0.298. `train.imbalance` chooses the correction:

| `train.imbalance` | Where the weights act | `predict_proba` |
|---|---|---|
| `gradient_weights` | In the loss, while training | Shifted towards the rare classes |
| `decision_weights` | After training, when choosing the label | The real probabilities |

Only one is used at a time: both together would correct twice. The logistic regression always
uses balanced class weights, and the baselines use none.

## Weighted gradients

Each flight's loss, and so its gradient, is multiplied by the weight of its class. Errors on rare
classes then move the trees more:

```
weight_c = (flights / flights of class c) ^ class_weight_power
loss     = sum of weight · cross-entropy / sum of weight     (per batch)
```

Power 0 means no weights and 1 makes the three classes count the same. We compared powers on
200,000 flights of April to June 2023, with the model fitted on 1,000,000 flights before them
(weights relative to on_time):

| Power | Moderate | Severe | Accuracy | Macro-F1 |
|---|---|---|---|---|
| 0.5 | 2.35 | 3.35 | 0.737 | 0.404 |
| **0.6** | 2.79 | 4.26 | **0.712** | **0.422** |
| 0.7 | 3.32 | 5.43 | 0.677 | 0.431 |
| 0.75 | 3.61 | 6.13 | 0.655 | 0.430 |
| 0.8 | 3.93 | 6.91 | 0.629 | 0.426 |
| 0.9 | 4.67 | 8.80 | 0.568 | 0.409 |
| 1.0 | 5.54 | 11.21 | 0.492 | 0.378 |

Full balancing (1.0) is clearly too much. We use 0.6, the best macro-F1 + 0.5 × accuracy, because
both metrics are evaluated. 0.7 has the best macro-F1 alone.

No months are kept for tuning, so the final model is also fitted on April to June 2023. The
probabilities are those of the weighted problem, so don't read them as the chance of a delay.

## Decision weights

With `decision_weights` the trees train unweighted and learn the real probabilities.

Severe delays are rarely the *most likely* outcome, so picking the highest probability almost
never predicts them. Instead, we multiply each probability by a weight and pick the highest:

```
label = argmax over c of  weight_c · P(c | x)
```

Example, with the weights of the run below (on time 1, moderate 3.47, severe 5.50):

| | on_time | moderate_delay | severe_delay | Label |
|---|---|---|---|---|
| Probability | 0.60 | 0.20 | 0.20 | on_time |
| Probability × weight | 0.60 | 0.69 | **1.10** | severe_delay |

### How they are tuned

The weights fit the mix of delays of the flights they are tuned on, and that mix changes with
the season. So they are tuned on the newest flights whose labels we have. The live flights are
split newest first, by **flight count** rather than a fixed number of days, so each part is big
enough to score on whatever the traffic:

```
2022-01 ───────── 2023-12 │ older live │ ≥ 20,000 live flights   │ ≥ 20,000 live flights, ≥ 7 days
fit the model (sampled)   │ fit        │ tune the weights        │ quality gate
(train.sample_rows)       │            │ (tune_min_rows,         │ (gate_min_rows, gate_min_days)
                          │            │  within tune_max_days)  │
```

Each part goes back one day at a time from the part after it until it holds enough flights:
with heavy traffic a few days, with light traffic further back. Those flights stay out of
training. Once the gate has live flights, the 2023 holdout (July to December) isn't needed to
choose between models, and as the newest historical flights it trains the model too
(`train.fit_on_holdout`; set it to false to keep it out and compare experiments on it).

With fewer live flights, the historical flights fill in:

```
too few for the tuning:      fit (2022-01 ── 2023-09) │ tune (2023-10 ── 12) │ gate: live
too few for the gate too:    fit (2022-01 ── 2023-03) │ tune (2023-04 ── 06) │ gate: holdout (2023-07 ── 12)
```

(the last `train.tune_fallback_days`, 91, of the historical flights, `train.tune_rows` sampled).

Either way:

1. Fit the model on flights **before** the tuning ones.
2. Predict the probabilities of the tuning flights, which the model has never seen.
3. Fix on_time's weight at 1 (only the ratios matter) and try 41 values between 0.5 and 20 for
   each of the other two: 1681 combinations.
4. Keep the one with the best macro-F1, unless plain probabilities do better.
5. Compare with `@production` on the gate's flights, which had no part in choosing them. The new
   model must win by `train.gate_margin` (0.005): on 20,000 flights macro-F1 moves about that
   much from noise alone.

Tuning on later flights imitates production, where the model is always used on the future.
Using the gate's flights instead would let the new model grade its own tuning. MLflow logs which
flights tuned the weights (`tuned_on`: `live`, `historical` or `none`), how many
(`tune_flights`), and what the gate compared on (`gate_on`: `live` or `holdout`, `gate_rows`).

### Re-tuned every day

The weights follow the mix of delays, which changes faster than what the trees learned (a stormy
week, the holidays). So every day [retune.py](retune.py) (workflow `retune.yml`) keeps the
`@production` trees and only chooses the weights again, on the same live windows. That takes
seconds instead of a retrain. Its gate is paired: both models share the trees and only label the
borderline flights differently, so a fixed margin would hide a real small gain. The re-tuned
model must beat `@production` in `train.retune_confidence` (95%) of 1,000 bootstrap resamples of
the gate's flights. Only then is it registered (with the base rates and drift reference of the
run its trees come from) and promoted, which redeploys the API. Otherwise the run is logged in
MLflow (`quality_gate: failed`) and nothing is registered. It does nothing if the weights come
out the same, or if there are too few live flights for both windows. Full retrains still only
run on alerts, pushes or by hand.

If the live flights ever become too few for the gate again (e.g. `live.db` was reset) while
`@production` trained on the holdout, a retrain can't be gated on the holdout: it is registered
but not made `@staging`, with a warning, and promoting it is left to a person.

### Why the historical sample is uniform

Giving recent months more weight (sampling with a half-life) did worse. Fitted on 2022 to March
2023 and scored on July to December 2023, with the forest: uniform 0.424 macro-F1, half-life
365 days 0.420, 180 days 0.419, 90 days 0.411. The months scored on look most like the same
months a year earlier, and a decay leaves fewer of them in the sample.

The weights are found in `WeightedDecision` ([models.py](models.py)), which wraps the fitted
model. They are saved with it in MLflow, so the API needs no change. With this option every
model is tuned except the baselines (`most_frequent`, `stratified`).

**Labels only.** `predict` uses the weights; `predict_proba` still returns the model's own
probabilities.

## Results

`decision_forest`, 1,000,000 training flights, seed 42, on the 3,463,444 validation flights:

| | Full balancing (first version) | **Decision weights (default)** | Gradients, 0.6 | Gradients, 0.7 |
|---|---|---|---|---|
| Accuracy | 0.540 | 0.726 | **0.762** | 0.728 |
| Macro-F1 | 0.377 | **0.424** | 0.416 | 0.424 |
| F1 on_time | 0.700 | 0.848 | 0.871 | 0.850 |
| F1 moderate_delay | 0.235 | 0.219 | 0.172 | 0.203 |
| F1 severe_delay | 0.195 | 0.206 | 0.206 | 0.219 |

The first version also had leaf scores that weren't probabilities. The decision weights were
tuned for macro-F1 alone. The gradients models were fitted on three more months. The power was
chosen on April to June, not on validation.

### Why decision weights are the default

Both fitted on the same 1,000,000 flights before April 2023 (decision weights tuned on April to
June), on the 3,463,444 validation flights: 81.0% on time, 12.7% moderately and 6.3% severely
late. "Found" is the share of each class the model labels right (recall):

| | Gradients, 0.6 | **Decision weights** |
|---|---|---|
| Macro-F1 | 0.412 | **0.4225** |
| Accuracy | **0.765** | 0.725 |
| Moderate delays found | 13.9% | **19.3%** |
| Severe delays found | 16.7% | **24.9%** |
| On-time flights found | **91.0%** | 84.6% |

Macro-F1 counts the delays as much as the on-time flights, and the rare classes are where the
model was weakest. Decision weights find about 24,000 more moderate and 18,000 more severe
delays, for 178,000 more on-time flights called late: 0.04 less accuracy. Still, most delays
look on time to the model: it only sees the schedule, not the weather or the aircraft's earlier
flights.

## Limits

- The decision weights fit the mix of delays of the live flights they were tuned on (re-tuned
  daily), and the class weights that of the training flights. Without enough live flights they
  come from the last months of the historical flights.
- The API's feature store starts from the December 2023 rates and follows the live labels. Until
  those arrive the rates are old, so it can do worse than in validation.
- One run with one seed: small differences between models may be noise.

## Running it

```bash
python -m src.train    # only the training, with the model in params.yaml
python -m src.retune   # only re-tune @production's decision weights on the newest live flights
dvc repro              # every stage whose inputs changed, and updates dvc.lock
```

MLflow logs, for each run, the metrics above, and with decision weights also
`macro_f1_untuned` (without them), `decision_weight_<class>`, and the `tuned_on`,
`tune_flights`, `gate_on` and `gate_rows` parameters. When the holdout trained the model, only
the weights and the gate's scores are logged: scores on flights it trained on would look too good.
