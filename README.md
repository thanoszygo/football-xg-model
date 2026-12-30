# Expected Goals (xG): reading where the defenders stand

**Can a model built from one public season match StatsBomb's own xG?** Yes. On 5,388 shots
from four international tournaments it never saw, it scores the same as StatsBomb's model
(log loss 0.2483 vs 0.2480). The difference is too small to tell apart.

**xG** is the chance that a shot becomes a goal, judged *before* the strike. A shot with xG
0.30 is scored 3 times in 10. Most simple xG models only know where the shot was taken. This
one also reads the **freeze frame**: where every defender and the goalkeeper stood.

![Two shots from the same central spot: our xG 0.59 with only the keeper in the way, 0.05 with defenders hiding most of the goal](docs/figures/same_distance.png)

*Same spot, very different chance. Left: only the keeper is in the way, 62% of the goal is
visible, xG 0.59. Right: two defenders and the keeper hide almost all of it, 9% visible,
xG 0.05. A distance-and-angle model would rate both shots the same.*

## In 30 seconds

- **As good as StatsBomb, not better.** On 7,077 unseen league shots: 0.2517 vs 0.2526. On the
  tournaments: 0.2483 vs 0.2480. Neither gap is statistically significant, so the fair claim
  is "as good as". A classic distance-and-angle model scores 0.2809 (lower is better).
- **What makes the difference: the shooter's view.** How much of the goal is visible past
  every defender, and whether the keeper stands in the way, took the model from behind
  StatsBomb to level with it.
- **It predicts the future better than goals do.** A team's xG in the first half of the season
  predicts its goals in the second half better than its first-half goals (correlation 0.77 vs
  0.67).
- **Finishing is mostly luck within one season; getting good chances is a skill.** Split each
  player's matches in two: finishing in one half says nothing about the other (r ≈ 0). The
  quality of the chances a player gets repeats (r = 0.68).

## What a club can use it for

- **Judge a team by its chances, not its goals.** Real Madrid scored 19.7 goals more than their
  chances were worth in 2015/16; Arsenal finished second while scoring 9.5 fewer.
- **Separate luck from skill when scouting.** Of 264 players with 40+ shots, 18 beat or missed
  their xG by more than luck allows (luck alone would give about 13). Džeko scored 6 goals from
  12.8 xG in his first Roma season.
- **Explain every number.** The model is a logistic regression, so each effect can be said in
  one sentence: *a shot with the weaker foot has about a quarter lower odds of going in.*

<img src="docs/figures/calibration_tournaments.png" width="560" alt="Predicted xG against the real goal rate on the tournament shots: our model and StatsBomb both stay close to the diagonal">

*Predicted vs real goals on the tournament shots. On the dashed line = scored exactly as often
as predicted. Ours (blue) and StatsBomb (grey) both stay close to it. Over all 5,388 shots, ours
predicts 507 goals; 498 were scored.*

## The model we kept, and why

**A logistic regression with 19 inputs:** where the shot was taken, how (foot, head, volley,
weaker foot), how the chance was created (through ball, cross, rebound, one-on-one), what stood
in the way (defenders in the shooting cone, the keeper's position, how much of the goal is
visible) and the score at that moment.

- **We tested stronger-looking models.** LightGBM, XGBoost and an Explainable Boosting Machine,
  given the same inputs, did **not** do better. The limit was the information, not the
  algorithm.
- **A blend of three models was 0.6% more accurate**, but you cannot read its weights. We keep
  the model whose every number can be explained to a coach.
- **Every input earned its place.** Two checks for each: a significance test (corrected for
  testing many at once) and "are predictions on unseen matches better with it?". Inputs that
  failed both were dropped; of 13 extra football ideas, only the weak foot and the score stayed.

## How it was built

| Notebook | Question | Answer |
|---|---|---|
| [01](notebooks/01_data_overview.ipynb) | What is in the data? | 37,888 shots from 1,517 matches, each with a freeze frame |
| [02](notebooks/02_eda.ipynb) | What makes a shot a goal? | Distance first, then angle; a header scores well under half as often as a foot shot |
| [03](notebooks/03_cleaning_features.ipynb) | Which features describe the chance? | Through balls score 30.8%; one defender in the cone halves the chance |
| [04](notebooks/04_judging_and_logistic_regression.ipynb) | How do we judge a model fairly? | Lock away 20% of matches; the first model ends just behind StatsBomb |
| [05](notebooks/05_new_features_and_models.ipynb) | Can we catch StatsBomb? | Yes, by measuring how much of the goal is open; fancier models do not help |
| [06](notebooks/06_new_ideas_and_test_set.ipynb) | What else matters, and does it hold on new data? | Weak foot and score do; level with StatsBomb on unseen leagues and tournaments |
| [07](notebooks/07_finishing.ipynb) | What does it tell us about teams and players? | xG predicts future goals; finishing above xG is mostly luck |

Every choice is made on training matches only (5-fold cross-validation, grouped by match), and
every "A beats B" is checked with a bootstrap over matches.

## Limits

- Trained on one season (2015/16) of four leagues; tested on tournaments up to 2024.
- Freeze frames are snapshots: no player speed, body shape or ball height.
- Open play only. Penalties get a fixed xG of about 0.75, their conversion rate here.

## Run it

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                         # install the pinned environment
uv run pytest                                   # tests, no download needed
uv run python scripts/build_dataset.py          # download the league data (once)
uv run python scripts/build_features.py         # build the model tables (~5 minutes)
uv run python scripts/build_dataset.py --dataset tournaments   # the outside test set
uv run python scripts/build_features.py --dataset tournaments
uv run python scripts/make_figures.py           # the charts in this README
```

Rate shots with the chosen model:

```python
from football_xg.data import load_model_table
from football_xg.models import WITH_CONTEXT, add_model_columns, make_logistic_model

shots = add_model_columns(load_model_table())
model = make_logistic_model(WITH_CONTEXT).fit(shots, shots["is_goal"])
shots["xg"] = model.predict_proba(shots)[:, 1]
```

**Layout:** `src/football_xg/` all the logic (tested) · `scripts/` command-line entry points ·
`notebooks/` the story, with outputs · `tests/` unit tests · `docs/` the
[data dictionary](docs/data_dictionary.md) and figures.

## Data

[StatsBomb Open Data](https://github.com/hudl/open-data), accessed with
[statsbombpy](https://github.com/statsbomb/statsbombpy). Data provided by StatsBomb (Hudl).
League seasons: Premier League, La Liga, Serie A and Ligue 1, 2015/16. Outside test only: men's
World Cups 2018 and 2022, Euros 2020 and 2024. Code under the MIT licence.
