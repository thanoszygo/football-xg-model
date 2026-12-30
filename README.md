# football-xg-model

An Expected Goals (xG) model built on StatsBomb open data, from raw events to a model that
matches StatsBomb's own xG on unseen matches, tested honestly at every step.

**xG** is the probability that a shot becomes a goal, judged from the situation *before* the
strike: where it was taken, how, and where the defenders and the goalkeeper stood. A shot with
xG 0.30 is scored 3 times in 10 by an average player.

![Two shots from the same central spot, 11-12 yards out: our xG 0.59 with only the keeper in the shooting cone, 0.05 with defenders hiding most of the goal](docs/figures/same_distance.png)

*Same spot, very different chance: distance and angle are about the same, but on the left only
the keeper is in the way (62% of the goal visible), on the right two defenders and the keeper
hide almost all of it (9% visible). Reading the freeze frame is what this model adds
over a classic distance-and-angle xG.*

## Results

On 7,077 test shots from 304 matches that no model saw during development (lower log loss is
better):

| Model | Log loss | AUC | Calibration error |
|---|---|---|---|
| Blend (logistic regression + EBM + LightGBM) | **0.2503** | **0.825** | 0.008 |
| **Final logistic regression (the chosen model)** | 0.2517 | 0.822 | 0.007 |
| StatsBomb's own xG (benchmark) | 0.2526 | 0.822 | 0.011 |
| Classic model (distance + angle) | 0.2809 | 0.759 | 0.013 |

- **Our models beat StatsBomb's xG on unseen shots and are better calibrated**, but the margin
  is **not statistically significant** (paired match bootstrap, Holm-adjusted p = 0.29).
- **On shots from a different competition, years later** (World Cups 2018 and 2022, Euros 2020
  and 2024; 5,388 shots), the model is **level with StatsBomb's xG** (log loss 0.2483 vs 0.2480,
  p = 0.90) and predicts 507 goals for 498 scored. It learned football, not one season.
- **On real results:** a team's xG in the first half of its season predicts its goals in the
  second half better than its first-half goals do (correlation 0.77 vs 0.67), and slightly
  better than StatsBomb's xG (0.76).
- **Finishing:** within one season, scoring above xG is mostly luck (split-half correlation
  ≈ 0); the quality of the chances a player gets is a stable skill (r ≈ 0.68).

![Calibration on the tournament shots: our model's predicted xG against the real goal rate, close to the diagonal like StatsBomb's](docs/figures/calibration_tournaments.png)

*How to read it: shots are grouped by predicted xG; a dot on the dashed line means that group
scored exactly as often as predicted. Our model (blue) and StatsBomb (grey) both stay close to
it on shots neither was built on.*

## The model we chose, and why

**The final logistic regression** (`models.WITH_CONTEXT`). It rates a shot from:
- **where:** distance and angle to goal;
- **how:** body part (foot or head), technique (volley, lob, ...), the weaker foot, after an
  aerial duel;
- **the chance:** how it was created (through ball, cross, ...), the run with the ball after
  the pass, rebound, straight after winning the ball, one-on-one, open goal;
- **the obstacles:** defenders between the ball and the goal, the nearest defender, pressure,
  where the keeper stands, and **how much of the goal the shooter can see**;
- **the game:** the score at the moment of the shot.

**Why this one:**
- **It is readable:** one weight per variable, so every xG can be explained ("the same chance taken
  with the weaker foot has about a quarter lower odds of going in").
- **Its assumptions are checked:** no duplicated information, curves only where a test asks for
  them, and standard errors that allow for shots of the same match being related.
- **It holds on unseen data:** ahead of StatsBomb's xG on the test set, and well calibrated.

**Why not the blend?** It is 0.0014 more accurate (just significant, Holm p = 0.048), but it is
three models averaged, with no weights to read. For a 0.6% gain we keep the model we can explain.

## How we got there

1. **Data** ([01](notebooks/01_data_overview.ipynb)): every shot of the 2015/16 Premier League,
   La Liga, Serie A and Ligue 1, with a *freeze frame*: where every nearby player stood.
2. **What makes a goal** ([02](notebooks/02_eda.ipynb)): distance, angle, body part and pressure
   matter; one model can serve all four leagues. Penalties and free kicks are left out.
3. **Clean data and features** ([03](notebooks/03_cleaning_features.ipynb)): 35,732 open-play
   shots; new features for how the chance was created, rebounds and the freeze frame.
4. **A fair test and a first model** ([04](notebooks/04_judging_and_logistic_regression.ipynb)):
   20% of the matches are locked away until the end. Models are scored by *log loss*, which
   punishes confident mistakes. A logistic regression keeps only the variables that pass
   statistical tests and gets within 0.0026 of StatsBomb.
5. **The shooter's view** ([05](notebooks/05_new_features_and_models.ipynb)): measuring how
   much of the goal is open past every defender closes the gap to StatsBomb. Boosted trees and
   an Explainable Boosting Machine, given the same information, do not do better: the limit was
   information, not the algorithm.
6. **More ideas and the final exam** ([06](notebooks/06_new_ideas_and_test_set.ipynb)):
   of 13 football ideas, only the weaker foot and the score help. The test set is opened once:
   our models beat StatsBomb's xG, not significantly. On four international tournaments it
   never saw, the chosen logistic regression is level with StatsBomb.
7. **Using the model** ([07](notebooks/07_finishing.ipynb)): xG predicts future goals better
   than past goals; who beat their xG; finishing is mostly luck within a season.

Every choice is made on the training matches only, with 5-fold cross-validation grouped by match;
differences between models are tested with a paired bootstrap over matches.

## Using the model

```python
from football_xg.data import load_model_table
from football_xg.models import WITH_CONTEXT, add_model_columns, make_logistic_model

shots = add_model_columns(load_model_table())
model = make_logistic_model(WITH_CONTEXT).fit(shots, shots["is_goal"])
shots["xg"] = model.predict_proba(shots)[:, 1]
```

The model needs StatsBomb freeze frames, so it rates shots from StatsBomb event data. The data
tables are built first (see Development setup).

## Repository layout

```
src/football_xg/   library code: data loading, cleaning, features, models, evaluation, plots
scripts/           entry points: download the data, build the model tables and the figures
notebooks/         the analysis, as a story, executed with outputs
tests/             unit tests on small synthetic data (no download needed)
docs/              data dictionary (every column, raw and engineered) and the README figures
```

Notebooks call the library for every feature, model, test and chart; the library is unit-tested.

## Limitations

- Trained on one season of four leagues. It holds on four international tournaments
  (2018–2024), but our small edge over StatsBomb on the league test set comes mostly from
  Ligue 1 and disappears there: the fair claim is "as good as", not "better than".
- Freeze frames are snapshots: no player speed or body orientation, and no ball height at the
  moment of the shot.
- Penalties are not modelled; the usual practice is a fixed xG (about 0.75 here).
- Weather and other context outside the event data are not available.

## Data

Event data from [StatsBomb Open Data](https://github.com/hudl/open-data), accessed with
[statsbombpy](https://github.com/statsbomb/statsbombpy). Data provided by StatsBomb (Hudl).

The four full men's 2015/16 seasons in the open data: Premier League, La Liga, Serie A and
Ligue 1 (~1,500 matches), for building and testing the model. As an outside test only: the men's
World Cups 2018 and 2022 and Euros 2020 and 2024 (230 matches). The data is downloaded on first
use and cached locally in `data/` (not committed).

## Development setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                   # create the environment and install pinned dependencies
uv run pre-commit install                 # run lint/format checks on every commit
uv run pytest                             # run the test suite
uv run python scripts/build_dataset.py    # download (once) and build data/processed/shots.parquet
uv run python scripts/build_features.py   # build the model tables (about 5 minutes)

# the outside test set (notebook 06 §8) and the README figures
uv run python scripts/build_dataset.py --dataset tournaments
uv run python scripts/build_features.py --dataset tournaments
uv run python scripts/make_figures.py
```

To re-run a notebook and save its outputs (each takes 1–8 minutes on a laptop):

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/04_judging_and_logistic_regression.ipynb
```
