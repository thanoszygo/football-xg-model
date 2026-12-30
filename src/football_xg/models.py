"""Logistic-regression xG models: which features, in which form, and how to read them.

A model is described by a ``LogisticSpec`` (which columns, and how each is encoded) and
built into a scikit-learn pipeline by ``make_logistic_model``. The pipeline does all the
preparation itself (filling missing values, scaling, one-hot encoding, splines), so it is
learned on the training rows only and applied unchanged to new rows: no leakage.
"""

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from pydantic import BaseModel, ConfigDict
from scipy.stats import chi2
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.discrete.discrete_model import BinaryResultsWrapper

from football_xg.config import PITCH, PitchConfig
from football_xg.features import shot_angle, shot_distance

# The level every other level of a category is compared with: the most common, "plain" shot.
REFERENCE_LEVELS: dict[str, str] = {
    "body_part": "Foot",
    "technique": "Normal",
    "play_pattern": "Regular Play",
    "assist_type": "None",
    "cone_band": "0",
}

FLAGS: tuple[str, ...] = (
    "under_pressure",
    "first_time",
    "one_on_one",
    "aerial_won",
    "open_goal",
    "redirect",
    "rebound",
    "after_ball_win",
)
CATEGORIES: tuple[str, ...] = ("body_part", "technique", "play_pattern", "assist_type")
# Columns with a few missing values (no goalkeeper / no defender in the freeze frame).
MAY_BE_MISSING: tuple[str, ...] = ("nearest_defender_distance", "gk_distance_to_goal")
# Missing values that also get a "was missing" column: 32 shots without a visible keeper.
# The single shot without any defender is only filled: one row cannot support a coefficient.
MISSING_FLAGGED: tuple[str, ...] = ("gk_distance_to_goal",)
# The numeric notebook-05 features (shooter's view, key-pass detail).
VIEW_NUMERIC: tuple[str, ...] = ("goal_visible", "gk_angle_off_line", "carry_after_pass")

# Knots of the curved effects: Harrell's recommended quantiles for 5 knots.
SPLINE_KNOT_QUANTILES: tuple[float, ...] = (0.05, 0.275, 0.5, 0.725, 0.95)


class RestrictedCubicSpline(TransformerMixin, BaseEstimator):
    """Restricted (natural) cubic spline basis, as in Harrell's *Regression Modeling Strategies*.

    Each input column x becomes ``k - 1`` columns for ``k`` knots: x itself (the straight
    line) and ``k - 2`` curve terms. Together they form a smooth curve made of cubic pieces
    joined at the knots, which is forced to be a **straight line beyond the outer knots**,
    so rare extreme values do not get wild predictions.

    Unlike a B-spline basis, the columns do not add up to a constant, so they are not a
    near-copy of the model's intercept. And if all curve-term coefficients are 0, the
    effect is exactly a straight line: "curve or line?" is one clean comparison.

    Args:
        quantiles: Where to put the knots, as quantiles of the training values.
    """

    def __init__(self, quantiles: tuple[float, ...] = SPLINE_KNOT_QUANTILES) -> None:
        self.quantiles = quantiles

    def fit(self, X: pd.DataFrame | np.ndarray, y: object = None) -> "RestrictedCubicSpline":
        """Place the knots at quantiles of each column."""
        values = np.asarray(X, dtype=float)
        self.knots_ = np.quantile(values, self.quantiles, axis=0).T  # (columns, knots)
        if np.any(np.diff(self.knots_, axis=1) <= 0):
            raise ValueError("Knots must be distinct: a column has too few different values.")
        self.feature_names_in_ = np.asarray(
            X.columns if isinstance(X, pd.DataFrame) else [f"x{i}" for i in range(values.shape[1])],
            dtype=object,
        )
        self.n_features_in_ = values.shape[1]
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Compute the basis columns: x, then one curve term per inner knot."""
        values = np.asarray(X, dtype=float)
        blocks = []
        for column, knots in enumerate(self.knots_):
            x = values[:, column]
            first, before_last, last = knots[0], knots[-2], knots[-1]

            def cube(t: float, x: np.ndarray = x) -> np.ndarray:
                return np.clip(x - t, 0, None) ** 3

            terms = [x]
            for knot in knots[:-2]:
                term = (
                    cube(knot)
                    - cube(before_last) * (last - knot) / (last - before_last)
                    + cube(last) * (before_last - knot) / (last - before_last)
                )
                # Divided by the squared knot range, so the terms have the scale of x.
                terms.append(term / (last - first) ** 2)
            blocks.append(np.column_stack(terms))
        return np.hstack(blocks)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Names: ``<column>_rcs0`` (the straight line), ``<column>_rcs1`` ... (curve terms)."""
        n_terms = len(self.quantiles) - 1
        return np.asarray(
            [f"{name}_rcs{j}" for name in self.feature_names_in_ for j in range(n_terms)],
            dtype=object,
        )


class LogisticSpec(BaseModel):
    """Which columns a logistic regression uses, and in which form.

    Attributes:
        name: Display name.
        linear: Numeric columns with a straight-line effect on the log-odds.
        curved: Numeric columns with a curved (spline) effect on the log-odds.
        categorical: Text columns, one-hot encoded against ``REFERENCE_LEVELS``.
        flags: True/False columns.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    linear: tuple[str, ...] = ()
    curved: tuple[str, ...] = ()
    categorical: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()

    @property
    def columns(self) -> list[str]:
        """Every input column the model reads."""
        return [*self.linear, *self.curved, *self.categorical, *self.flags]

    def straighten(self, *variables: str, name: str | None = None) -> "LogisticSpec":
        """A copy where the given curved variables get a straight line instead."""
        return LogisticSpec(
            name=name or self.name,
            linear=(*self.linear, *(v for v in self.curved if v in variables)),
            curved=tuple(v for v in self.curved if v not in variables),
            categorical=self.categorical,
            flags=self.flags,
        )

    def without(self, *variables: str, name: str | None = None) -> "LogisticSpec":
        """A copy of this spec without the given variables (e.g. after a significance test)."""
        return LogisticSpec(
            name=name or self.name,
            linear=tuple(v for v in self.linear if v not in variables),
            curved=tuple(v for v in self.curved if v not in variables),
            categorical=tuple(v for v in self.categorical if v not in variables),
            flags=tuple(v for v in self.flags if v not in variables),
        )


BASELINE = LogisticSpec(name="Classic: distance + angle", linear=("distance", "angle"))
FULL_STRAIGHT = LogisticSpec(
    name="All features, straight lines",
    linear=("distance", "angle", "defenders_in_cone", *MAY_BE_MISSING),
    categorical=CATEGORIES,
    flags=FLAGS,
)
FULL_CURVED = LogisticSpec(
    name="All features, curves",
    curved=("distance", "angle", *MAY_BE_MISSING),
    categorical=(*CATEGORIES, "cone_band"),
    flags=FLAGS,
)
# The model chosen in notebook 04 (significance tests + cross-validation): without play
# pattern, first-time and redirect, and with a straight line for distance.
SELECTED = FULL_CURVED.without("play_pattern", "first_time", "redirect").straighten(
    "distance", name="Selected variables"
)
# The model chosen in notebook 05: the selected model plus the shooter's-view features that
# passed the same two rules (significance + cross-validation).
WITH_VIEW = LogisticSpec(
    name="Selected + shooter's view",
    linear=("distance", "carry_after_pass", "nearest_defender_distance"),
    curved=(
        "angle",
        "gk_distance_to_goal",
        "goal_visible",
        "gk_angle_off_line",
    ),
    categorical=SELECTED.categorical,
    flags=SELECTED.flags,
)


# The final model (notebook 06): the shooter's-view model plus the two match-context features
# that passed the Holm-adjusted significance test and helped the cross-validated predictions.
WITH_CONTEXT = LogisticSpec(
    name="Final: + game state + weak foot",
    linear=(*WITH_VIEW.linear, "score_difference"),
    curved=WITH_VIEW.curved,
    categorical=WITH_VIEW.categorical,
    flags=(*WITH_VIEW.flags, "weak_foot"),
)

# The shapes a number's effect on the log-odds can take (notebook 06 §1).
FORMS: tuple[str, ...] = ("straight", "log", "quadratic", "cubic", "spline")


def shape_summary(log_losses: pd.DataFrame, spec: "LogisticSpec") -> pd.DataFrame:
    """Is each number of a spec in a good shape? One line per variable.

    Args:
        log_losses: Variables (index) x shapes (columns, from ``FORMS``): cross-validated
            log loss of the spec with that variable in that shape.
        spec: The spec being checked; its straight variables use "straight", its curved
            ones "spline".

    Returns:
        ``in_our_model`` (the spec's shape), ``best_shape``, and how much worse than the best
        our shape and a straight line are (``our_shape_extra_x1000``,
        ``straight_line_extra_x1000``; log loss x 1000, 0 = the best shape).
    """
    current = {v: "straight" for v in spec.linear} | {v: "spline" for v in spec.curved}
    extra = log_losses.sub(log_losses.min(axis=1), axis=0) * 1000
    table = pd.DataFrame(
        {
            "in_our_model": pd.Series(current),
            "best_shape": log_losses.idxmin(axis=1),
            "our_shape_extra_x1000": pd.Series(
                {v: extra.loc[v, shape] for v, shape in current.items()}
            ),
            "straight_line_extra_x1000": extra["straight"],
        }
    )
    return table.loc[log_losses.index]


def with_form(
    features: pd.DataFrame, spec: LogisticSpec, variable: str, form: str
) -> tuple[pd.DataFrame, LogisticSpec]:
    """Give one numeric variable of a spec another shape, keeping everything else.

    - "straight": one weight, the same change in log-odds per unit everywhere;
    - "log": a straight line on log(1 + x) (x clipped at 0), so the first units matter most;
    - "quadratic" / "cubic": x plus x² (and x³) as extra straight-line columns;
    - "spline": the restricted cubic spline used elsewhere (5 knots).

    Args:
        features: The model table.
        spec: A spec that uses ``variable`` (straight or curved).
        variable: The numeric column to reshape.
        form: One of ``FORMS``.

    Returns:
        The table with any helper columns added, and the new spec.

    Raises:
        ValueError: If ``form`` is unknown or ``variable`` is not a number of the spec.
    """
    if form not in FORMS:
        raise ValueError(f"form must be one of {FORMS}, got {form!r}")
    if variable not in (*spec.linear, *spec.curved):
        raise ValueError(f"{variable!r} is not a numeric variable of {spec.name!r}")
    base = spec.without(variable)
    values = features[variable].astype(float)
    extra: dict[str, pd.Series] = {}
    if form == "log":
        extra[f"log_{variable}"] = np.log1p(values.clip(lower=0))
    elif form in ("quadratic", "cubic"):
        extra[variable] = values
        extra[f"{variable}_squared"] = values**2
        if form == "cubic":
            extra[f"{variable}_cubed"] = values**3
    linear = tuple(extra) if extra else (variable,) if form == "straight" else ()
    curved = (variable,) if form == "spline" else ()
    new_spec = LogisticSpec(
        name=f"{variable}: {form}",
        linear=(*base.linear, *linear),
        curved=(*base.curved, *curved),
        categorical=base.categorical,
        flags=base.flags,
    )
    return features.assign(**{k: v for k, v in extra.items() if k != variable}), new_spec


def add_model_columns(features: pd.DataFrame) -> pd.DataFrame:
    """Add columns that exist only for modelling, derived from the feature table.

    - ``cone_band``: defenders in the shooting cone as "0", "1", "2", "3+". The goal rate
      drops most with the *first* defender (notebook 03 §5), which a straight line on the
      count cannot follow; separate levels can.
    - ``high_key_pass`` (only with the notebook-05 features): the key pass was in the air.
      A flag, not a category: "no key pass" is already a level of ``assist_type``.

    Args:
        features: The model table.

    Returns:
        A copy with the extra columns.
    """
    count = features["defenders_in_cone"].fillna(0).clip(upper=3).astype(int)
    table = features.assign(cone_band=count.astype(str).replace("3", "3+"))
    if "key_pass_height" in table:
        table["high_key_pass"] = table["key_pass_height"].eq("High")
    return table


def make_logistic_model(spec: LogisticSpec) -> Pipeline:
    """Build an (unfitted) logistic-regression pipeline from a spec.

    Preparation per column type:
    - missing values: filled with the training median, plus a 0/1 "was missing" column
      for the columns in ``MISSING_FLAGGED``;
    - straight-line numbers: standardised (mean 0, sd 1), so coefficients are comparable;
    - curved numbers: restricted cubic splines (``RestrictedCubicSpline``), then
      standardised, so the effect can bend;
    - categories: one column per level, the reference level left out;
    - flags: used as 0/1.

    The fit has no penalty (``alpha=0``): with ~28,000 shots and few columns there is
    little to gain from shrinking, and it keeps the coefficients' standard errors valid.

    Args:
        spec: The columns and their forms.

    Returns:
        A pipeline ("prepare" -> "model") with ``fit`` and ``predict_proba``.
    """
    missing = [c for c in MISSING_FLAGGED if c in (*spec.linear, *spec.curved)]
    steps: list[tuple] = []
    if spec.linear:
        steps.append(
            (
                "linear",
                Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                list(spec.linear),
            )
        )
    if spec.curved:
        steps.append(
            (
                "curved",
                Pipeline(
                    [
                        ("fill", SimpleImputer(strategy="median")),
                        ("spline", RestrictedCubicSpline()),
                        ("scale", StandardScaler()),
                    ]
                ),
                list(spec.curved),
            )
        )
    if missing:
        # A "was missing" column only for columns with gaps in the training rows. A new gap
        # at prediction time is just filled (error_on_new=False), not an error.
        indicator = MissingIndicator(features="missing-only", error_on_new=False)
        steps.append(("missing", indicator, missing))
    if spec.categorical:
        encoder = OneHotEncoder(
            drop=[REFERENCE_LEVELS[c] for c in spec.categorical],
            handle_unknown="ignore",
            sparse_output=False,
        )
        steps.append(("categorical", encoder, list(spec.categorical)))
    if spec.flags:
        steps.append(("flags", "passthrough", list(spec.flags)))

    prepare = ColumnTransformer(steps, verbose_feature_names_out=False)
    prepare.set_output(transform="pandas")
    # tol=1e-8: converge fully, so the weights match a statistics package to many decimals.
    model = LogisticRegression(alpha=0.0, solver="newton-cholesky", max_iter=200, tol=1e-8)
    return Pipeline([("prepare", prepare), ("model", model)])


def design_matrix(model: Pipeline, features: pd.DataFrame) -> pd.DataFrame:
    """The prepared inputs of a fitted pipeline plus an ``intercept`` column of ones.

    This is the matrix the logistic regression actually sees: splines, one-hot columns,
    flags as 0/1.
    """
    design = model["prepare"].transform(features).astype(float)
    return design.assign(intercept=1.0)[["intercept", *design.columns]]


def fit_statsmodels(
    model: Pipeline,
    features: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series | None = None,
) -> BinaryResultsWrapper:
    """Refit a pipeline's logistic regression in statsmodels, for standard errors and tests.

    scikit-learn fits the model; statsmodels reports it like a statistics package
    (coefficients, standard errors, p-values, likelihood). Both maximise the same
    likelihood without a penalty, so the coefficients agree.

    Args:
        model: A pipeline from ``make_logistic_model``, fitted on ``features``.
        features: The rows the model was fitted on.
        y: True/False outcomes.
        groups: Optional match of each row. If given, standard errors are
            **cluster-robust**: they allow shots of the same match to be related, which
            makes p-values honest (usually a little larger).

    Returns:
        The fitted statsmodels results.
    """
    logit = sm.Logit(np.asarray(y, dtype=float), design_matrix(model, features))
    if groups is None:
        return logit.fit(disp=0)
    return logit.fit(disp=0, cov_type="cluster", cov_kwds={"groups": np.asarray(groups)})


def odds_ratio_table(results: BinaryResultsWrapper) -> pd.DataFrame:
    """Coefficients as odds ratios with 95% confidence intervals and p-values.

    Args:
        results: Output of ``fit_statsmodels``.

    Returns:
        One row per column of the design matrix: ``coef``, ``se``, ``odds_ratio``,
        ``ci_low``, ``ci_high``, ``p_value``.
    """
    interval = results.conf_int()
    return pd.DataFrame(
        {
            "coef": results.params,
            "se": results.bse,
            "odds_ratio": np.exp(results.params),
            "ci_low": np.exp(interval[0]),
            "ci_high": np.exp(interval[1]),
            "p_value": results.pvalues,
        }
    )


def variable_columns(spec: LogisticSpec, design_columns: pd.Index) -> dict[str, list[str]]:
    """Which design-matrix columns belong to each input variable of the spec.

    A curved variable owns its spline columns (and its "was missing" column), a category
    owns one column per level. Tests of a *variable* drop all of its columns at once.
    """
    owned = {}
    for variable in spec.columns:
        owned[variable] = [
            c
            for c in design_columns
            if c == variable or c.startswith(f"{variable}_") or c == f"missingindicator_{variable}"
        ]
    return owned


def significance_table(
    model: Pipeline,
    spec: LogisticSpec,
    features: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
) -> pd.DataFrame:
    """Is each variable statistically significant, given all the others?

    Two tests per variable, both comparing the full model with the model without that
    variable (all its columns at once, e.g. all levels of a category):
    - **likelihood-ratio test**: twice the drop in log-likelihood, compared with a
      chi-squared distribution with as many degrees of freedom as columns removed;
    - **cluster-robust Wald test**: the same question with standard errors that allow shots
      of the same match to be related.

    For curved variables a third p-value asks whether the *curve* is needed, or a straight
    line would do (are all curve terms 0?).

    Args:
        model: A pipeline from ``make_logistic_model(spec)``, fitted on ``features``.
        spec: The spec the pipeline was built from.
        features: The rows the model was fitted on.
        y: True/False outcomes.
        groups: The match of each row.

    Returns:
        One row per variable: ``columns``, ``lr_statistic``, ``lr_p_value``,
        ``robust_p_value``, ``curve_p_value`` (curved variables only).
    """
    design = design_matrix(model, features)
    outcome = np.asarray(y, dtype=float)
    full = fit_statsmodels(model, features, y, groups)
    names = list(design.columns)

    def robust_p(columns: list[str]) -> float:
        restriction = np.zeros((len(columns), len(names)))
        for row, column in enumerate(columns):
            restriction[row, names.index(column)] = 1.0
        return float(full.wald_test(restriction, scalar=True).pvalue)

    rows = {}
    for variable, columns in variable_columns(spec, design.columns).items():
        reduced = sm.Logit(outcome, design.drop(columns=columns)).fit(disp=0)
        statistic = 2 * (full.llf - reduced.llf)
        curve = [c for c in columns if "_rcs" in c and not c.endswith("_rcs0")]
        rows[variable] = {
            "columns": len(columns),
            "lr_statistic": statistic,
            "lr_p_value": chi2.sf(statistic, len(columns)),
            "robust_p_value": robust_p(columns),
            "curve_p_value": robust_p(curve) if curve else np.nan,
        }
    return pd.DataFrame(rows).T.astype({"columns": int})


def select_variables(
    significance: pd.DataFrame, drop_one: pd.DataFrame, alpha: float = 0.05
) -> tuple[list[str], list[str]]:
    """Which variables to drop, and which curves to straighten, by two rules.

    - **Drop** a variable if it is not significant (cluster-robust p-value above ``alpha``)
      *and* removing it does not make the cross-validated predictions worse. Both must
      agree: a variable that helps predictions is kept even if its test is borderline.
    - **Straighten** a curved variable if its curve is not significant (``curve_p_value``
      above ``alpha``): a straight line is simpler and does as well.

    Args:
        significance: Output of ``significance_table``.
        drop_one: Output of ``evaluation.drop_one_scores``.
        alpha: Significance level.

    Returns:
        (variables to drop, variables to straighten).
    """
    joined = significance.join(drop_one)
    drop = joined.index[
        (joined["robust_p_value"] > alpha) & (joined["log_loss_increase"] <= 0)
    ].tolist()
    straighten = joined.index[(joined["curve_p_value"] > alpha) & ~joined.index.isin(drop)].tolist()
    return drop, straighten


_GROUP_NAMES: dict[str, str] = {
    "body_part": "Body part",
    "technique": "Technique",
    "play_pattern": "Play pattern",
    "assist_type": "Assist",
    "cone_band": "Defenders in cone",
}


def readable_term(term: str) -> str:
    """Readable label for a prepared column, e.g. "body_part_Head" -> "Body part: Head (vs Foot)".

    Args:
        term: A column name from the "prepare" step (or "intercept").

    Returns:
        The label used in tables and charts.
    """
    for column, group in _GROUP_NAMES.items():
        if term.startswith(f"{column}_"):
            level = term.removeprefix(f"{column}_")
            return f"{group}: {level} (vs {REFERENCE_LEVELS[column]})"
    if term.startswith("missingindicator_"):
        return f"{term.removeprefix('missingindicator_')} missing".replace("_", " ").capitalize()
    return term.replace("_", " ").capitalize()


def reference_shot(features: pd.DataFrame) -> pd.DataFrame:
    """A "typical" shot: median numbers, reference category levels, every flag False.

    Used to show the effect of one feature at a time: change only that feature and keep
    everything else at this shot.

    Args:
        features: The model table (after ``add_model_columns``).

    Returns:
        A one-row DataFrame with every model column.
    """
    numeric = ["x", "y", "distance", "angle", "defenders_in_cone", *MAY_BE_MISSING]
    numeric += [c for c in VIEW_NUMERIC if c in features]  # the notebook-05 features
    row = {c: float(features[c].median()) for c in numeric}
    row |= dict(REFERENCE_LEVELS)
    row |= dict.fromkeys(FLAGS, False)
    return pd.DataFrame([row])


def interaction_curves(
    predict: Callable[[pd.DataFrame], np.ndarray],
    reference: pd.DataFrame,
    distances: Sequence[float],
    visible: np.ndarray,
    pitch: PitchConfig = PITCH,
) -> pd.DataFrame:
    """Predicted xG as the open share of the goal varies, at several distances.

    The reference shot is moved straight in front of the goal to each distance (angle
    recomputed), then ``goal_visible`` runs through ``visible``. If the lines are parallel
    on the log-odds scale, the model has no interaction; if they fan out, it has one.

    Args:
        predict: Rows of the model table -> goal probabilities (any model).
        reference: Output of ``reference_shot``.
        distances: Distances in yards, one line each.
        visible: Values of ``goal_visible`` (0-1).
        pitch: Pitch geometry.

    Returns:
        Predicted xG, indexed by ``visible``, one column per distance.
    """
    curves = {}
    for distance in distances:
        x = pd.Series([pitch.goal_x - distance] * len(visible))
        y = pd.Series([pitch.goal_centre_y] * len(visible))
        rows = pd.concat([reference] * len(visible), ignore_index=True).assign(
            x=x,
            y=y,
            distance=shot_distance(x, y),
            angle=shot_angle(x, y),
            goal_visible=visible,
        )
        curves[distance] = predict(rows)
    return pd.DataFrame(curves, index=pd.Index(visible, name="goal_visible"))


# ---------------------------------------------------------------- assumption checks


def empirical_logit(values: pd.Series, y: pd.Series, bins: int = 15) -> pd.DataFrame:
    """Observed log-odds of a goal in quantile bins of one numeric feature.

    Logistic regression assumes each number has a *straight-line* effect on the log-odds.
    Plotting the observed log-odds per bin shows whether that holds. The +0.5 keeps the
    log finite in a bin with no goals.

    Args:
        values: A numeric feature.
        y: True/False outcomes.
        bins: Number of (roughly equal-sized) bins.

    Returns:
        One row per bin: ``value`` (mean of the feature), ``shots``, ``goals``, ``logit``.
    """
    frame = pd.DataFrame({"value": values, "y": y.astype(int)}).dropna()
    frame["bin"] = pd.qcut(frame["value"], bins, duplicates="drop")
    grouped = frame.groupby("bin", observed=True)
    table = pd.DataFrame(
        {"value": grouped["value"].mean(), "shots": grouped.size(), "goals": grouped["y"].sum()}
    ).reset_index(drop=True)
    table["logit"] = np.log((table["goals"] + 0.5) / (table["shots"] - table["goals"] + 0.5))
    return table


def variance_inflation(numeric: pd.DataFrame) -> pd.Series:
    """Variance inflation factor (VIF) of each numeric column.

    VIF = 1 / (1 - R²), where R² comes from predicting that column from all the others.
    1 = unrelated to the rest; above ~5–10, the column is so predictable from the others
    that its own coefficient becomes unstable (wide intervals). Computed as the diagonal of
    the inverse correlation matrix, which gives exactly these values.

    Args:
        numeric: Numeric columns without missing values.

    Returns:
        VIF per column.
    """
    inverse = np.linalg.inv(numeric.corr().to_numpy())
    return pd.Series(np.diag(inverse), index=numeric.columns, name="vif")
