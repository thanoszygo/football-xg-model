"""Tests for football_xg.models: pipelines, odds ratios, effect curves, assumption checks."""

import numpy as np
import pandas as pd
import pytest

from football_xg.models import (
    BASELINE,
    FORMS,
    FULL_CURVED,
    FULL_STRAIGHT,
    SELECTED,
    WITH_CONTEXT,
    WITH_VIEW,
    LogisticSpec,
    RestrictedCubicSpline,
    add_model_columns,
    design_matrix,
    empirical_logit,
    fit_statsmodels,
    interaction_curves,
    make_logistic_model,
    odds_ratio_table,
    readable_term,
    reference_shot,
    select_variables,
    shape_summary,
    significance_table,
    variable_columns,
    variance_inflation,
    with_form,
)


def test_add_model_columns_bands_defenders() -> None:
    table = pd.DataFrame({"defenders_in_cone": [0.0, 1.0, 2.0, 3.0, 6.0, np.nan]})
    bands = add_model_columns(table)["cone_band"].tolist()
    assert bands == ["0", "1", "2", "3+", "3+", "0"]


@pytest.mark.parametrize("spec", [BASELINE, FULL_STRAIGHT, FULL_CURVED], ids=lambda s: s.name)
def test_every_spec_fits_and_predicts_probabilities(spec, model_table: pd.DataFrame) -> None:
    table = add_model_columns(model_table)
    model = make_logistic_model(spec).fit(table, table["is_goal"])
    p = model.predict_proba(table)[:, 1]
    assert np.all((p > 0) & (p < 1))
    # An unpenalised logistic regression with an intercept matches the goal total exactly.
    assert p.sum() == pytest.approx(table["is_goal"].sum(), rel=1e-2)


def test_model_handles_missing_values_unseen_in_training(model_table: pd.DataFrame) -> None:
    table = add_model_columns(model_table)
    complete = table.dropna(subset=["gk_distance_to_goal"])
    model = make_logistic_model(FULL_CURVED).fit(complete, complete["is_goal"])
    new = table.head(1).assign(gk_distance_to_goal=np.nan, nearest_defender_distance=np.nan)
    assert 0 < model.predict_proba(new)[0, 1] < 1


def test_baseline_learns_that_distance_lowers_xg(model_table: pd.DataFrame) -> None:
    model = make_logistic_model(BASELINE).fit(model_table, model_table["is_goal"])
    odds = odds_ratio_table(fit_statsmodels(model, model_table, model_table["is_goal"]))
    assert odds.loc["distance", "odds_ratio"] < 1
    assert odds.loc["distance", "ci_low"] < odds.loc["distance", "odds_ratio"]
    assert odds.loc["distance", "odds_ratio"] < odds.loc["distance", "ci_high"]


def test_odds_ratio_table_matches_textbook_standard_error() -> None:
    # One binary feature: the coefficient is the log odds ratio of a 2x2 table and its
    # standard error is sqrt(1/a + 1/b + 1/c + 1/d).
    table = pd.DataFrame(
        {
            "flag": [True] * 40 + [False] * 60,
            "is_goal": [True] * 10 + [False] * 30 + [True] * 6 + [False] * 54,
        }
    )
    model = make_logistic_model(LogisticSpec(name="one flag", flags=("flag",)))
    fitted = model.fit(table, table["is_goal"])
    odds = odds_ratio_table(fit_statsmodels(fitted, table, table["is_goal"]))
    assert odds.loc["flag", "odds_ratio"] == pytest.approx((10 / 30) / (6 / 54), rel=1e-4)
    assert odds.loc["flag", "se"] == pytest.approx(
        np.sqrt(1 / 10 + 1 / 30 + 1 / 6 + 1 / 54), rel=1e-3
    )


def test_readable_term() -> None:
    assert readable_term("body_part_Head") == "Body part: Head (vs Foot)"
    assert readable_term("cone_band_3+") == "Defenders in cone: 3+ (vs 0)"
    assert readable_term("open_goal") == "Open goal"


def test_reference_shot_is_a_plain_shot(model_table: pd.DataFrame) -> None:
    reference = reference_shot(add_model_columns(model_table))
    assert len(reference) == 1
    assert reference.loc[0, "body_part"] == "Foot"
    assert not reference.loc[0, "open_goal"]
    assert reference.loc[0, "distance"] == pytest.approx(model_table["distance"].median())


def test_empirical_logit_bins() -> None:
    values = pd.Series(np.arange(100.0))
    y = pd.Series(values < 50)
    table = empirical_logit(values, y, bins=4)
    assert table["shots"].tolist() == [25, 25, 25, 25]
    assert table["logit"].is_monotonic_decreasing


def test_variance_inflation_detects_near_copies() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    frame = pd.DataFrame(
        {"a": a, "copy": a + rng.normal(scale=0.05, size=500), "other": rng.normal(size=500)}
    )
    vif = variance_inflation(frame)
    assert vif["copy"] > 100
    assert vif["other"] == pytest.approx(1, abs=0.05)


def test_restricted_cubic_spline_basis() -> None:
    x = pd.DataFrame({"d": np.linspace(0, 100, 1001)})
    spline = RestrictedCubicSpline().fit(x)
    basis = spline.transform(x)
    # 5 knots -> the straight line plus 3 curve terms.
    assert basis.shape == (1001, 4)
    assert list(spline.get_feature_names_out()) == ["d_rcs0", "d_rcs1", "d_rcs2", "d_rcs3"]
    np.testing.assert_allclose(basis[:, 0], x["d"])
    # Below the first knot the curve terms are 0; beyond the last they are straight lines
    # (second differences 0). Knots at the 5% and 95% quantiles: 5 and 95.
    assert np.allclose(basis[x["d"] < 5, 1:], 0)
    beyond = basis[x["d"] > 96, 1:]
    np.testing.assert_allclose(np.diff(beyond, n=2, axis=0), 0, atol=1e-9)
    # Not a near-copy of a constant: the columns plus an intercept have full rank.
    design = np.column_stack([np.ones(len(basis)), basis])
    assert np.linalg.matrix_rank(design) == 5


def test_restricted_cubic_spline_rejects_too_few_values() -> None:
    with pytest.raises(ValueError, match="distinct"):
        RestrictedCubicSpline().fit(pd.DataFrame({"d": [1.0] * 50 + [2.0] * 50}))


def test_spec_without_and_straighten() -> None:
    spec = FULL_CURVED.without("play_pattern", "redirect").straighten("distance", name="new")
    assert spec.name == "new"
    assert "play_pattern" not in spec.categorical
    assert "redirect" not in spec.flags
    assert spec.linear == ("distance",)
    assert "distance" not in spec.curved


def test_sklearn_and_statsmodels_agree(model_table: pd.DataFrame) -> None:
    table = add_model_columns(model_table)
    model = make_logistic_model(FULL_CURVED).fit(table, table["is_goal"])
    results = fit_statsmodels(model, table, table["is_goal"], groups=table["match_id"])
    design = design_matrix(model, table)
    # Same likelihood, same predictions (spline weights themselves are weakly identified
    # on 800 synthetic shots, and the "keeper missing" column rests on 2 rows; weights are
    # compared exactly on a well-conditioned model below).
    np.testing.assert_allclose(results.predict(design), model.predict_proba(table)[:, 1], atol=5e-3)
    classic = make_logistic_model(BASELINE).fit(table, table["is_goal"])
    classic_results = fit_statsmodels(classic, table, table["is_goal"])
    sklearn_coef = np.concatenate([classic["model"].intercept_, classic["model"].coef_.ravel()])
    np.testing.assert_allclose(classic_results.params.to_numpy(), sklearn_coef, atol=1e-4)
    assert design.columns[0] == "intercept"
    assert (design["intercept"] == 1).all()


def test_variable_columns_groups_levels_splines_and_missing_flag(model_table: pd.DataFrame) -> None:
    table = add_model_columns(model_table)
    model = make_logistic_model(FULL_CURVED).fit(table, table["is_goal"])
    owned = variable_columns(FULL_CURVED, design_matrix(model, table).columns)
    assert owned["distance"] == [f"distance_rcs{j}" for j in range(4)]
    assert "missingindicator_gk_distance_to_goal" in owned["gk_distance_to_goal"]
    assert len(owned["body_part"]) == 2  # Head and Other; Foot is the reference
    assert owned["open_goal"] == ["open_goal"]


def test_significance_table_finds_the_real_signal(model_table: pd.DataFrame) -> None:
    # In the synthetic data only distance drives the goals.
    table = add_model_columns(model_table)
    model = make_logistic_model(FULL_CURVED).fit(table, table["is_goal"])
    tests = significance_table(model, FULL_CURVED, table, table["is_goal"], table["match_id"])
    assert set(tests.index) == set(FULL_CURVED.columns)
    assert tests.loc["distance", "lr_p_value"] < 0.001
    assert tests.loc["distance", "columns"] == 4
    assert tests["lr_p_value"].between(0, 1).all()
    assert np.isnan(tests.loc["open_goal", "curve_p_value"])


def test_select_variables_needs_both_rules() -> None:
    significance = pd.DataFrame(
        {
            "robust_p_value": [0.001, 0.4, 0.4, 0.001],
            "curve_p_value": [0.6, np.nan, np.nan, 0.001],
        },
        index=["distance", "noise", "useful_but_weak", "angle"],
    )
    drop_one = pd.DataFrame(
        {"log_loss_increase": [0.001, -0.0001, 0.0002, 0.004]}, index=significance.index
    )
    drop, straighten = select_variables(significance, drop_one)
    assert drop == ["noise"]  # not significant AND no help
    assert straighten == ["distance"]


def test_interaction_curves_shape_and_geometry(model_table: pd.DataFrame) -> None:
    reference = reference_shot(add_model_columns(model_table))
    seen = []

    def predict(rows: pd.DataFrame) -> np.ndarray:
        seen.append(rows)
        return rows["goal_visible"].to_numpy() / rows["distance"].to_numpy()

    curves = interaction_curves(predict, reference, [6.0, 20.0], np.array([0.0, 0.5, 1.0]))

    assert curves.shape == (3, 2)
    assert list(curves.columns) == [6.0, 20.0]
    assert seen[0]["distance"].iloc[0] == pytest.approx(6.0)
    assert curves.loc[1.0, 6.0] == pytest.approx(1 / 6)


@pytest.mark.parametrize("spec", [SELECTED, WITH_VIEW], ids=lambda s: s.name)
def test_chosen_specs_fit_on_the_model_table(model_table: pd.DataFrame, spec: LogisticSpec) -> None:
    table = add_model_columns(model_table)

    model = make_logistic_model(spec).fit(table, table["is_goal"])

    assert model.predict_proba(table).shape == (len(table), 2)


@pytest.mark.parametrize("form", FORMS)
def test_with_form_fits_every_shape(model_table: pd.DataFrame, form: str) -> None:
    spec = SELECTED
    table, reshaped = with_form(add_model_columns(model_table), spec, "distance", form)
    assert set(reshaped.categorical) == set(spec.categorical)
    assert ("distance" in reshaped.curved) == (form == "spline")
    probabilities = make_logistic_model(reshaped).fit(table, table["is_goal"]).predict_proba(table)
    assert np.all((probabilities > 0) & (probabilities < 1))


def test_with_form_columns() -> None:
    spec = LogisticSpec(name="s", linear=("distance",), curved=("angle",))
    table = pd.DataFrame({"distance": [0.0, 3.0], "angle": [10.0, 20.0]})
    logged, log_spec = with_form(table, spec, "distance", "log")
    assert log_spec.linear == ("log_distance",) and log_spec.curved == ("angle",)
    assert logged["log_distance"].tolist() == pytest.approx([0.0, np.log(4.0)])
    cubed, cubic_spec = with_form(table, spec, "angle", "cubic")
    assert cubic_spec.linear == ("distance", "angle", "angle_squared", "angle_cubed")
    assert cubed["angle_cubed"].tolist() == [1000.0, 8000.0]


def test_with_form_rejects_bad_input() -> None:
    spec = LogisticSpec(name="s", linear=("distance",))
    with pytest.raises(ValueError, match="form"):
        with_form(pd.DataFrame({"distance": [1.0]}), spec, "distance", "exp")
    with pytest.raises(ValueError, match="not a numeric"):
        with_form(pd.DataFrame({"distance": [1.0]}), spec, "angle", "log")


# The new columns are constant here (score 0, no weak foot), so the solver warns; harmless.
@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
@pytest.mark.filterwarnings("ignore::scipy.linalg.LinAlgWarning")
def test_with_context_extends_with_view(model_table: pd.DataFrame) -> None:
    table = add_model_columns(model_table).assign(score_difference=0, weak_foot=False)
    assert set(WITH_CONTEXT.columns) - set(WITH_VIEW.columns) == {"score_difference", "weak_foot"}
    make_logistic_model(WITH_CONTEXT).fit(table, table["is_goal"])


def test_shape_summary_compares_our_shape_with_the_best() -> None:
    spec = LogisticSpec(name="s", linear=("distance",), curved=("angle",))
    log_losses = pd.DataFrame(
        {"straight": [0.250, 0.252], "log": [0.251, 0.251], "spline": [0.2505, 0.250]},
        index=["distance", "angle"],
    )
    table = shape_summary(log_losses, spec)

    assert table["in_our_model"].tolist() == ["straight", "spline"]
    assert table["best_shape"].tolist() == ["straight", "spline"]
    assert table.loc["angle", "straight_line_extra_x1000"] == pytest.approx(2.0)
    assert table["our_shape_extra_x1000"].tolist() == pytest.approx([0.0, 0.0])
