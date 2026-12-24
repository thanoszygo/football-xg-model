"""Tests for football_xg.boosting, on the synthetic model table."""

import numpy as np
import pandas as pd
import pytest

from football_xg.boosting import (
    MONOTONE,
    TREE_CATEGORIES,
    TREE_FLAGS,
    TREE_NUMERIC,
    EarlyStoppedBoosting,
    category_levels,
    make_ebm,
    tree_inputs,
)
from football_xg.evaluation import cross_validate, grouped_folds
from football_xg.models import add_model_columns


def test_tree_inputs_types(model_table: pd.DataFrame) -> None:
    inputs = tree_inputs(add_model_columns(model_table))

    assert list(inputs.columns) == [*TREE_NUMERIC, *TREE_FLAGS, *TREE_CATEGORIES]
    assert inputs["gk_distance_to_goal"].isna().sum() == 2  # missing values stay missing
    assert set(inputs["one_on_one"].unique()) <= {0, 1}
    assert isinstance(inputs["body_part"].dtype, pd.CategoricalDtype)
    assert "cone_band" not in inputs  # trees use the plain count


def test_tree_inputs_extra_columns(model_table: pd.DataFrame) -> None:
    table = add_model_columns(model_table).assign(score_difference=1, weak_foot=True)

    inputs = tree_inputs(table, extra_numeric=("score_difference",), extra_flags=("weak_foot",))

    assert inputs["score_difference"].dtype == float and inputs["weak_foot"].eq(1).all()


@pytest.mark.parametrize("library", ["lightgbm", "xgboost"])
def test_boosting_predicts_probabilities_and_stops_early(
    model_table: pd.DataFrame, library: str
) -> None:
    inputs = tree_inputs(model_table)
    model = EarlyStoppedBoosting(library=library, max_leaves=4, min_child_samples=20)

    model.fit(inputs, model_table["is_goal"], groups=model_table["match_id"])
    p = model.predict_proba(inputs)[:, 1]

    assert 1 <= model.n_trees_ < 5000
    assert ((p > 0) & (p < 1)).all()
    # Distance drives the synthetic goals: closer shots must get more xG on average.
    close = model_table["distance"] < model_table["distance"].median()
    assert p[close].mean() > p[~close].mean()


@pytest.mark.parametrize("library", ["lightgbm", "xgboost"])
def test_monotone_constraint_on_distance_holds(model_table: pd.DataFrame, library: str) -> None:
    inputs = tree_inputs(model_table)
    model = EarlyStoppedBoosting(library=library, max_leaves=4, min_child_samples=20)
    model.fit(inputs, model_table["is_goal"], groups=model_table["match_id"])
    shot = inputs.iloc[[0] * 30].copy()
    shot["distance"] = np.linspace(2, 40, 30)

    xg = model.predict_proba(shot)[:, 1]

    assert MONOTONE["distance"] == -1
    assert (np.diff(xg) <= 1e-12).all()  # never rises as the shot moves further away


def test_boosting_works_inside_cross_validation(model_table: pd.DataFrame) -> None:
    y = model_table["is_goal"]
    folds = grouped_folds(y, model_table["match_id"], n_splits=3, seed=0)
    model = EarlyStoppedBoosting(max_leaves=4, min_child_samples=20)

    oof, scores = cross_validate(
        model, tree_inputs(model_table), y, folds, groups=model_table["match_id"]
    )

    assert oof.notna().all()
    assert len(scores) == 3


# The tiny synthetic table has missing keeper data; the EBM warns that its plots hide it.
@pytest.mark.filterwarnings("ignore:Missing values detected")
def test_ebm_fits_and_predicts(model_table: pd.DataFrame) -> None:
    inputs = tree_inputs(model_table)

    ebm = make_ebm().fit(inputs, model_table["is_goal"])

    assert ebm.predict_proba(inputs).shape == (len(inputs), 2)


def test_new_rows_keep_the_training_category_codes(model_table: pd.DataFrame) -> None:
    inputs = tree_inputs(model_table)
    one_row = tree_inputs(model_table.iloc[[0]], category_levels(inputs))

    for column in TREE_CATEGORIES:
        assert list(one_row[column].cat.categories) == list(inputs[column].cat.categories)
