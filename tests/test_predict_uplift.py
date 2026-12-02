
"""Tests for the final uplift model inference pipeline."""

import numpy as np
import pandas as pd
import pytest

from uplift_marketing.data.prepare_data import build_preprocessor
from uplift_marketing.modeling.predict_uplift import (
    predict_customer_uplift,
    validate_customer_features,
)
from uplift_marketing.modeling.rf_t_learner import RandomForestTLearner


FEATURE_COLUMNS = [
    "recency",
    "history",
    "mens",
    "womens",
    "newbie",
    "history_segment",
    "zip_code",
    "channel",
]


def make_customer_data(n=80):
    """Create synthetic customer features."""

    rng = np.random.default_rng(42)

    return pd.DataFrame(
        {
            "recency": rng.integers(1, 13, size=n),
            "history": rng.uniform(100, 1000, size=n),
            "mens": rng.integers(0, 2, size=n),
            "womens": rng.integers(0, 2, size=n),
            "newbie": rng.integers(0, 2, size=n),
            "history_segment": [
                f"segment_{i % 4}" for i in range(n)
            ],
            "zip_code": [
                ["Urban", "Rural", "Surburban"][i % 3]
                for i in range(n)
            ],
            "channel": [
                ["Web", "Phone", "Multichannel"][i % 3]
                for i in range(n)
            ],
        }
    )


def make_training_artifacts():
    """Fit synthetic preprocessing and uplift-model artifacts."""

    customers = make_customer_data()

    treatment = np.tile([0, 1], 40)
    outcomes = np.tile([0, 1, 0, 0, 1, 0, 0, 0], 10)

    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(customers)

    model = RandomForestTLearner(
        model_params={
            "n_estimators": 10,
            "min_samples_leaf": 2,
            "max_features": "sqrt",
            "random_state": 42,
            "n_jobs": 1,
        }
    )

    model.fit(transformed, treatment, outcomes)

    metadata = {
        "feature_columns": FEATURE_COLUMNS,
        "transformed_feature_count": len(
            preprocessor.get_feature_names_out()
        ),
    }

    return {
        "preprocessor": preprocessor,
        "model": model,
        "metadata": metadata,
    }


@pytest.fixture
def artifacts():
    return make_training_artifacts()


@pytest.fixture
def new_customers():
    return make_customer_data(n=5)


def test_validate_customer_features_accepts_valid_data(new_customers):
    validated = validate_customer_features(
        new_customers,
        FEATURE_COLUMNS,
    )

    assert validated.shape == (5, 8)
    assert list(validated.columns) == FEATURE_COLUMNS


def test_validate_customer_features_reorders_columns(new_customers):
    shuffled = new_customers[list(reversed(FEATURE_COLUMNS))]

    validated = validate_customer_features(
        shuffled,
        FEATURE_COLUMNS,
    )

    assert list(validated.columns) == FEATURE_COLUMNS


def test_validate_customer_features_rejects_non_dataframe():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        validate_customer_features(
            [{"recency": 1}],
            FEATURE_COLUMNS,
        )


def test_validate_customer_features_rejects_empty_dataframe():
    empty = pd.DataFrame(columns=FEATURE_COLUMNS)

    with pytest.raises(ValueError, match="No customer records"):
        validate_customer_features(empty, FEATURE_COLUMNS)


def test_validate_customer_features_rejects_missing_columns(new_customers):
    incomplete = new_customers.drop(columns=["history"])

    with pytest.raises(ValueError, match="Missing required features"):
        validate_customer_features(incomplete, FEATURE_COLUMNS)


def test_validate_customer_features_rejects_unexpected_columns(new_customers):
    unexpected = new_customers.copy()
    unexpected["conversion"] = 0

    with pytest.raises(ValueError, match="Unexpected columns"):
        validate_customer_features(unexpected, FEATURE_COLUMNS)


def test_validate_customer_features_rejects_missing_values(new_customers):
    invalid = new_customers.copy()
    invalid.loc[0, "history"] = np.nan

    with pytest.raises(ValueError, match="Missing values"):
        validate_customer_features(invalid, FEATURE_COLUMNS)


@pytest.mark.parametrize("invalid_value", ["not-a-number", "unknown"])
def test_validate_customer_features_rejects_invalid_numeric_values(
    new_customers,
    invalid_value,
):
    invalid = new_customers.copy()
    invalid["history"] = invalid["history"].astype(object)
    invalid.loc[0, "history"] = invalid_value

    with pytest.raises(ValueError, match="must contain numeric values"):
        validate_customer_features(invalid, FEATURE_COLUMNS)


@pytest.mark.parametrize("invalid_value", [np.inf, -np.inf])
def test_validate_customer_features_rejects_infinite_values(
    new_customers,
    invalid_value,
):
    invalid = new_customers.copy()
    invalid.loc[0, "history"] = invalid_value

    with pytest.raises(ValueError, match="non-finite"):
        validate_customer_features(invalid, FEATURE_COLUMNS)


def test_validate_customer_features_rejects_invalid_binary_values(
    new_customers,
):
    invalid = new_customers.copy()
    invalid.loc[0, "mens"] = 2

    with pytest.raises(ValueError, match="only 0 or 1"):
        validate_customer_features(invalid, FEATURE_COLUMNS)


def test_validate_customer_features_rejects_empty_categories(new_customers):
    invalid = new_customers.copy()
    invalid.loc[0, "channel"] = " "

    with pytest.raises(ValueError, match="non-empty strings"):
        validate_customer_features(invalid, FEATURE_COLUMNS)


def test_validate_customer_features_allows_unknown_categories(new_customers):
    new_customers.loc[0, "channel"] = "NewChannel"

    validated = validate_customer_features(
        new_customers,
        FEATURE_COLUMNS,
    )

    assert validated.loc[0, "channel"] == "NewChannel"


def test_predict_customer_uplift_returns_expected_columns(
    artifacts,
    new_customers,
):
    results = predict_customer_uplift(new_customers, artifacts)

    expected_columns = [
        "predicted_conversion_if_emailed",
        "predicted_conversion_if_not_emailed",
        "estimated_uplift",
        "experimental_recommendation",
    ]

    assert list(results.columns) == expected_columns
    assert len(results) == len(new_customers)


def test_predict_customer_uplift_probabilities_are_bounded(
    artifacts,
    new_customers,
):
    results = predict_customer_uplift(new_customers, artifacts)

    assert results["predicted_conversion_if_emailed"].between(0, 1).all()
    assert results["predicted_conversion_if_not_emailed"].between(0, 1).all()


def test_predict_customer_uplift_is_difference_of_potential_outcomes(
    artifacts,
    new_customers,
):
    results = predict_customer_uplift(new_customers, artifacts)

    expected_uplift = (
        results["predicted_conversion_if_emailed"]
        - results["predicted_conversion_if_not_emailed"]
    )

    np.testing.assert_allclose(
        results["estimated_uplift"],
        expected_uplift,
    )


def test_predict_customer_uplift_recommendation_matches_sign(
    artifacts,
    new_customers,
):
    results = predict_customer_uplift(new_customers, artifacts)

    expected = np.where(
        results["estimated_uplift"] > 0,
        "consider_targeting",
        "do_not_target_based_on_model",
    )

    assert np.array_equal(
        results["experimental_recommendation"].to_numpy(),
        expected,
    )


def test_predict_customer_uplift_preserves_input_index(
    artifacts,
    new_customers,
):
    new_customers.index = [101, 205, 309, 413, 517]

    results = predict_customer_uplift(new_customers, artifacts)

    assert results.index.tolist() == [101, 205, 309, 413, 517]


def test_predict_customer_uplift_rejects_missing_artifacts(new_customers):
    with pytest.raises(ValueError, match="artifacts must contain"):
        predict_customer_uplift(
            new_customers,
            {"model": object()},
        )


def test_predict_customer_uplift_rejects_non_dictionary_artifacts(
    new_customers,
):
    with pytest.raises(TypeError, match="artifacts must be a dictionary"):
        predict_customer_uplift(new_customers, None)
