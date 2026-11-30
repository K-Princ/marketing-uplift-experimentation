
import numpy as np
import pytest

from uplift_marketing.evaluation.bootstrap_policy import (
    bootstrap_policy_advantage,
)


@pytest.fixture
def sample_data():
    treatment = np.array([0, 1] * 50)
    outcomes = np.array([0, 1, 0, 0] * 25)
    predicted_uplift = np.linspace(-0.1, 0.1, 100)

    return treatment, outcomes, predicted_uplift


def test_returns_expected_result_keys(sample_data):
    treatment, outcomes, uplift = sample_data

    result = bootstrap_policy_advantage(
        treatment,
        outcomes,
        uplift,
        n_bootstrap=50,
    )

    expected_keys = {
        "targeting_fraction",
        "customers_selected",
        "model_incremental_conversions",
        "random_expected_incremental_conversions",
        "model_advantage",
        "bootstrap_mean_advantage",
        "bootstrap_standard_error",
        "confidence_level",
        "confidence_interval_lower",
        "confidence_interval_upper",
        "bootstrap_probability_positive",
        "n_bootstrap",
        "treatment_probability",
    }

    assert expected_keys.issubset(result.keys())


def test_selected_customer_count(sample_data):
    treatment, outcomes, uplift = sample_data

    result = bootstrap_policy_advantage(
        treatment,
        outcomes,
        uplift,
        targeting_fraction=0.5,
        n_bootstrap=50,
    )

    assert result["customers_selected"] == 50


def test_targeting_fraction_one_has_zero_advantage(sample_data):
    treatment, outcomes, uplift = sample_data

    result = bootstrap_policy_advantage(
        treatment,
        outcomes,
        uplift,
        targeting_fraction=1.0,
        n_bootstrap=100,
    )

    assert result["model_advantage"] == pytest.approx(0.0)
    assert result["confidence_interval_lower"] == pytest.approx(0.0)
    assert result["confidence_interval_upper"] == pytest.approx(0.0)


def test_point_estimate_matches_policy_difference(sample_data):
    treatment, outcomes, uplift = sample_data

    result = bootstrap_policy_advantage(
        treatment,
        outcomes,
        uplift,
        targeting_fraction=0.5,
        n_bootstrap=50,
    )

    expected = (
        result["model_incremental_conversions"]
        - result["random_expected_incremental_conversions"]
    )

    assert result["model_advantage"] == pytest.approx(expected)


def test_confidence_interval_is_ordered(sample_data):
    treatment, outcomes, uplift = sample_data

    result = bootstrap_policy_advantage(
        treatment,
        outcomes,
        uplift,
        n_bootstrap=100,
    )

    assert (
        result["confidence_interval_lower"]
        <= result["confidence_interval_upper"]
    )


def test_bootstrap_probability_is_between_zero_and_one(sample_data):
    treatment, outcomes, uplift = sample_data

    result = bootstrap_policy_advantage(
        treatment,
        outcomes,
        uplift,
        n_bootstrap=100,
    )

    assert 0 <= result["bootstrap_probability_positive"] <= 1


def test_reproducible_results(sample_data):
    treatment, outcomes, uplift = sample_data

    first = bootstrap_policy_advantage(
        treatment,
        outcomes,
        uplift,
        n_bootstrap=100,
        random_state=42,
    )

    second = bootstrap_policy_advantage(
        treatment,
        outcomes,
        uplift,
        n_bootstrap=100,
        random_state=42,
    )

    assert first == second


def test_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        bootstrap_policy_advantage(
            [0, 1],
            [0, 1, 0],
            [0.1, 0.2],
        )


def test_rejects_non_binary_treatment():
    with pytest.raises(ValueError, match="Treatment"):
        bootstrap_policy_advantage(
            [0, 1, 2, 0],
            [0, 1, 0, 1],
            [0.1, 0.2, 0.3, 0.4],
        )


def test_rejects_non_binary_outcomes():
    with pytest.raises(ValueError, match="Outcomes"):
        bootstrap_policy_advantage(
            [0, 1, 0, 1],
            [0, 1, 2, 0],
            [0.1, 0.2, 0.3, 0.4],
        )


def test_rejects_non_finite_predictions():
    with pytest.raises(ValueError, match="finite"):
        bootstrap_policy_advantage(
            [0, 1, 0, 1],
            [0, 1, 0, 1],
            [0.1, np.nan, 0.3, 0.4],
        )


def test_rejects_invalid_targeting_fraction():
    with pytest.raises(ValueError, match="Targeting fraction"):
        bootstrap_policy_advantage(
            [0, 1, 0, 1],
            [0, 1, 0, 1],
            [0.1, 0.2, 0.3, 0.4],
            targeting_fraction=0,
        )


def test_rejects_invalid_bootstrap_count():
    with pytest.raises(ValueError, match="n_bootstrap"):
        bootstrap_policy_advantage(
            [0, 1, 0, 1],
            [0, 1, 0, 1],
            [0.1, 0.2, 0.3, 0.4],
            n_bootstrap=1,
        )


def test_rejects_invalid_confidence_level():
    with pytest.raises(ValueError, match="Confidence level"):
        bootstrap_policy_advantage(
            [0, 1, 0, 1],
            [0, 1, 0, 1],
            [0.1, 0.2, 0.3, 0.4],
            confidence_level=1.0,
        )


def test_rejects_invalid_treatment_probability():
    with pytest.raises(ValueError, match="Treatment probability"):
        bootstrap_policy_advantage(
            [0, 1, 0, 1],
            [0, 1, 0, 1],
            [0.1, 0.2, 0.3, 0.4],
            treatment_probability=1.0,
        )
