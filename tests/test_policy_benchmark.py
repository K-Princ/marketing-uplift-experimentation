
import numpy as np
import pytest

from uplift_marketing.evaluation.policy_benchmark import (
    evaluate_targeting_policies,
)


def test_returns_expected_columns():
    treatment = np.array([0, 1] * 50)
    outcomes = np.array([0, 1, 0, 0] * 25)
    uplift = np.linspace(-0.1, 0.1, 100)

    result = evaluate_targeting_policies(
        treatment,
        outcomes,
        uplift,
        targeting_fractions=[0.2, 0.5],
        n_simulations=20,
    )

    expected_columns = {
        "targeting_fraction",
        "customers_selected",
        "model_incremental_conversions",
        "random_mean_incremental_conversions",
        "random_std_incremental_conversions",
        "random_2_5_percentile",
        "random_97_5_percentile",
        "model_minus_random_mean",
    }

    assert expected_columns.issubset(result.columns)
    assert len(result) == 2


def test_selected_customer_count():
    treatment = np.array([0, 1] * 50)
    outcomes = np.array([0, 1] * 50)
    uplift = np.linspace(0, 1, 100)

    result = evaluate_targeting_policies(
        treatment,
        outcomes,
        uplift,
        targeting_fractions=[0.1, 0.5, 1.0],
        n_simulations=10,
    )

    assert result["customers_selected"].tolist() == [10, 50, 100]


def test_model_selects_highest_predicted_uplift():
    treatment = np.array([0, 1, 0, 1])
    outcomes = np.array([0, 1, 0, 1])
    uplift = np.array([0.1, 0.9, 0.2, 0.8])

    result = evaluate_targeting_policies(
        treatment,
        outcomes,
        uplift,
        targeting_fractions=[0.5],
        n_simulations=10,
    )

    # The top two uplift scores belong to indices 1 and 3.
    # Both are treated and both converted.
    # With treatment probability 0.5, each contributes 1 / 0.5 = 2.
    assert result.loc[0, "model_incremental_conversions"] == pytest.approx(4.0)


def test_random_benchmark_is_reproducible():
    treatment = np.array([0, 1] * 50)
    outcomes = np.array([0, 1, 0, 0] * 25)
    uplift = np.linspace(-0.1, 0.1, 100)

    first = evaluate_targeting_policies(
        treatment,
        outcomes,
        uplift,
        targeting_fractions=[0.2, 0.5],
        n_simulations=30,
        random_state=42,
    )

    second = evaluate_targeting_policies(
        treatment,
        outcomes,
        uplift,
        targeting_fractions=[0.2, 0.5],
        n_simulations=30,
        random_state=42,
    )

    assert first.equals(second)


def test_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        evaluate_targeting_policies(
            [0, 1],
            [0, 1, 0],
            [0.1, 0.2],
        )


def test_rejects_non_binary_treatment():
    with pytest.raises(ValueError, match="Treatment"):
        evaluate_targeting_policies(
            [0, 1, 2, 0],
            [0, 1, 0, 1],
            [0.1, 0.2, 0.3, 0.4],
        )


def test_rejects_non_binary_outcomes():
    with pytest.raises(ValueError, match="Outcomes"):
        evaluate_targeting_policies(
            [0, 1, 0, 1],
            [0, 1, 2, 0],
            [0.1, 0.2, 0.3, 0.4],
        )


def test_rejects_non_finite_predictions():
    with pytest.raises(ValueError, match="finite"):
        evaluate_targeting_policies(
            [0, 1, 0, 1],
            [0, 1, 0, 1],
            [0.1, np.nan, 0.3, 0.4],
        )


def test_rejects_invalid_targeting_fraction():
    with pytest.raises(ValueError, match="Targeting fractions"):
        evaluate_targeting_policies(
            [0, 1, 0, 1],
            [0, 1, 0, 1],
            [0.1, 0.2, 0.3, 0.4],
            targeting_fractions=[0, 1.1],
        )


def test_rejects_invalid_simulation_count():
    with pytest.raises(ValueError, match="n_simulations"):
        evaluate_targeting_policies(
            [0, 1, 0, 1],
            [0, 1, 0, 1],
            [0.1, 0.2, 0.3, 0.4],
            n_simulations=0,
        )
