
import numpy as np
import pytest

from uplift_marketing.evaluation.targeting_strategies import (
    evaluate_targeting_strategies,
)


@pytest.fixture
def sample_data():
    treatment = np.array([0, 1] * 50)
    outcomes = np.array(
        [0, 1, 0, 0, 0, 1, 0, 0, 1, 0] * 10
    )

    predicted_uplift = np.linspace(-0.02, 0.08, 100)
    predicted_treatment_response = np.linspace(0.01, 0.20, 100)

    return (
        treatment,
        outcomes,
        predicted_uplift,
        predicted_treatment_response,
    )


def test_returns_both_strategies(sample_data):
    results = evaluate_targeting_strategies(
        *sample_data,
        targeting_fractions=[0.1, 0.2],
        n_simulations=10,
    )

    assert set(results["strategy"]) == {
        "uplift",
        "treatment_response",
    }


def test_returns_expected_number_of_rows(sample_data):
    results = evaluate_targeting_strategies(
        *sample_data,
        targeting_fractions=[0.1, 0.2, 0.5],
        n_simulations=10,
    )

    assert len(results) == 6


def test_selected_customer_counts(sample_data):
    results = evaluate_targeting_strategies(
        *sample_data,
        targeting_fractions=[0.1, 0.2, 0.5],
        n_simulations=10,
    )

    assert set(results["customers_selected"]) == {10, 20, 50}


def test_results_contain_required_columns(sample_data):
    results = evaluate_targeting_strategies(
        *sample_data,
        targeting_fractions=[0.2],
        n_simulations=10,
    )

    required_columns = {
        "strategy",
        "targeting_fraction",
        "customers_selected",
        "estimated_incremental_conversions",
        "random_mean_incremental_conversions",
        "random_std_incremental_conversions",
        "random_2_5_percentile",
        "random_97_5_percentile",
        "advantage_vs_random",
    }

    assert required_columns.issubset(results.columns)


def test_results_are_finite(sample_data):
    results = evaluate_targeting_strategies(
        *sample_data,
        targeting_fractions=[0.1, 0.2],
        n_simulations=10,
    )

    numeric_results = results.select_dtypes(include="number")

    assert np.isfinite(numeric_results.to_numpy()).all()


def test_same_seed_produces_reproducible_results(sample_data):
    first = evaluate_targeting_strategies(
        *sample_data,
        targeting_fractions=[0.1, 0.2],
        n_simulations=20,
        random_state=42,
    )

    second = evaluate_targeting_strategies(
        *sample_data,
        targeting_fractions=[0.1, 0.2],
        n_simulations=20,
        random_state=42,
    )

    assert first.equals(second)


def test_invalid_treatment_is_rejected(sample_data):
    treatment, outcomes, uplift, response = sample_data
    treatment[0] = 2

    with pytest.raises(ValueError, match="Treatment"):
        evaluate_targeting_strategies(
            treatment,
            outcomes,
            uplift,
            response,
            n_simulations=10,
        )


def test_invalid_outcome_is_rejected(sample_data):
    treatment, outcomes, uplift, response = sample_data
    outcomes[0] = 3

    with pytest.raises(ValueError, match="Outcomes"):
        evaluate_targeting_strategies(
            treatment,
            outcomes,
            uplift,
            response,
            n_simulations=10,
        )


def test_invalid_response_probability_is_rejected(sample_data):
    treatment, outcomes, uplift, response = sample_data
    response[0] = 1.5

    with pytest.raises(ValueError, match="between 0 and 1"):
        evaluate_targeting_strategies(
            treatment,
            outcomes,
            uplift,
            response,
            n_simulations=10,
        )


def test_non_finite_uplift_is_rejected(sample_data):
    treatment, outcomes, uplift, response = sample_data
    uplift[0] = np.nan

    with pytest.raises(ValueError, match="finite"):
        evaluate_targeting_strategies(
            treatment,
            outcomes,
            uplift,
            response,
            n_simulations=10,
        )


def test_invalid_targeting_fraction_is_rejected(sample_data):
    with pytest.raises(ValueError, match="Targeting fractions"):
        evaluate_targeting_strategies(
            *sample_data,
            targeting_fractions=[0.1, 1.5],
            n_simulations=10,
        )


def test_invalid_simulation_count_is_rejected(sample_data):
    with pytest.raises(ValueError, match="positive integer"):
        evaluate_targeting_strategies(
            *sample_data,
            n_simulations=0,
        )


def test_both_experimental_groups_are_required(sample_data):
    treatment, outcomes, uplift, response = sample_data
    treatment[:] = 1

    with pytest.raises(ValueError, match="Both treatment and control"):
        evaluate_targeting_strategies(
            treatment,
            outcomes,
            uplift,
            response,
            n_simulations=10,
        )
