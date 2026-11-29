
import numpy as np
import pandas as pd
import pytest

from uplift_marketing.evaluation.uplift_metrics import (
    calculate_uplift_by_decile,
    calculate_uplift_curve,
    calculate_auuc,
    calculate_qini_coefficient,
    evaluate_uplift_model,
)


@pytest.fixture
def evaluation_data():
    treatment = np.array([1, 0] * 50)

    outcomes = np.array(
        [1, 0] * 25 + [0, 0] * 25
    )

    predicted_uplift = np.linspace(
        0.20,
        -0.10,
        100,
    )

    return treatment, outcomes, predicted_uplift


def test_uplift_by_decile_returns_expected_number_of_groups(
    evaluation_data,
):
    treatment, outcomes, uplift = evaluation_data

    result = calculate_uplift_by_decile(
        treatment,
        outcomes,
        uplift,
        n_deciles=10,
    )

    assert len(result) == 10
    assert result["decile"].tolist() == list(range(1, 11))
    assert result["customers"].sum() == 100


def test_first_decile_has_highest_predicted_uplift(
    evaluation_data,
):
    treatment, outcomes, uplift = evaluation_data

    result = calculate_uplift_by_decile(
        treatment,
        outcomes,
        uplift,
        n_deciles=10,
    )

    first_decile = result.iloc[0]
    last_decile = result.iloc[-1]

    assert (
        first_decile["mean_predicted_uplift"]
        > last_decile["mean_predicted_uplift"]
    )


def test_uplift_curve_starts_at_origin_and_is_sorted(
    evaluation_data,
):
    treatment, outcomes, uplift = evaluation_data

    result = calculate_uplift_curve(
        treatment,
        outcomes,
        uplift,
    )

    assert result.iloc[0]["fraction_targeted"] == pytest.approx(0.0)
    assert result.iloc[0]["cumulative_gain"] == pytest.approx(0.0)

    assert result.iloc[-1]["fraction_targeted"] == pytest.approx(1.0)

    assert result["fraction_targeted"].is_monotonic_increasing


def test_uplift_curve_uses_overall_control_conversion_rate():
    treatment = np.array([1, 1, 0, 0])
    outcomes = np.array([1, 0, 0, 1])
    uplift = np.array([0.9, 0.8, 0.7, 0.6])

    result = calculate_uplift_curve(
        treatment,
        outcomes,
        uplift,
    )

    # Overall control conversion rate = 1 / 2 = 0.5.
    # First ranked customer is a treatment conversion.
    # Gain = 1 - (1 * 0.5) = 0.5.
    assert result.iloc[1]["cumulative_gain"] == pytest.approx(0.5)

    # Two treatment customers and one treatment conversion.
    # Gain = 1 - (2 * 0.5) = 0.
    assert result.iloc[2]["cumulative_gain"] == pytest.approx(0.0)


def test_uplift_curve_uses_fixed_control_rate_throughout():
    treatment = np.array([1, 0, 1, 0])
    outcomes = np.array([1, 0, 0, 1])
    uplift = np.array([0.9, 0.8, 0.7, 0.6])

    result = calculate_uplift_curve(
        treatment,
        outcomes,
        uplift,
    )

    overall_control_rate = 0.5

    expected_gain = [
        0.0,
        0.5,
        0.5,
        0.0,
        0.0,
    ]

    assert result["cumulative_gain"].to_numpy() == pytest.approx(
        expected_gain
    )

    assert overall_control_rate == pytest.approx(0.5)


def test_uplift_curve_contains_random_baseline(
    evaluation_data,
):
    treatment, outcomes, uplift = evaluation_data

    result = calculate_uplift_curve(
        treatment,
        outcomes,
        uplift,
    )

    assert "random_gain" in result.columns
    assert result.iloc[0]["random_gain"] == pytest.approx(0.0)

    assert result.iloc[-1]["random_gain"] == pytest.approx(
        result.iloc[-1]["cumulative_gain"]
    )


def test_auuc_is_finite(evaluation_data):
    treatment, outcomes, uplift = evaluation_data

    curve = calculate_uplift_curve(
        treatment,
        outcomes,
        uplift,
    )

    result = calculate_auuc(curve)

    assert np.isfinite(result)


def test_qini_coefficient_is_finite(evaluation_data):
    treatment, outcomes, uplift = evaluation_data

    curve = calculate_uplift_curve(
        treatment,
        outcomes,
        uplift,
    )

    result = calculate_qini_coefficient(curve)

    assert np.isfinite(result)


def test_evaluate_uplift_model_returns_all_metrics(
    evaluation_data,
):
    treatment, outcomes, uplift = evaluation_data

    result = evaluate_uplift_model(
        treatment,
        outcomes,
        uplift,
    )

    assert "decile_results" in result
    assert "uplift_curve" in result
    assert "auuc" in result
    assert "qini_coefficient" in result

    assert len(result["decile_results"]) == 10
    assert np.isfinite(result["auuc"])
    assert np.isfinite(result["qini_coefficient"])


def test_metrics_reject_mismatched_lengths():
    treatment = np.array([1, 0, 1, 0])
    outcomes = np.array([1, 0, 1])
    uplift = np.array([0.2, 0.1, 0.3, 0.0])

    with pytest.raises(ValueError, match="equal lengths"):
        calculate_uplift_curve(
            treatment,
            outcomes,
            uplift,
        )


def test_metrics_reject_invalid_treatment():
    treatment = np.array([1, 0, 2, 0])
    outcomes = np.array([1, 0, 1, 0])
    uplift = np.array([0.2, 0.1, 0.3, 0.0])

    with pytest.raises(ValueError, match="Treatment must contain"):
        calculate_uplift_curve(
            treatment,
            outcomes,
            uplift,
        )


def test_metrics_reject_invalid_outcomes():
    treatment = np.array([1, 0, 1, 0])
    outcomes = np.array([1, 0, 2, 0])
    uplift = np.array([0.2, 0.1, 0.3, 0.0])

    with pytest.raises(ValueError, match="Binary outcomes"):
        calculate_uplift_curve(
            treatment,
            outcomes,
            uplift,
        )


def test_metrics_reject_non_finite_uplift():
    treatment = np.array([1, 0, 1, 0])
    outcomes = np.array([1, 0, 1, 0])
    uplift = np.array([0.2, np.nan, 0.3, 0.0])

    with pytest.raises(ValueError, match="finite numeric"):
        calculate_uplift_curve(
            treatment,
            outcomes,
            uplift,
        )


def test_metrics_reject_missing_treatment_group():
    treatment = np.array([1, 1, 1, 1])
    outcomes = np.array([1, 0, 1, 0])
    uplift = np.array([0.2, 0.1, 0.3, 0.0])

    with pytest.raises(ValueError, match="control customers"):
        calculate_uplift_curve(
            treatment,
            outcomes,
            uplift,
        )


def test_decile_function_rejects_invalid_decile_count(
    evaluation_data,
):
    treatment, outcomes, uplift = evaluation_data

    with pytest.raises(ValueError, match="positive integer"):
        calculate_uplift_by_decile(
            treatment,
            outcomes,
            uplift,
            n_deciles=0,
        )


def test_auuc_rejects_missing_columns():
    curve = pd.DataFrame(
        {
            "fraction_targeted": [0.0, 1.0],
        }
    )

    with pytest.raises(ValueError, match="must contain columns"):
        calculate_auuc(curve)


def test_qini_rejects_missing_columns():
    curve = pd.DataFrame(
        {
            "fraction_targeted": [0.0, 1.0],
            "cumulative_gain": [0.0, 1.0],
        }
    )

    with pytest.raises(ValueError, match="must contain columns"):
        calculate_qini_coefficient(curve)
