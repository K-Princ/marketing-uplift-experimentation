
import numpy as np
import pandas as pd
import pytest

from uplift_marketing.evaluation.baseline import (
    calculate_ate,
    calculate_binary_inference,
    calculate_continuous_inference,
    calculate_outcome_inference,
    calculate_all_outcomes,
    apply_bonferroni_correction,
)


def test_calculate_ate():
    outcomes = pd.Series([1, 0, 1, 0])
    treatment = pd.Series([1, 1, 0, 0])

    result = calculate_ate(outcomes, treatment)

    assert result["treatment_mean"] == pytest.approx(0.5)
    assert result["control_mean"] == pytest.approx(0.5)
    assert result["ate"] == pytest.approx(0.0)
    assert result["treatment_count"] == 2
    assert result["control_count"] == 2


def test_calculate_ate_rejects_missing_group():
    outcomes = pd.Series([1, 0, 1])
    treatment = pd.Series([1, 1, 1])

    with pytest.raises(ValueError, match="Both treatment groups"):
        calculate_ate(outcomes, treatment)


def test_calculate_ate_rejects_invalid_treatment():
    outcomes = pd.Series([1, 0, 1, 0])
    treatment = pd.Series([0, 1, 2, 0])

    with pytest.raises(ValueError, match="only 0 and 1"):
        calculate_ate(outcomes, treatment)


def test_calculate_ate_rejects_missing_values():
    outcomes = pd.Series([1.0, np.nan, 0.0, 1.0])
    treatment = pd.Series([1, 1, 0, 0])

    with pytest.raises(ValueError, match="missing values"):
        calculate_ate(outcomes, treatment)


def test_binary_inference_returns_expected_results():
    outcomes = pd.Series([1, 1, 0, 0, 1, 0, 0, 0])
    treatment = pd.Series([1, 1, 1, 1, 0, 0, 0, 0])

    result = calculate_binary_inference(outcomes, treatment)

    assert result["treatment_mean"] == pytest.approx(0.5)
    assert result["control_mean"] == pytest.approx(0.25)
    assert result["ate"] == pytest.approx(0.25)
    assert result["ci_lower"] < result["ate"] < result["ci_upper"]
    assert result["ci_method"] == "Newcombe"
    assert result["test_name"] == "Two-proportion z-test"
    assert 0 <= result["p_value"] <= 1


def test_binary_inference_rejects_non_binary_outcomes():
    outcomes = pd.Series([0, 1, 2, 0])
    treatment = pd.Series([1, 1, 0, 0])

    with pytest.raises(ValueError, match="only 0 and 1"):
        calculate_binary_inference(outcomes, treatment)


def test_continuous_inference_returns_expected_results():
    outcomes = pd.Series([5.0, 7.0, 6.0, 8.0, 2.0, 3.0, 4.0, 3.0])
    treatment = pd.Series([1, 1, 1, 1, 0, 0, 0, 0])

    result = calculate_continuous_inference(outcomes, treatment)

    assert result["treatment_mean"] == pytest.approx(6.5)
    assert result["control_mean"] == pytest.approx(3.0)
    assert result["ate"] == pytest.approx(3.5)
    assert result["ci_lower"] < result["ate"] < result["ci_upper"]
    assert result["ci_method"] == "Welch-Satterthwaite"
    assert result["test_name"] == "Welch's t-test"
    assert 0 <= result["p_value"] <= 1


def test_calculate_outcome_inference_selects_correct_method():
    treatment = pd.Series([1, 1, 0, 0])

    binary_outcomes = pd.Series([1, 0, 1, 0])
    continuous_outcomes = pd.Series([2.5, 3.5, 1.0, 2.0])

    binary_result = calculate_outcome_inference(
        binary_outcomes, treatment
    )
    continuous_result = calculate_outcome_inference(
        continuous_outcomes, treatment
    )

    assert binary_result["test_name"] == "Two-proportion z-test"
    assert continuous_result["test_name"] == "Welch's t-test"


def test_calculate_all_outcomes():
    outcomes = pd.DataFrame(
        {
            "conversion": [1, 0, 1, 0, 0, 0],
            "spend": [10.0, 0.0, 15.0, 0.0, 0.0, 0.0],
        }
    )
    treatment = pd.Series([1, 1, 1, 0, 0, 0])

    results = calculate_all_outcomes(outcomes, treatment)

    assert "conversion" in results
    assert "spend" in results
    assert results["conversion"]["test_name"] == "Two-proportion z-test"
    assert results["spend"]["test_name"] == "Welch's t-test"


def test_calculate_all_outcomes_rejects_misaligned_indexes():
    outcomes = pd.DataFrame(
        {"conversion": [1, 0, 1, 0]},
        index=[0, 1, 2, 3],
    )
    treatment = pd.Series([1, 1, 0, 0], index=[1, 2, 3, 4])

    with pytest.raises(ValueError, match="indexes must be aligned"):
        calculate_all_outcomes(outcomes, treatment)


def test_bonferroni_correction_adjusts_p_values():
    results = {
        "outcome_a": {"p_value": 0.001},
        "outcome_b": {"p_value": 0.020},
        "outcome_c": {"p_value": 0.500},
    }

    corrected = apply_bonferroni_correction(results, alpha=0.05)

    assert corrected["outcome_a"]["adjusted_p_value"] == pytest.approx(0.003)
    assert corrected["outcome_b"]["adjusted_p_value"] == pytest.approx(0.060)
    assert corrected["outcome_c"]["adjusted_p_value"] == pytest.approx(1.0)

    assert corrected["outcome_a"]["significant_after_correction"] is True
    assert corrected["outcome_b"]["significant_after_correction"] is False
    assert corrected["outcome_c"]["significant_after_correction"] is False


def test_bonferroni_correction_does_not_modify_original_results():
    results = {
        "conversion": {"p_value": 0.001},
        "visit": {"p_value": 0.002},
    }

    apply_bonferroni_correction(results)

    assert "adjusted_p_value" not in results["conversion"]
    assert "raw_p_value" not in results["conversion"]


def test_bonferroni_correction_rejects_invalid_alpha():
    results = {"conversion": {"p_value": 0.01}}

    with pytest.raises(ValueError, match="alpha must be between 0 and 1"):
        apply_bonferroni_correction(results, alpha=1.0)


def test_bonferroni_correction_rejects_empty_results():
    with pytest.raises(ValueError, match="At least one outcome"):
        apply_bonferroni_correction({})


def test_bonferroni_correction_rejects_invalid_p_values():
    results = {"conversion": {"p_value": 1.5}}

    with pytest.raises(ValueError, match="invalid p_value"):
        apply_bonferroni_correction(results)


def test_bonferroni_correction_rejects_missing_p_value():
    results = {"conversion": {"ate": 0.01}}

    with pytest.raises(ValueError, match="missing its p_value"):
        apply_bonferroni_correction(results)
