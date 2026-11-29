
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportions_ztest,
)


def _validate_inputs(outcomes, treatment):
    """Validate outcome and treatment arrays before inference."""
    outcomes = pd.Series(outcomes)
    treatment = pd.Series(treatment)

    if len(outcomes) != len(treatment):
        raise ValueError("Outcomes and treatment must have equal lengths.")

    if outcomes.isna().any() or treatment.isna().any():
        raise ValueError("Outcomes and treatment must not contain missing values.")

    if not treatment.isin([0, 1]).all():
        raise ValueError("Treatment must contain only 0 and 1.")

    if treatment.nunique() != 2:
        raise ValueError("Both treatment groups (0 and 1) must be present.")

    try:
        outcomes = pd.to_numeric(outcomes)
    except (TypeError, ValueError) as exc:
        raise ValueError("Outcomes must be numeric.") from exc

    if not np.isfinite(outcomes.to_numpy(dtype=float)).all():
        raise ValueError("Outcomes must contain only finite numeric values.")

    return outcomes.astype(float), treatment.astype(int)


def calculate_ate(outcomes, treatment):
    """Calculate the difference in mean outcomes: treatment minus control."""
    outcomes, treatment = _validate_inputs(outcomes, treatment)

    treatment_values = outcomes[treatment == 1]
    control_values = outcomes[treatment == 0]

    treatment_mean = treatment_values.mean()
    control_mean = control_values.mean()

    return {
        "treatment_mean": float(treatment_mean),
        "control_mean": float(control_mean),
        "ate": float(treatment_mean - control_mean),
        "treatment_count": int(len(treatment_values)),
        "control_count": int(len(control_values)),
    }


def calculate_binary_inference(outcomes, treatment, alpha=0.05):
    """Estimate a binary-outcome difference with Newcombe CI and z-test."""
    outcomes, treatment = _validate_inputs(outcomes, treatment)

    if not outcomes.isin([0, 1]).all():
        raise ValueError("Binary outcomes must contain only 0 and 1.")

    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    treatment_values = outcomes[treatment == 1]
    control_values = outcomes[treatment == 0]

    treatment_successes = int(treatment_values.sum())
    control_successes = int(control_values.sum())

    treatment_count = len(treatment_values)
    control_count = len(control_values)

    treatment_mean = float(treatment_values.mean())
    control_mean = float(control_values.mean())
    ate = treatment_mean - control_mean

    ci_lower, ci_upper = confint_proportions_2indep(
        treatment_successes,
        treatment_count,
        control_successes,
        control_count,
        method="newcomb",
        compare="diff",
        alpha=alpha,
    )

    z_statistic, p_value = proportions_ztest(
        count=np.array([treatment_successes, control_successes]),
        nobs=np.array([treatment_count, control_count]),
        alternative="two-sided",
    )

    return {
        "treatment_mean": treatment_mean,
        "control_mean": control_mean,
        "ate": float(ate),
        "treatment_count": int(treatment_count),
        "control_count": int(control_count),
        "treatment_successes": treatment_successes,
        "control_successes": control_successes,
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "ci_method": "Newcombe",
        "test_name": "Two-proportion z-test",
        "test_statistic": float(z_statistic),
        "p_value": float(p_value),
    }


def calculate_continuous_inference(outcomes, treatment, alpha=0.05):
    """Estimate a continuous-outcome difference using Welch's t-test."""
    outcomes, treatment = _validate_inputs(outcomes, treatment)

    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    treatment_values = outcomes[treatment == 1].to_numpy(dtype=float)
    control_values = outcomes[treatment == 0].to_numpy(dtype=float)

    treatment_count = len(treatment_values)
    control_count = len(control_values)

    treatment_mean = float(np.mean(treatment_values))
    control_mean = float(np.mean(control_values))
    ate = treatment_mean - control_mean

    treatment_variance = np.var(treatment_values, ddof=1)
    control_variance = np.var(control_values, ddof=1)

    treatment_component = treatment_variance / treatment_count
    control_component = control_variance / control_count

    standard_error = np.sqrt(treatment_component + control_component)

    numerator = (treatment_component + control_component) ** 2
    denominator = (
        treatment_component**2 / (treatment_count - 1)
        + control_component**2 / (control_count - 1)
    )

    degrees_of_freedom = numerator / denominator

    critical_value = stats.t.ppf(1 - alpha / 2, degrees_of_freedom)

    ci_lower = ate - critical_value * standard_error
    ci_upper = ate + critical_value * standard_error

    test_result = stats.ttest_ind(
        treatment_values,
        control_values,
        equal_var=False,
        alternative="two-sided",
    )

    return {
        "treatment_mean": treatment_mean,
        "control_mean": control_mean,
        "ate": float(ate),
        "treatment_count": int(treatment_count),
        "control_count": int(control_count),
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "ci_method": "Welch-Satterthwaite",
        "degrees_of_freedom": float(degrees_of_freedom),
        "test_name": "Welch's t-test",
        "test_statistic": float(test_result.statistic),
        "p_value": float(test_result.pvalue),
    }


def calculate_outcome_inference(outcomes, treatment, alpha=0.05):
    """Choose binary or continuous inference based on observed values."""
    outcomes, treatment = _validate_inputs(outcomes, treatment)

    if outcomes.isin([0, 1]).all():
        return calculate_binary_inference(outcomes, treatment, alpha=alpha)

    return calculate_continuous_inference(outcomes, treatment, alpha=alpha)


def calculate_all_outcomes(outcomes_df, treatment, alpha=0.05):
    """Calculate treatment-effect inference for each outcome column."""
    if not outcomes_df.index.equals(treatment.index):
        raise ValueError("Outcomes and treatment indexes must be aligned.")

    results = {}

    for outcome_name in outcomes_df.columns:
        results[outcome_name] = calculate_outcome_inference(
            outcomes_df[outcome_name],
            treatment,
            alpha=alpha,
        )

    return results


def apply_bonferroni_correction(results, alpha=0.05):
    """
    Apply Bonferroni correction to a collection of outcome p-values.

    Returns a new dictionary and does not modify the original results.
    Adjusted p-values are capped at 1.0.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    if not results:
        raise ValueError("At least one outcome result is required.")

    number_of_tests = len(results)
    adjusted_results = {}

    for outcome_name, outcome_result in results.items():
        if "p_value" not in outcome_result:
            raise ValueError(
                f"Outcome '{outcome_name}' is missing its p_value."
            )

        p_value = outcome_result["p_value"]

        if (
            not isinstance(p_value, (int, float, np.integer, np.floating))
            or not np.isfinite(p_value)
            or not 0 <= p_value <= 1
        ):
            raise ValueError(
                f"Outcome '{outcome_name}' has an invalid p_value."
            )

        adjusted_p_value = min(float(p_value) * number_of_tests, 1.0)

        adjusted_result = outcome_result.copy()
        adjusted_result["raw_p_value"] = float(p_value)
        adjusted_result["adjusted_p_value"] = adjusted_p_value
        adjusted_result["number_of_tests"] = number_of_tests
        adjusted_result["alpha"] = float(alpha)
        adjusted_result["bonferroni_alpha"] = float(alpha / number_of_tests)
        adjusted_result["significant_after_correction"] = (
            adjusted_p_value < alpha
        )

        adjusted_results[outcome_name] = adjusted_result

    return adjusted_results
