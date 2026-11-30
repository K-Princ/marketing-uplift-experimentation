
import numpy as np
import pandas as pd


def _validate_bootstrap_inputs(
    treatment,
    outcomes,
    predicted_uplift,
    targeting_fraction,
    n_bootstrap,
    treatment_probability,
):
    treatment = np.asarray(treatment)
    outcomes = np.asarray(outcomes)
    predicted_uplift = np.asarray(predicted_uplift)

    if not (
        treatment.ndim == outcomes.ndim == predicted_uplift.ndim == 1
    ):
        raise ValueError("All inputs must be one-dimensional.")

    if not (
        len(treatment) == len(outcomes) == len(predicted_uplift)
    ):
        raise ValueError("All inputs must have the same length.")

    if len(treatment) == 0:
        raise ValueError("Inputs must not be empty.")

    if not np.isin(treatment, [0, 1]).all():
        raise ValueError("Treatment must contain only 0 and 1.")

    if not np.isin(outcomes, [0, 1]).all():
        raise ValueError("Outcomes must contain only 0 and 1.")

    if not np.isfinite(predicted_uplift).all():
        raise ValueError("Predicted uplift must contain finite values.")

    if len(np.unique(treatment)) != 2:
        raise ValueError("Both treatment and control groups are required.")

    if (
        not np.isfinite(targeting_fraction)
        or not 0 < targeting_fraction <= 1
    ):
        raise ValueError(
            "Targeting fraction must be greater than 0 and at most 1."
        )

    if (
        isinstance(n_bootstrap, bool)
        or not isinstance(n_bootstrap, (int, np.integer))
        or n_bootstrap < 2
    ):
        raise ValueError("n_bootstrap must be an integer of at least 2.")

    if (
        not np.isfinite(treatment_probability)
        or not 0 < treatment_probability < 1
    ):
        raise ValueError(
            "Treatment probability must be between 0 and 1."
        )

    return (
        treatment.astype(int),
        outcomes.astype(int),
        predicted_uplift.astype(float),
    )


def _calculate_incremental_conversions(
    treatment,
    outcomes,
    treatment_probability,
):
    """
    Estimate incremental conversions for all supplied customers
    using inverse-propensity weighting.
    """
    contributions = (
        treatment * outcomes / treatment_probability
        - (1 - treatment)
        * outcomes
        / (1 - treatment_probability)
    )

    return float(contributions.sum())


def bootstrap_policy_advantage(
    treatment,
    outcomes,
    predicted_uplift,
    targeting_fraction=0.50,
    n_bootstrap=2000,
    treatment_probability=0.50,
    confidence_level=0.95,
    random_state=42,
):
    """
    Bootstrap the advantage of model-based targeting over
    the expected value of random targeting.

    The fitted model and its predictions remain fixed.

    Each bootstrap sample resamples test customers with replacement.
    Customers are ranked by their fixed predicted uplift within
    each resampled dataset.

    Random-targeting expected value is calculated as the selected
    fraction multiplied by the estimated incremental conversions
    for the entire bootstrap sample.

    The confidence interval is conditional on the fitted model,
    its predictions, and the assumed treatment probability.
    """
    if (
        not np.isfinite(confidence_level)
        or not 0 < confidence_level < 1
    ):
        raise ValueError(
            "Confidence level must be between 0 and 1."
        )

    if (
        isinstance(random_state, bool)
        or not isinstance(random_state, (int, np.integer))
    ):
        raise ValueError("random_state must be an integer.")

    (
        treatment,
        outcomes,
        predicted_uplift,
    ) = _validate_bootstrap_inputs(
        treatment,
        outcomes,
        predicted_uplift,
        targeting_fraction,
        n_bootstrap,
        treatment_probability,
    )

    n_customers = len(treatment)
    n_selected = max(
        1,
        int(np.ceil(n_customers * targeting_fraction)),
    )

    actual_fraction = n_selected / n_customers

    # Original-sample point estimate.
    model_order = np.argsort(
        -predicted_uplift,
        kind="mergesort",
    )

    original_selected = model_order[:n_selected]

    model_value = _calculate_incremental_conversions(
        treatment[original_selected],
        outcomes[original_selected],
        treatment_probability,
    )

    overall_value = _calculate_incremental_conversions(
        treatment,
        outcomes,
        treatment_probability,
    )

    random_expected_value = actual_fraction * overall_value

    point_estimate = model_value - random_expected_value

    # Bootstrap resampling.
    rng = np.random.default_rng(random_state)

    bootstrap_advantages = np.empty(n_bootstrap)

    for iteration in range(n_bootstrap):
        sample_indices = rng.integers(
            0,
            n_customers,
            size=n_customers,
        )

        bootstrap_treatment = treatment[sample_indices]
        bootstrap_outcomes = outcomes[sample_indices]
        bootstrap_uplift = predicted_uplift[sample_indices]

        bootstrap_order = np.argsort(
            -bootstrap_uplift,
            kind="mergesort",
        )

        selected_indices = bootstrap_order[:n_selected]

        bootstrap_model_value = _calculate_incremental_conversions(
            bootstrap_treatment[selected_indices],
            bootstrap_outcomes[selected_indices],
            treatment_probability,
        )

        bootstrap_overall_value = _calculate_incremental_conversions(
            bootstrap_treatment,
            bootstrap_outcomes,
            treatment_probability,
        )

        bootstrap_random_value = (
            actual_fraction * bootstrap_overall_value
        )

        bootstrap_advantages[iteration] = (
            bootstrap_model_value - bootstrap_random_value
        )

    alpha = 1 - confidence_level

    ci_lower = float(
        np.quantile(
            bootstrap_advantages,
            alpha / 2,
        )
    )

    ci_upper = float(
        np.quantile(
            bootstrap_advantages,
            1 - alpha / 2,
        )
    )

    return {
        "targeting_fraction": actual_fraction,
        "customers_selected": n_selected,
        "model_incremental_conversions": model_value,
        "random_expected_incremental_conversions": (
            random_expected_value
        ),
        "model_advantage": point_estimate,
        "bootstrap_mean_advantage": float(
            bootstrap_advantages.mean()
        ),
        "bootstrap_standard_error": float(
            bootstrap_advantages.std(ddof=1)
        ),
        "confidence_level": confidence_level,
        "confidence_interval_lower": ci_lower,
        "confidence_interval_upper": ci_upper,
        "bootstrap_probability_positive": float(
            np.mean(bootstrap_advantages > 0)
        ),
        "n_bootstrap": n_bootstrap,
        "treatment_probability": treatment_probability,
    }
