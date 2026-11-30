
import numpy as np
import pandas as pd


def _validate_inputs(treatment, outcomes, predicted_uplift):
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
        raise ValueError("Both treatment and control groups must be present.")

    return (
        treatment.astype(int),
        outcomes.astype(int),
        predicted_uplift.astype(float),
    )


def _estimate_incremental_conversions(
    treatment,
    outcomes,
    selected_indices,
    treatment_probability,
):
    """
    Estimate incremental conversions for a selected targeting policy.

    Uses an inverse-propensity-weighted estimator based on the
    randomized treatment assignment probability.
    """
    selected_treatment = treatment[selected_indices]
    selected_outcomes = outcomes[selected_indices]

    weights = (
        selected_treatment * selected_outcomes / treatment_probability
        - (1 - selected_treatment)
        * selected_outcomes
        / (1 - treatment_probability)
    )

    return float(weights.sum())


def evaluate_targeting_policies(
    treatment,
    outcomes,
    predicted_uplift,
    targeting_fractions=None,
    n_simulations=1000,
    random_state=42,
):
    """
    Compare model-based targeting with repeated random targeting.

    The model selects customers with the highest predicted uplift.
    Random targeting selects the same number of customers without
    using their predicted uplift.

    Random-targeting percentiles describe variability across random
    selections. They are not confidence intervals for the true
    population policy value.
    """
    treatment, outcomes, predicted_uplift = _validate_inputs(
        treatment,
        outcomes,
        predicted_uplift,
    )

    if targeting_fractions is None:
        targeting_fractions = np.arange(0.1, 1.01, 0.1)

    targeting_fractions = np.asarray(targeting_fractions, dtype=float)

    if targeting_fractions.ndim != 1 or len(targeting_fractions) == 0:
        raise ValueError("Targeting fractions must be a non-empty 1D array.")

    if (
        not np.isfinite(targeting_fractions).all()
        or (targeting_fractions <= 0).any()
        or (targeting_fractions > 1).any()
    ):
        raise ValueError("Targeting fractions must be greater than 0 and at most 1.")

    if (
        isinstance(n_simulations, bool)
        or not isinstance(n_simulations, (int, np.integer))
        or n_simulations < 1
    ):
        raise ValueError("n_simulations must be a positive integer.")

    treatment_probability = float(treatment.mean())

    if not 0 < treatment_probability < 1:
        raise ValueError("Treatment probability must be between 0 and 1.")

    rng = np.random.default_rng(random_state)
    n_customers = len(treatment)

    # Stable sorting makes tie handling reproducible.
    model_ranking = np.argsort(-predicted_uplift, kind="mergesort")

    results = []

    for fraction in targeting_fractions:
        n_selected = max(1, int(np.ceil(n_customers * fraction)))

        model_selected = model_ranking[:n_selected]

        model_incremental_conversions = _estimate_incremental_conversions(
            treatment,
            outcomes,
            model_selected,
            treatment_probability,
        )

        random_estimates = np.empty(n_simulations, dtype=float)

        for simulation in range(n_simulations):
            random_selected = rng.choice(
                n_customers,
                size=n_selected,
                replace=False,
            )

            random_estimates[simulation] = _estimate_incremental_conversions(
                treatment,
                outcomes,
                random_selected,
                treatment_probability,
            )

        random_mean = float(random_estimates.mean())

        results.append(
            {
                "targeting_fraction": float(fraction),
                "customers_selected": n_selected,
                "model_incremental_conversions": model_incremental_conversions,
                "random_mean_incremental_conversions": random_mean,
                "random_std_incremental_conversions": float(
                    random_estimates.std(ddof=1)
                    if n_simulations > 1
                    else 0.0
                ),
                "random_2_5_percentile": float(
                    np.percentile(random_estimates, 2.5)
                ),
                "random_97_5_percentile": float(
                    np.percentile(random_estimates, 97.5)
                ),
                "model_minus_random_mean": (
                    model_incremental_conversions - random_mean
                ),
            }
        )

    return pd.DataFrame(results)
