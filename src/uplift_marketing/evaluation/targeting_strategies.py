
import numpy as np
import pandas as pd


def _validate_inputs(
    treatment,
    outcomes,
    predicted_uplift,
    predicted_treatment_response,
):
    treatment = np.asarray(treatment)
    outcomes = np.asarray(outcomes)
    predicted_uplift = np.asarray(predicted_uplift, dtype=float)
    predicted_treatment_response = np.asarray(
        predicted_treatment_response,
        dtype=float,
    )

    arrays = [
        treatment,
        outcomes,
        predicted_uplift,
        predicted_treatment_response,
    ]

    if any(array.ndim != 1 for array in arrays):
        raise ValueError("All inputs must be one-dimensional.")

    if len({len(array) for array in arrays}) != 1:
        raise ValueError("All inputs must have the same length.")

    if len(treatment) == 0:
        raise ValueError("Inputs must not be empty.")

    if not np.isin(treatment, [0, 1]).all():
        raise ValueError("Treatment must contain only 0 and 1.")

    if not np.isin(outcomes, [0, 1]).all():
        raise ValueError("Outcomes must contain only 0 and 1.")

    if not np.isfinite(predicted_uplift).all():
        raise ValueError("Predicted uplift must be finite.")

    if not np.isfinite(predicted_treatment_response).all():
        raise ValueError("Treatment-response predictions must be finite.")

    if (
        (predicted_treatment_response < 0).any()
        or (predicted_treatment_response > 1).any()
    ):
        raise ValueError(
            "Treatment-response predictions must be between 0 and 1."
        )

    if len(np.unique(treatment)) != 2:
        raise ValueError("Both treatment and control groups are required.")

    return (
        treatment.astype(int),
        outcomes.astype(int),
        predicted_uplift,
        predicted_treatment_response,
    )


def _estimate_incremental_conversions(
    treatment,
    outcomes,
    selected_indices,
    treatment_probability,
):
    selected_treatment = treatment[selected_indices]
    selected_outcomes = outcomes[selected_indices]

    contributions = (
        selected_treatment * selected_outcomes / treatment_probability
        - (1 - selected_treatment)
        * selected_outcomes
        / (1 - treatment_probability)
    )

    return float(contributions.sum())


def evaluate_targeting_strategies(
    treatment,
    outcomes,
    predicted_uplift,
    predicted_treatment_response,
    targeting_fractions=None,
    n_simulations=1000,
    random_state=42,
):
    """
    Compare uplift and treatment-response targeting against
    the same repeated random selections.

    The random benchmark is shared across strategies at each
    targeting fraction, enabling paired comparisons.

    IPW estimates use the observed treatment-assignment rate.

    Random-selection percentiles describe variability across
    random selections, not confidence intervals for true policy value.
    """
    (
        treatment,
        outcomes,
        predicted_uplift,
        predicted_treatment_response,
    ) = _validate_inputs(
        treatment,
        outcomes,
        predicted_uplift,
        predicted_treatment_response,
    )

    if targeting_fractions is None:
        targeting_fractions = [0.1, 0.2, 0.3, 0.5]

    targeting_fractions = np.asarray(
        targeting_fractions,
        dtype=float,
    )

    if (
        targeting_fractions.ndim != 1
        or len(targeting_fractions) == 0
    ):
        raise ValueError(
            "Targeting fractions must be a non-empty 1D array."
        )

    if (
        not np.isfinite(targeting_fractions).all()
        or (targeting_fractions <= 0).any()
        or (targeting_fractions > 1).any()
    ):
        raise ValueError(
            "Targeting fractions must be greater than 0 and at most 1."
        )

    if (
        isinstance(n_simulations, bool)
        or not isinstance(n_simulations, (int, np.integer))
        or n_simulations < 1
    ):
        raise ValueError("n_simulations must be a positive integer.")

    treatment_probability = float(treatment.mean())

    if not 0 < treatment_probability < 1:
        raise ValueError(
            "Treatment probability must be between 0 and 1."
        )

    n_customers = len(treatment)
    rng = np.random.default_rng(random_state)

    strategies = [
        ("uplift", predicted_uplift),
        ("treatment_response", predicted_treatment_response),
    ]

    results = []

    for fraction in targeting_fractions:
        n_selected = max(1, int(np.ceil(n_customers * fraction)))

        # Generate random selections once and share them
        # across both strategies for a paired comparison.
        random_estimates = np.empty(n_simulations, dtype=float)

        for simulation in range(n_simulations):
            random_indices = rng.choice(
                n_customers,
                size=n_selected,
                replace=False,
            )

            random_estimates[simulation] = (
                _estimate_incremental_conversions(
                    treatment,
                    outcomes,
                    random_indices,
                    treatment_probability,
                )
            )

        random_mean = float(random_estimates.mean())
        random_std = float(
            random_estimates.std(ddof=1)
            if n_simulations > 1
            else 0.0
        )

        random_lower = float(np.percentile(random_estimates, 2.5))
        random_upper = float(np.percentile(random_estimates, 97.5))

        for strategy_name, ranking_scores in strategies:
            # Stable sorting makes tie handling reproducible.
            ranking = np.argsort(-ranking_scores, kind="mergesort")
            selected_indices = ranking[:n_selected]

            strategy_estimate = _estimate_incremental_conversions(
                treatment,
                outcomes,
                selected_indices,
                treatment_probability,
            )

            results.append(
                {
                    "strategy": strategy_name,
                    "targeting_fraction": float(fraction),
                    "customers_selected": n_selected,
                    "estimated_incremental_conversions": strategy_estimate,
                    "random_mean_incremental_conversions": random_mean,
                    "random_std_incremental_conversions": random_std,
                    "random_2_5_percentile": random_lower,
                    "random_97_5_percentile": random_upper,
                    "advantage_vs_random": strategy_estimate - random_mean,
                }
            )

    return pd.DataFrame(results)
