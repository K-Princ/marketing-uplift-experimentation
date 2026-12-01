
import numpy as np
import pandas as pd


def bootstrap_training_indices(
    treatment,
    outcomes,
    random_state=42,
):
    """
    Generate a bootstrap training sample within each treatment/outcome
    stratum.

    Each stratum is resampled with replacement while preserving its
    original sample size.

    Returns positional indices into the original training dataset.
    """
    treatment = np.asarray(treatment)
    outcomes = np.asarray(outcomes)

    if treatment.ndim != 1 or outcomes.ndim != 1:
        raise ValueError("Treatment and outcomes must be one-dimensional.")

    if len(treatment) != len(outcomes):
        raise ValueError("Treatment and outcomes must have equal lengths.")

    if len(treatment) == 0:
        raise ValueError("Training data must not be empty.")

    if not np.isin(treatment, [0, 1]).all():
        raise ValueError("Treatment must contain only 0 and 1.")

    if not np.isin(outcomes, [0, 1]).all():
        raise ValueError("Outcomes must contain only 0 and 1.")

    if (
        isinstance(random_state, bool)
        or not isinstance(random_state, (int, np.integer))
    ):
        raise ValueError("random_state must be an integer.")

    rng = np.random.default_rng(random_state)
    sampled_indices = []

    for treatment_value in [0, 1]:
        for outcome_value in [0, 1]:
            stratum_indices = np.flatnonzero(
                (treatment == treatment_value)
                & (outcomes == outcome_value)
            )

            if len(stratum_indices) == 0:
                raise ValueError(
                    "Every treatment/outcome stratum must contain "
                    "at least one observation."
                )

            sampled_stratum = rng.choice(
                stratum_indices,
                size=len(stratum_indices),
                replace=True,
            )

            sampled_indices.append(sampled_stratum)

    result = np.concatenate(sampled_indices)

    rng.shuffle(result)

    return result


def calculate_selection_overlap(
    predictions_by_model,
    targeting_fractions=(0.10, 0.20, 0.50),
):
    """
    Calculate pairwise Jaccard overlap between model selections.

    All prediction arrays must refer to the same evaluation cohort
    in the same row order.
    """
    if not isinstance(predictions_by_model, dict):
        raise ValueError("predictions_by_model must be a dictionary.")

    if len(predictions_by_model) < 2:
        raise ValueError("At least two models are required.")

    predictions = {}

    expected_length = None

    for model_name, values in predictions_by_model.items():
        values = np.asarray(values, dtype=float)

        if values.ndim != 1:
            raise ValueError("Each prediction array must be one-dimensional.")

        if len(values) == 0:
            raise ValueError("Prediction arrays must not be empty.")

        if not np.isfinite(values).all():
            raise ValueError("Predictions must contain finite values.")

        if expected_length is None:
            expected_length = len(values)
        elif len(values) != expected_length:
            raise ValueError(
                "All prediction arrays must have equal lengths."
            )

        predictions[model_name] = values

    fractions = np.asarray(targeting_fractions, dtype=float)

    if fractions.ndim != 1 or len(fractions) == 0:
        raise ValueError("Targeting fractions must be a non-empty 1D array.")

    if (
        not np.isfinite(fractions).all()
        or (fractions <= 0).any()
        or (fractions > 1).any()
    ):
        raise ValueError(
            "Targeting fractions must be greater than 0 and at most 1."
        )

    model_names = list(predictions)
    results = []

    for fraction in fractions:
        selected_sets = {}

        for model_name, values in predictions.items():
            n_selected = max(
                1,
                int(np.ceil(len(values) * fraction)),
            )

            ranking = np.argsort(
                -values,
                kind="mergesort",
            )

            selected_sets[model_name] = set(
                ranking[:n_selected].tolist()
            )

        pairwise_scores = []

        for first_index in range(len(model_names)):
            for second_index in range(
                first_index + 1,
                len(model_names),
            ):
                first_name = model_names[first_index]
                second_name = model_names[second_index]

                first_set = selected_sets[first_name]
                second_set = selected_sets[second_name]

                union = first_set | second_set

                similarity = (
                    len(first_set & second_set) / len(union)
                    if union
                    else 1.0
                )

                pairwise_scores.append(similarity)

                results.append(
                    {
                        "targeting_fraction": float(fraction),
                        "model_a": first_name,
                        "model_b": second_name,
                        "jaccard_similarity": float(similarity),
                        "overlap_customers": len(
                            first_set & second_set
                        ),
                    }
                )

    return pd.DataFrame(results)
