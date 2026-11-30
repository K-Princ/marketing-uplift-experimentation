
import numpy as np
import pandas as pd


def _validate_inputs(predicted_uplift, targeting_fractions, n_bootstrap):
    predicted_uplift = np.asarray(predicted_uplift, dtype=float)

    if predicted_uplift.ndim != 1:
        raise ValueError("Predicted uplift must be one-dimensional.")

    if len(predicted_uplift) < 2:
        raise ValueError("At least two predictions are required.")

    if not np.isfinite(predicted_uplift).all():
        raise ValueError("Predicted uplift must contain only finite values.")

    targeting_fractions = np.asarray(
        targeting_fractions,
        dtype=float,
    )

    if targeting_fractions.ndim != 1 or len(targeting_fractions) == 0:
        raise ValueError(
            "Targeting fractions must be a non-empty one-dimensional array."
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
        isinstance(n_bootstrap, bool)
        or not isinstance(n_bootstrap, (int, np.integer))
        or n_bootstrap < 2
    ):
        raise ValueError("n_bootstrap must be an integer of at least 2.")

    return predicted_uplift, targeting_fractions


def _top_k_indices(predicted_uplift, fraction):
    """
    Return the original customer indices in the top predicted-uplift group.

    Stable sorting ensures deterministic handling of tied predictions.
    """
    n_customers = len(predicted_uplift)
    n_selected = max(1, int(np.ceil(n_customers * fraction)))

    ranking = np.argsort(
        -predicted_uplift,
        kind="mergesort",
    )

    return ranking[:n_selected]


def _jaccard_similarity(set_a, set_b):
    """
    Calculate Jaccard similarity between two customer-index sets.
    """
    set_a = set(set_a)
    set_b = set(set_b)

    union = set_a | set_b

    if not union:
        return 1.0

    return len(set_a & set_b) / len(union)


def calculate_ranking_stability(
    predicted_uplift,
    targeting_fractions=(0.10, 0.20, 0.50),
    n_bootstrap=200,
    random_state=42,
):
    """
    Evaluate top-k ranking stability using bootstrap resampling.

    The model's predictions remain fixed. Each bootstrap repetition
    samples customer indices with replacement, ranks the sampled
    customers by their predicted uplift, and identifies the top-k group.

    Bootstrap selections are mapped back to original customer indices.
    Repeated appearances of the same customer count only once.

    Pairwise Jaccard similarity is calculated between bootstrap
    selections and the original full-test-set top-k selection.

    This measures selection stability conditional on the fitted model
    and its predictions. It does not measure model retraining stability.
    """
    if (
        isinstance(random_state, bool)
        or not isinstance(random_state, (int, np.integer))
    ):
        raise ValueError("random_state must be an integer.")

    predicted_uplift, targeting_fractions = _validate_inputs(
        predicted_uplift,
        targeting_fractions,
        n_bootstrap,
    )

    n_customers = len(predicted_uplift)
    rng = np.random.default_rng(random_state)

    results = []

    for fraction in targeting_fractions:
        reference_indices = _top_k_indices(
            predicted_uplift,
            fraction,
        )

        reference_set = set(reference_indices.tolist())

        similarities = np.empty(n_bootstrap, dtype=float)
        selected_counts = np.empty(n_bootstrap, dtype=int)

        for iteration in range(n_bootstrap):
            bootstrap_indices = rng.integers(
                0,
                n_customers,
                size=n_customers,
            )

            bootstrap_predictions = predicted_uplift[bootstrap_indices]

            bootstrap_ranking = np.argsort(
                -bootstrap_predictions,
                kind="mergesort",
            )

            n_selected = max(
                1,
                int(np.ceil(n_customers * fraction)),
            )

            selected_bootstrap_positions = bootstrap_ranking[:n_selected]

            # Map sampled positions back to original customer indices.
            selected_original_indices = bootstrap_indices[
                selected_bootstrap_positions
            ]

            # A customer may appear multiple times in a bootstrap sample.
            # Count that customer only once in the selected set.
            selected_set = set(
                selected_original_indices.tolist()
            )

            similarities[iteration] = _jaccard_similarity(
                reference_set,
                selected_set,
            )

            selected_counts[iteration] = len(selected_set)

        results.append(
            {
                "targeting_fraction": float(fraction),
                "reference_customers_selected": len(reference_set),
                "bootstrap_mean_unique_customers": float(
                    selected_counts.mean()
                ),
                "mean_jaccard_similarity": float(
                    similarities.mean()
                ),
                "std_jaccard_similarity": float(
                    similarities.std(ddof=1)
                ),
                "jaccard_2_5_percentile": float(
                    np.percentile(similarities, 2.5)
                ),
                "jaccard_97_5_percentile": float(
                    np.percentile(similarities, 97.5)
                ),
                "n_bootstrap": n_bootstrap,
            }
        )

    return pd.DataFrame(results)
