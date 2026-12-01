
import numpy as np
import pandas as pd
import pytest

from uplift_marketing.evaluation.training_stability import (
    bootstrap_training_indices,
    calculate_selection_overlap,
)


def test_bootstrap_indices_preserve_sample_size():
    treatment = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    outcomes = np.array([0, 0, 1, 1, 0, 0, 1, 1])

    indices = bootstrap_training_indices(
        treatment,
        outcomes,
        random_state=42,
    )

    assert len(indices) == len(treatment)


def test_bootstrap_indices_are_valid_positions():
    treatment = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    outcomes = np.array([0, 0, 1, 1, 0, 0, 1, 1])

    indices = bootstrap_training_indices(
        treatment,
        outcomes,
        random_state=42,
    )

    assert indices.min() >= 0
    assert indices.max() < len(treatment)


def test_bootstrap_preserves_each_stratum_count():
    treatment = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    outcomes = np.array([0, 0, 1, 1, 0, 0, 1, 1])

    indices = bootstrap_training_indices(
        treatment,
        outcomes,
        random_state=42,
    )

    sampled_treatment = treatment[indices]
    sampled_outcomes = outcomes[indices]

    for treatment_value in [0, 1]:
        for outcome_value in [0, 1]:
            original_count = np.sum(
                (treatment == treatment_value)
                & (outcomes == outcome_value)
            )

            sampled_count = np.sum(
                (sampled_treatment == treatment_value)
                & (sampled_outcomes == outcome_value)
            )

            assert sampled_count == original_count


def test_bootstrap_is_reproducible():
    treatment = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    outcomes = np.array([0, 0, 1, 1, 0, 0, 1, 1])

    first = bootstrap_training_indices(
        treatment,
        outcomes,
        random_state=42,
    )

    second = bootstrap_training_indices(
        treatment,
        outcomes,
        random_state=42,
    )

    assert np.array_equal(first, second)


def test_bootstrap_uses_replacement():
    treatment = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    outcomes = np.array([0, 0, 1, 1, 0, 0, 1, 1])

    duplicate_observed = False

    for seed in range(100):
        indices = bootstrap_training_indices(
            treatment,
            outcomes,
            random_state=seed,
        )

        if len(np.unique(indices)) < len(indices):
            duplicate_observed = True
            break

    assert duplicate_observed


def test_bootstrap_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="equal lengths"):
        bootstrap_training_indices(
            [0, 1],
            [0, 1, 0],
        )


def test_bootstrap_rejects_non_binary_treatment():
    with pytest.raises(ValueError, match="Treatment"):
        bootstrap_training_indices(
            [0, 1, 2, 0],
            [0, 1, 0, 1],
        )


def test_bootstrap_rejects_non_binary_outcomes():
    with pytest.raises(ValueError, match="Outcomes"):
        bootstrap_training_indices(
            [0, 1, 0, 1],
            [0, 1, 2, 0],
        )


def test_bootstrap_rejects_missing_stratum():
    with pytest.raises(ValueError, match="Every treatment/outcome stratum"):
        bootstrap_training_indices(
            [0, 0, 1, 1],
            [0, 0, 0, 1],
        )


def test_bootstrap_rejects_invalid_random_state():
    with pytest.raises(ValueError, match="random_state"):
        bootstrap_training_indices(
            [0, 0, 1, 1],
            [0, 1, 0, 1],
            random_state=1.5,
        )


def test_selection_overlap_returns_dataframe():
    predictions = {
        "model_a": np.array([0.9, 0.8, 0.7, 0.1]),
        "model_b": np.array([0.8, 0.9, 0.6, 0.2]),
    }

    result = calculate_selection_overlap(
        predictions,
        targeting_fractions=[0.5],
    )

    assert isinstance(result, pd.DataFrame)


def test_identical_models_have_perfect_overlap():
    values = np.array([0.9, 0.8, 0.7, 0.1])

    result = calculate_selection_overlap(
        {
            "model_a": values,
            "model_b": values.copy(),
        },
        targeting_fractions=[0.5],
    )

    assert result.loc[0, "jaccard_similarity"] == pytest.approx(1.0)


def test_disjoint_top_groups_have_zero_overlap():
    result = calculate_selection_overlap(
        {
            "model_a": np.array([0.9, 0.8, 0.1, 0.0]),
            "model_b": np.array([0.0, 0.1, 0.8, 0.9]),
        },
        targeting_fractions=[0.5],
    )

    assert result.loc[0, "jaccard_similarity"] == pytest.approx(0.0)


def test_selection_overlap_returns_all_model_pairs():
    predictions = {
        "model_a": np.array([0.9, 0.8, 0.7, 0.1]),
        "model_b": np.array([0.8, 0.9, 0.6, 0.2]),
        "model_c": np.array([0.7, 0.6, 0.9, 0.1]),
    }

    result = calculate_selection_overlap(
        predictions,
        targeting_fractions=[0.5],
    )

    assert len(result) == 3


def test_selection_overlap_rejects_different_lengths():
    with pytest.raises(ValueError, match="equal lengths"):
        calculate_selection_overlap(
            {
                "model_a": [0.9, 0.8],
                "model_b": [0.9, 0.8, 0.7],
            }
        )


def test_selection_overlap_rejects_non_finite_predictions():
    with pytest.raises(ValueError, match="finite"):
        calculate_selection_overlap(
            {
                "model_a": [0.9, np.nan],
                "model_b": [0.8, 0.7],
            }
        )


def test_selection_overlap_rejects_invalid_fraction():
    with pytest.raises(ValueError, match="Targeting fractions"):
        calculate_selection_overlap(
            {
                "model_a": [0.9, 0.8],
                "model_b": [0.8, 0.9],
            },
            targeting_fractions=[0],
        )


def test_selection_overlap_requires_two_models():
    with pytest.raises(ValueError, match="At least two"):
        calculate_selection_overlap(
            {"model_a": [0.9, 0.8]}
        )
