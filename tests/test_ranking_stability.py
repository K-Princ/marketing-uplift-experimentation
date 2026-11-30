
import numpy as np
import pandas as pd
import pytest

from uplift_marketing.evaluation.ranking_stability import (
    calculate_ranking_stability,
    _jaccard_similarity,
    _top_k_indices,
)


@pytest.fixture
def sample_uplift():
    return np.linspace(-0.2, 0.2, 100)


def test_returns_dataframe(sample_uplift):
    result = calculate_ranking_stability(
        sample_uplift,
        n_bootstrap=20,
    )

    assert isinstance(result, pd.DataFrame)


def test_returns_expected_targeting_fractions(sample_uplift):
    result = calculate_ranking_stability(
        sample_uplift,
        targeting_fractions=[0.1, 0.2, 0.5],
        n_bootstrap=20,
    )

    assert result["targeting_fraction"].tolist() == [0.1, 0.2, 0.5]


def test_returns_expected_columns(sample_uplift):
    result = calculate_ranking_stability(
        sample_uplift,
        n_bootstrap=20,
    )

    expected_columns = {
        "targeting_fraction",
        "reference_customers_selected",
        "bootstrap_mean_unique_customers",
        "mean_jaccard_similarity",
        "std_jaccard_similarity",
        "jaccard_2_5_percentile",
        "jaccard_97_5_percentile",
        "n_bootstrap",
    }

    assert expected_columns.issubset(result.columns)


def test_reference_selection_count(sample_uplift):
    result = calculate_ranking_stability(
        sample_uplift,
        targeting_fractions=[0.1, 0.5],
        n_bootstrap=20,
    )

    assert result.loc[0, "reference_customers_selected"] == 10
    assert result.loc[1, "reference_customers_selected"] == 50


def test_jaccard_identical_sets():
    assert _jaccard_similarity([1, 2, 3], [1, 2, 3]) == 1.0


def test_jaccard_disjoint_sets():
    assert _jaccard_similarity([1, 2], [3, 4]) == 0.0


def test_jaccard_partial_overlap():
    # Intersection = {2, 3}; union = {1, 2, 3, 4}
    assert _jaccard_similarity([1, 2, 3], [2, 3, 4]) == pytest.approx(0.5)


def test_top_k_indices_selects_highest_predictions():
    predictions = np.array([0.1, 0.9, 0.3, 0.8, 0.2])

    selected = _top_k_indices(predictions, 0.4)

    assert set(selected.tolist()) == {1, 3}


def test_top_k_tie_handling_is_deterministic():
    predictions = np.array([0.5, 0.5, 0.1, 0.1])

    first = _top_k_indices(predictions, 0.25)
    second = _top_k_indices(predictions, 0.25)

    assert np.array_equal(first, second)
    assert first.tolist() == [0]


def test_similarity_values_are_bounded(sample_uplift):
    result = calculate_ranking_stability(
        sample_uplift,
        n_bootstrap=50,
    )

    assert (result["mean_jaccard_similarity"] >= 0).all()
    assert (result["mean_jaccard_similarity"] <= 1).all()


def test_percentiles_are_ordered(sample_uplift):
    result = calculate_ranking_stability(
        sample_uplift,
        n_bootstrap=50,
    )

    assert (
        result["jaccard_2_5_percentile"]
        <= result["jaccard_97_5_percentile"]
    ).all()


def test_reproducible_results(sample_uplift):
    first = calculate_ranking_stability(
        sample_uplift,
        n_bootstrap=30,
        random_state=42,
    )

    second = calculate_ranking_stability(
        sample_uplift,
        n_bootstrap=30,
        random_state=42,
    )

    pd.testing.assert_frame_equal(first, second)


def test_rejects_two_dimensional_predictions():
    with pytest.raises(ValueError, match="one-dimensional"):
        calculate_ranking_stability(
            np.array([[0.1, 0.2], [0.3, 0.4]])
        )


def test_rejects_non_finite_predictions():
    with pytest.raises(ValueError, match="finite"):
        calculate_ranking_stability(
            [0.1, np.nan, 0.3]
        )


def test_rejects_too_few_predictions():
    with pytest.raises(ValueError, match="At least two"):
        calculate_ranking_stability([0.1])


def test_rejects_invalid_targeting_fraction():
    with pytest.raises(ValueError, match="Targeting fractions"):
        calculate_ranking_stability(
            [0.1, 0.2, 0.3],
            targeting_fractions=[0],
        )


def test_rejects_invalid_bootstrap_count():
    with pytest.raises(ValueError, match="n_bootstrap"):
        calculate_ranking_stability(
            [0.1, 0.2, 0.3],
            n_bootstrap=1,
        )


def test_rejects_invalid_random_state():
    with pytest.raises(ValueError, match="random_state"):
        calculate_ranking_stability(
            [0.1, 0.2, 0.3],
            random_state=1.5,
        )
