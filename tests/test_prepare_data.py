
from pathlib import Path

import numpy as np
import pytest

from sklearn.model_selection import train_test_split

from src.uplift_marketing.data.prepare_data import (
    load_raw_data,
    filter_experiment_groups,
    select_features_and_outcomes,
    build_preprocessor,
    save_preprocessor,
    load_preprocessor,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "hillstrom.csv"
)


@pytest.fixture(scope="module")
def experiment_data():
    """Load and prepare the experiment dataset once."""
    df = load_raw_data(DATA_PATH)

    experiment_df = filter_experiment_groups(df)

    X, treatment, outcomes = select_features_and_outcomes(
        experiment_df
    )

    return X, treatment, outcomes


@pytest.fixture(scope="module")
def split_data(experiment_data):
    """Create a reproducible stratified train/test split."""
    X, treatment, outcomes = experiment_data

    return train_test_split(
        X,
        treatment,
        outcomes,
        test_size=0.20,
        random_state=42,
        stratify=treatment,
    )


def test_load_raw_data():
    df = load_raw_data(DATA_PATH)

    assert df.shape == (64000, 12)


def test_filter_experiment_groups():
    df = load_raw_data(DATA_PATH)

    experiment_df = filter_experiment_groups(df)

    assert experiment_df.shape == (42613, 13)

    assert experiment_df["treatment"].value_counts()[0] == 21306
    assert experiment_df["treatment"].value_counts()[1] == 21307

    assert set(experiment_df["segment"].unique()) == {
        "Mens E-Mail",
        "No E-Mail",
    }


def test_feature_and_outcome_selection(experiment_data):
    X, treatment, outcomes = experiment_data

    assert X.shape == (42613, 8)
    assert treatment.shape == (42613,)
    assert outcomes.shape == (42613, 3)

    assert "segment" not in X.columns
    assert "conversion" not in X.columns
    assert "visit" not in X.columns
    assert "spend" not in X.columns

    assert set(treatment.unique()) == {0, 1}

    assert not X.isnull().any().any()
    assert not outcomes.isnull().any().any()


def test_train_test_split(split_data):
    X_train, X_test, T_train, T_test, Y_train, Y_test = split_data

    assert len(X_train) == 34090
    assert len(X_test) == 8523

    assert set(T_train.unique()) == {0, 1}
    assert set(T_test.unique()) == {0, 1}

    assert len(Y_train) == len(X_train)
    assert len(Y_test) == len(X_test)


def test_preprocessor_transformation(split_data):
    X_train, X_test, _, _, _, _ = split_data

    preprocessor = build_preprocessor()

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    assert X_train_processed.shape == (34090, 18)
    assert X_test_processed.shape == (8523, 18)

    assert np.isfinite(X_train_processed).all()
    assert np.isfinite(X_test_processed).all()

    assert len(preprocessor.get_feature_names_out()) == 18


def test_save_and_load_preprocessor(split_data, tmp_path):
    X_train, X_test, _, _, _, _ = split_data

    preprocessor = build_preprocessor()

    original_test_output = preprocessor.fit(
        X_train
    ).transform(X_test)

    model_path = tmp_path / "preprocessor.joblib"

    save_preprocessor(preprocessor, model_path)

    assert model_path.exists()

    loaded_preprocessor = load_preprocessor(model_path)

    loaded_test_output = loaded_preprocessor.transform(X_test)

    np.testing.assert_allclose(
        original_test_output,
        loaded_test_output,
    )


def test_load_preprocessor_missing_file(tmp_path):
    missing_path = tmp_path / "missing_preprocessor.joblib"

    with pytest.raises(FileNotFoundError):
        load_preprocessor(missing_path)


def test_train_test_split_is_reproducible(experiment_data):
    """
    Verify that identical split settings produce identical
    training and testing customer indices.
    """
    X, treatment, outcomes = experiment_data

    first_split = train_test_split(
        X,
        treatment,
        outcomes,
        test_size=0.20,
        random_state=42,
        stratify=treatment,
    )

    second_split = train_test_split(
        X,
        treatment,
        outcomes,
        test_size=0.20,
        random_state=42,
        stratify=treatment,
    )

    X_train_1, X_test_1 = first_split[0], first_split[1]
    X_train_2, X_test_2 = second_split[0], second_split[1]

    assert X_train_1.index.equals(X_train_2.index)
    assert X_test_1.index.equals(X_test_2.index)


def test_features_treatment_and_outcomes_remain_aligned(
    experiment_data,
    split_data,
):
    """
    Verify that features, treatment assignments, and outcomes
    retain the same customer indices before and after splitting.
    """
    X, treatment, outcomes = experiment_data

    (
        X_train,
        X_test,
        T_train,
        T_test,
        Y_train,
        Y_test,
    ) = split_data

    # Original data alignment
    assert X.index.equals(treatment.index)
    assert X.index.equals(outcomes.index)

    # Training data alignment
    assert X_train.index.equals(T_train.index)
    assert X_train.index.equals(Y_train.index)

    # Testing data alignment
    assert X_test.index.equals(T_test.index)
    assert X_test.index.equals(Y_test.index)

    # No overlap between training and testing customers
    assert set(X_train.index).isdisjoint(set(X_test.index))

    # Every original customer appears in exactly one split
    combined_indices = set(X_train.index).union(set(X_test.index))

    assert combined_indices == set(X.index)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
