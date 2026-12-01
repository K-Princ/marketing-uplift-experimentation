
import numpy as np
import pandas as pd
import pytest

from uplift_marketing.data.prepare_data import (
    CONTINUOUS_FEATURES,
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    OUTCOME_COLUMNS,
    load_raw_data,
    filter_experiment_groups,
    select_features_and_outcomes,
    build_preprocessor,
    save_preprocessor,
    load_preprocessor,
)


def make_sample_data():
    """Create a small dataset for preprocessing tests."""
    return pd.DataFrame(
        {
            "recency": [1, 2, 3, 4],
            "history": [100.0, 200.0, 300.0, 400.0],
            "mens": [1, 0, 1, 0],
            "womens": [0, 1, 0, 1],
            "newbie": [1, 1, 0, 0],
            "history_segment": [
                "$0 - $100",
                "$100 - $200",
                "$200 - $350",
                "$350 - $500",
            ],
            "zip_code": ["Urban", "Rural", "Surburban", "Urban"],
            "channel": ["Web", "Phone", "Multichannel", "Web"],
            "segment": [
                "Mens E-Mail",
                "No E-Mail",
                "Mens E-Mail",
                "No E-Mail",
            ],
            "conversion": [1, 0, 0, 1],
            "visit": [1, 0, 1, 1],
            "spend": [10.0, 0.0, 0.0, 20.0],
        }
    )


def test_load_raw_data_success(tmp_path):
    df = make_sample_data()
    file_path = tmp_path / "sample.csv"
    df.to_csv(file_path, index=False)

    loaded = load_raw_data(file_path)

    assert loaded.shape == df.shape
    assert list(loaded.columns) == list(df.columns)


def test_load_raw_data_missing_file(tmp_path):
    file_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        load_raw_data(file_path)


def test_load_raw_data_empty_file(tmp_path):
    file_path = tmp_path / "empty.csv"
    pd.DataFrame().to_csv(file_path, index=False)

    with pytest.raises(ValueError, match="empty"):
        load_raw_data(file_path)


def test_filter_experiment_groups():
    df = make_sample_data()

    result = filter_experiment_groups(df)

    assert len(result) == 4
    assert set(result["segment"]) == {"Mens E-Mail", "No E-Mail"}
    assert set(result["treatment"]) == {0, 1}


def test_filter_experiment_groups_missing_segment():
    df = make_sample_data().drop(columns=["segment"])

    with pytest.raises(ValueError, match="segment"):
        filter_experiment_groups(df)


def test_filter_experiment_groups_no_valid_records():
    df = make_sample_data()
    df["segment"] = "Womens E-Mail"

    with pytest.raises(ValueError, match="No treatment or control records"):
        filter_experiment_groups(df)


def test_select_features_and_outcomes():
    df = filter_experiment_groups(make_sample_data())

    X, treatment, outcomes = select_features_and_outcomes(df)

    assert list(X.columns) == FEATURE_COLUMNS
    assert list(outcomes.columns) == OUTCOME_COLUMNS
    assert len(X) == len(treatment) == len(outcomes)


def test_select_features_and_outcomes_missing_column():
    df = filter_experiment_groups(make_sample_data())
    df = df.drop(columns=["history"])

    with pytest.raises(ValueError, match="Missing required columns"):
        select_features_and_outcomes(df)


def test_select_features_and_outcomes_invalid_treatment():
    df = filter_experiment_groups(make_sample_data())
    df["treatment"] = [0, 1, 2, 0]

    with pytest.raises(ValueError, match="Treatment must contain only 0 and 1"):
        select_features_and_outcomes(df)


def test_select_features_and_outcomes_missing_feature():
    df = filter_experiment_groups(make_sample_data())
    df.loc[0, "history"] = np.nan

    with pytest.raises(ValueError, match="Feature matrix contains missing values"):
        select_features_and_outcomes(df)


def test_select_features_and_outcomes_missing_outcome():
    df = filter_experiment_groups(make_sample_data())
    df.loc[0, "conversion"] = np.nan

    with pytest.raises(ValueError, match="Outcome data contains missing values"):
        select_features_and_outcomes(df)


def test_build_preprocessor_output_shape():
    df = filter_experiment_groups(make_sample_data())
    X, _, _ = select_features_and_outcomes(df)

    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(X)

    assert transformed.shape[0] == len(X)
    assert transformed.shape[1] > len(FEATURE_COLUMNS)


def test_preprocessor_feature_names():
    df = filter_experiment_groups(make_sample_data())
    X, _, _ = select_features_and_outcomes(df)

    preprocessor = build_preprocessor()
    preprocessor.fit_transform(X)

    feature_names = preprocessor.get_feature_names_out()

    assert len(feature_names) > len(FEATURE_COLUMNS)
    assert len(feature_names) == len(set(feature_names))


def test_save_and_load_preprocessor(tmp_path):
    df = filter_experiment_groups(make_sample_data())
    X, _, _ = select_features_and_outcomes(df)

    preprocessor = build_preprocessor()
    preprocessor.fit(X)

    model_path = tmp_path / "models" / "preprocessor.joblib"

    save_preprocessor(preprocessor, model_path)
    loaded_preprocessor = load_preprocessor(model_path)

    original_output = preprocessor.transform(X)
    loaded_output = loaded_preprocessor.transform(X)

    np.testing.assert_allclose(original_output, loaded_output)


def test_load_preprocessor_missing_file(tmp_path):
    model_path = tmp_path / "missing.joblib"

    with pytest.raises(FileNotFoundError):
        load_preprocessor(model_path)


def test_feature_column_definitions():
    assert CONTINUOUS_FEATURES == ["recency", "history"]
    assert BINARY_FEATURES == ["mens", "womens", "newbie"]
    assert CATEGORICAL_FEATURES == [
        "history_segment",
        "zip_code",
        "channel",
    ]
