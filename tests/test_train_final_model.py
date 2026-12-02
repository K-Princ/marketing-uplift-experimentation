
import json

import joblib
import numpy as np
import pandas as pd

from uplift_marketing.modeling.train_final_model import (
    train_final_model,
)


def make_training_data():
    """Create synthetic treatment/control data with both outcome classes."""
    n_per_group = 40

    treatment = np.array(
        [1] * n_per_group + [0] * n_per_group
    )

    conversion = np.array(
        ([0, 1] * 20) + ([0, 1] * 20)
    )

    data = pd.DataFrame(
        {
            "recency": np.tile(np.arange(1, 9), 10),
            "history": np.linspace(50, 500, 80),
            "mens": np.tile([0, 1], 40),
            "womens": np.tile([1, 0], 40),
            "newbie": np.tile([0, 0, 1, 1], 20),
            "history_segment": np.tile(
                [
                    "$0 - $100",
                    "$100 - $200",
                    "$200 - $350",
                    "$350 - $500",
                ],
                20,
            ),
            "zip_code": np.tile(
                ["Urban", "Rural", "Surburban", "Urban"],
                20,
            ),
            "channel": np.tile(
                ["Web", "Phone", "Multichannel", "Web"],
                20,
            ),
            "segment": [
                "Mens E-Mail" if value == 1 else "No E-Mail"
                for value in treatment
            ],
            "visit": conversion.copy(),
            "conversion": conversion,
            "spend": conversion.astype(float) * 10.0,
        }
    )

    return data


def test_train_final_model_saves_all_artifacts(tmp_path):
    data = make_training_data()

    data_path = tmp_path / "sample.csv"
    output_dir = tmp_path / "models"

    data.to_csv(data_path, index=False)

    result = train_final_model(
        data_path=data_path,
        output_dir=output_dir,
        model_params={
            "n_estimators": 10,
            "min_samples_leaf": 2,
            "max_features": "sqrt",
            "random_state": 42,
            "n_jobs": 1,
        },
    )

    assert result["preprocessor_path"].exists()
    assert result["model_path"].exists()
    assert result["metadata_path"].exists()


def test_saved_artifacts_can_be_loaded(tmp_path):
    data = make_training_data()

    data_path = tmp_path / "sample.csv"
    output_dir = tmp_path / "models"

    data.to_csv(data_path, index=False)

    result = train_final_model(
        data_path=data_path,
        output_dir=output_dir,
        model_params={
            "n_estimators": 10,
            "min_samples_leaf": 2,
            "max_features": "sqrt",
            "random_state": 42,
            "n_jobs": 1,
        },
    )

    loaded_preprocessor = joblib.load(
        result["preprocessor_path"]
    )

    loaded_model = joblib.load(
        result["model_path"]
    )

    assert loaded_model.is_fitted

    X = data[
        [
            "recency",
            "history",
            "mens",
            "womens",
            "newbie",
            "history_segment",
            "zip_code",
            "channel",
        ]
    ]

    X_processed = loaded_preprocessor.transform(X)

    uplift = loaded_model.predict_uplift(X_processed)

    assert len(uplift) == len(data)
    assert np.isfinite(uplift).all()


def test_metadata_contains_training_information(tmp_path):
    data = make_training_data()

    data_path = tmp_path / "sample.csv"
    output_dir = tmp_path / "models"

    data.to_csv(data_path, index=False)

    result = train_final_model(
        data_path=data_path,
        output_dir=output_dir,
        model_params={
            "n_estimators": 10,
            "min_samples_leaf": 2,
            "max_features": "sqrt",
            "random_state": 42,
            "n_jobs": 1,
        },
    )

    with result["metadata_path"].open(
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    expected_feature_count = len(
        result["preprocessor"].get_feature_names_out()
    )

    assert metadata["model_name"] == "RandomForestTLearner"
    assert metadata["training_rows"] == 80
    assert metadata["outcome"] == "conversion"
    assert metadata["treatment_definition"]["treatment"] == "Mens E-Mail"
    assert metadata["treatment_definition"]["control"] == "No E-Mail"
    assert (
        metadata["transformed_feature_count"]
        == expected_feature_count
    )


def test_training_rejects_missing_dataset(tmp_path):
    missing_path = tmp_path / "missing.csv"

    try:
        train_final_model(
            data_path=missing_path,
            output_dir=tmp_path / "models",
        )
    except FileNotFoundError:
        return

    raise AssertionError("Expected FileNotFoundError.")
