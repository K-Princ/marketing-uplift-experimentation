
"""Load the final uplift model and generate predictions for new customers."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = PROJECT_ROOT / "models"

DEFAULT_PREPROCESSOR_PATH = MODEL_DIR / "final_preprocessor.joblib"
DEFAULT_MODEL_PATH = MODEL_DIR / "final_rf_t_learner.joblib"
DEFAULT_METADATA_PATH = MODEL_DIR / "final_model_metadata.json"

NUMERIC_FEATURES = [
    "recency",
    "history",
    "mens",
    "womens",
    "newbie",
]

BINARY_FEATURES = ["mens", "womens", "newbie"]

CATEGORICAL_FEATURES = [
    "history_segment",
    "zip_code",
    "channel",
]


def load_inference_artifacts(
    preprocessor_path=DEFAULT_PREPROCESSOR_PATH,
    model_path=DEFAULT_MODEL_PATH,
    metadata_path=DEFAULT_METADATA_PATH,
):
    """Load the fitted preprocessor, trained model, and metadata."""

    preprocessor_path = Path(preprocessor_path)
    model_path = Path(model_path)
    metadata_path = Path(metadata_path)

    for path in [preprocessor_path, model_path, metadata_path]:
        if not path.is_file():
            raise FileNotFoundError(f"Model artifact not found: {path}")

    preprocessor = joblib.load(preprocessor_path)
    model = joblib.load(model_path)

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    expected_features = metadata.get("feature_columns")

    if not expected_features:
        raise ValueError("Metadata does not contain feature_columns.")

    actual_feature_count = len(preprocessor.get_feature_names_out())
    expected_feature_count = metadata.get("transformed_feature_count")

    if actual_feature_count != expected_feature_count:
        raise ValueError(
            "Preprocessor feature count does not match metadata: "
            f"{actual_feature_count} != {expected_feature_count}."
        )

    if not getattr(model, "is_fitted", False):
        raise ValueError("The loaded uplift model is not fitted.")

    return {
        "preprocessor": preprocessor,
        "model": model,
        "metadata": metadata,
    }


def validate_customer_features(
    customers: pd.DataFrame,
    expected_features: list[str],
) -> pd.DataFrame:
    """Validate and arrange incoming customer features."""

    if not isinstance(customers, pd.DataFrame):
        raise TypeError("customers must be a pandas DataFrame.")

    if customers.empty:
        raise ValueError("No customer records were provided.")

    if not customers.columns.is_unique:
        raise ValueError("Customer data contains duplicate column names.")

    missing_features = [
        feature
        for feature in expected_features
        if feature not in customers.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    unexpected_features = [
        feature
        for feature in customers.columns
        if feature not in expected_features
    ]

    if unexpected_features:
        raise ValueError(
            f"Unexpected columns in customer data: {unexpected_features}"
        )

    validated = customers.loc[:, expected_features].copy()

    if validated.isnull().any().any():
        missing_columns = validated.columns[
            validated.isnull().any()
        ].tolist()

        raise ValueError(
            f"Missing values found in features: {missing_columns}"
        )

    for feature in NUMERIC_FEATURES:
        if feature not in expected_features:
            continue

        try:
            validated[feature] = pd.to_numeric(
                validated[feature],
                errors="raise",
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Feature '{feature}' must contain numeric values."
            ) from exc

        if not np.isfinite(validated[feature].to_numpy()).all():
            raise ValueError(
                f"Feature '{feature}' contains non-finite values."
            )

    for feature in BINARY_FEATURES:
        if feature not in expected_features:
            continue

        if not validated[feature].isin([0, 1]).all():
            raise ValueError(
                f"Feature '{feature}' must contain only 0 or 1."
            )

    for feature in CATEGORICAL_FEATURES:
        if feature not in expected_features:
            continue

        if not validated[feature].map(
            lambda value: isinstance(value, str) and bool(value.strip())
        ).all():
            raise ValueError(
                f"Feature '{feature}' must contain non-empty strings."
            )

    return validated


def predict_customer_uplift(
    customers: pd.DataFrame,
    artifacts: dict,
) -> pd.DataFrame:
    """
    Generate potential-outcome probabilities and estimated uplift.

    Positive estimated uplift produces a 'consider_targeting' suggestion.
    This is an experimental model-based suggestion, not a causal guarantee.
    """

    required_artifacts = {"preprocessor", "model", "metadata"}

    if not isinstance(artifacts, dict):
        raise TypeError("artifacts must be a dictionary.")

    if not required_artifacts.issubset(artifacts):
        raise ValueError(
            f"artifacts must contain: {sorted(required_artifacts)}"
        )

    preprocessor = artifacts["preprocessor"]
    model = artifacts["model"]
    metadata = artifacts["metadata"]

    expected_features = metadata["feature_columns"]

    validated = validate_customer_features(
        customers,
        expected_features,
    )

    transformed = preprocessor.transform(validated)

    if not np.isfinite(transformed).all():
        raise ValueError(
            "Preprocessing produced non-finite feature values."
        )

    mu1, mu0 = model.predict_potential_outcomes(transformed)

    uplift = mu1 - mu0

    results = pd.DataFrame(
        {
            "predicted_conversion_if_emailed": mu1,
            "predicted_conversion_if_not_emailed": mu0,
            "estimated_uplift": uplift,
            "experimental_recommendation": np.where(
                uplift > 0,
                "consider_targeting",
                "do_not_target_based_on_model",
            ),
        },
        index=customers.index,
    )

    return results
