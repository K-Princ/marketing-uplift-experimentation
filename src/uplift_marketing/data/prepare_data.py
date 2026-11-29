
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Continuous numerical features
CONTINUOUS_FEATURES = [
    "recency",
    "history",
]

# Binary numerical features
BINARY_FEATURES = [
    "mens",
    "womens",
    "newbie",
]

# Categorical features
CATEGORICAL_FEATURES = [
    "history_segment",
    "zip_code",
    "channel",
]

# All model input features
FEATURE_COLUMNS = (
    CONTINUOUS_FEATURES
    + BINARY_FEATURES
    + CATEGORICAL_FEATURES
)

# Primary and secondary outcomes
OUTCOME_COLUMNS = [
    "conversion",
    "visit",
    "spend",
]


def load_raw_data(data_path: str | Path) -> pd.DataFrame:
    """Load the raw Hillstrom marketing dataset."""
    data_path = Path(data_path)

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)

    if df.empty:
        raise ValueError("The loaded dataset is empty.")

    return df


def filter_experiment_groups(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep Mens E-Mail and No E-Mail customers.

    treatment = 1: Mens E-Mail
    treatment = 0: No E-Mail
    """
    if "segment" not in df.columns:
        raise ValueError("Missing required column: segment")

    valid_groups = ["Mens E-Mail", "No E-Mail"]

    experiment_df = df[
        df["segment"].isin(valid_groups)
    ].copy()

    if experiment_df.empty:
        raise ValueError("No treatment or control records found.")

    experiment_df["treatment"] = (
        experiment_df["segment"] == "Mens E-Mail"
    ).astype(int)

    return experiment_df


def select_features_and_outcomes(
    experiment_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Separate customer features, treatment assignment,
    and outcome variables.

    Returns:
        X: Customer features.
        treatment: Binary treatment indicator.
        outcomes: Primary and secondary outcomes.
    """
    required_columns = (
        FEATURE_COLUMNS
        + OUTCOME_COLUMNS
        + ["treatment"]
    )

    missing_columns = (
        set(required_columns) - set(experiment_df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    X = experiment_df[FEATURE_COLUMNS].copy()
    treatment = experiment_df["treatment"].copy()
    outcomes = experiment_df[OUTCOME_COLUMNS].copy()

    if not treatment.isin([0, 1]).all():
        raise ValueError("Treatment must contain only 0 and 1.")

    if X.isnull().any().any():
        raise ValueError("Feature matrix contains missing values.")

    if outcomes.isnull().any().any():
        raise ValueError("Outcome data contains missing values.")

    return X, treatment, outcomes


def build_preprocessor() -> ColumnTransformer:
    """
    Build the preprocessing transformer.

    Continuous features: StandardScaler
    Binary features: Passed through unchanged
    Categorical features: OneHotEncoder
    """
    return ColumnTransformer(
        transformers=[
            (
                "continuous",
                StandardScaler(),
                CONTINUOUS_FEATURES,
            ),
            (
                "binary",
                "passthrough",
                BINARY_FEATURES,
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def save_preprocessor(
    preprocessor: ColumnTransformer,
    model_path: str | Path,
) -> None:
    """
    Save a fitted preprocessing transformer using Joblib.

    The parent directory is created if it does not exist.
    """
    model_path = Path(model_path)

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(preprocessor, model_path)


def load_preprocessor(
    model_path: str | Path,
) -> ColumnTransformer:
    """
    Load a previously saved preprocessing transformer.
    """
    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Preprocessor file not found: {model_path}"
        )

    return joblib.load(model_path)
