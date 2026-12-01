
from pathlib import Path

import joblib
import pandas as pd
from pandas.errors import EmptyDataError
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


CONTINUOUS_FEATURES = ["recency", "history"]
BINARY_FEATURES = ["mens", "womens", "newbie"]
CATEGORICAL_FEATURES = ["history_segment", "zip_code", "channel"]

FEATURE_COLUMNS = (
    CONTINUOUS_FEATURES
    + BINARY_FEATURES
    + CATEGORICAL_FEATURES
)

OUTCOME_COLUMNS = ["conversion", "visit", "spend"]


def load_raw_data(data_path: str | Path) -> pd.DataFrame:
    """Load raw CSV data and reject missing or empty datasets."""
    data_path = Path(data_path)

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    try:
        df = pd.read_csv(data_path)
    except EmptyDataError as exc:
        raise ValueError("The loaded dataset is empty.") from exc

    if df.empty:
        raise ValueError("The loaded dataset is empty.")

    return df


def filter_experiment_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Keep Mens E-Mail and No E-Mail records and create treatment."""
    if "segment" not in df.columns:
        raise ValueError("Missing required column: segment")

    valid_groups = ["Mens E-Mail", "No E-Mail"]

    experiment_df = df[df["segment"].isin(valid_groups)].copy()

    if experiment_df.empty:
        raise ValueError("No treatment or control records found.")

    experiment_df["treatment"] = (
        experiment_df["segment"] == "Mens E-Mail"
    ).astype(int)

    return experiment_df


def select_features_and_outcomes(experiment_df):
    """Separate pre-treatment features, treatment, and outcomes."""
    required_columns = (
        FEATURE_COLUMNS
        + OUTCOME_COLUMNS
        + ["treatment"]
    )

    missing_columns = set(required_columns) - set(experiment_df.columns)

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
    """Build preprocessing for continuous, binary, and categorical features."""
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


def save_preprocessor(preprocessor, model_path):
    """Save a fitted preprocessor, creating parent directories if needed."""
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, model_path)


def load_preprocessor(model_path):
    """Load a previously saved preprocessor."""
    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Preprocessor file not found: {model_path}"
        )

    return joblib.load(model_path)
