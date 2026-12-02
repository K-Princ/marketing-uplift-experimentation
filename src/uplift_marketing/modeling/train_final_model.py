
import json
from pathlib import Path

import joblib
import numpy as np

from uplift_marketing.data.prepare_data import (
    FEATURE_COLUMNS,
    load_raw_data,
    filter_experiment_groups,
    select_features_and_outcomes,
    build_preprocessor,
    save_preprocessor,
)
from uplift_marketing.modeling.rf_t_learner import (
    RandomForestTLearner,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "hillstrom.csv"
MODEL_DIR = PROJECT_ROOT / "models"

PREPROCESSOR_PATH = MODEL_DIR / "final_preprocessor.joblib"
MODEL_PATH = MODEL_DIR / "final_rf_t_learner.joblib"
METADATA_PATH = MODEL_DIR / "final_model_metadata.json"


DEFAULT_MODEL_PARAMS = {
    "n_estimators": 300,
    "min_samples_leaf": 20,
    "max_features": "sqrt",
    "random_state": 42,
    "n_jobs": -1,
}


def train_final_model(
    data_path=DATA_PATH,
    output_dir=MODEL_DIR,
    model_params=None,
):
    """
    Train the final Random Forest T-Learner on all eligible data.

    The complete eligible dataset is used for final artifact training.
    This function does not calculate independent test performance.
    """
    data_path = Path(data_path)
    output_dir = Path(output_dir)

    preprocessor_path = output_dir / "final_preprocessor.joblib"
    model_path = output_dir / "final_rf_t_learner.joblib"
    metadata_path = output_dir / "final_model_metadata.json"

    print("=" * 72)
    print("FINAL RANDOM FOREST T-LEARNER TRAINING")
    print("=" * 72)

    # 1. Load raw dataset
    print("\nLoading dataset...")

    df = load_raw_data(data_path)

    print(f"Raw dataset rows: {len(df):,}")

    # 2. Filter treatment and control groups
    print("\nFiltering experiment groups...")

    experiment_df = filter_experiment_groups(df)

    print(f"Eligible customers: {len(experiment_df):,}")

    # 3. Select features, treatment and outcomes
    X, treatment, outcomes = select_features_and_outcomes(
        experiment_df
    )

    y = outcomes["conversion"]

    treatment_counts = treatment.value_counts().sort_index()
    conversion_counts = (
        experiment_df.assign(conversion=y)
        .groupby("treatment")["conversion"]
        .agg(["count", "sum", "mean"])
    )

    print("\nTreatment distribution:")
    print(treatment_counts.to_string())

    print("\nConversion summary:")
    print(conversion_counts.to_string())

    # 4. Fit preprocessing on all eligible feature rows
    print("\nFitting preprocessing pipeline...")

    preprocessor = build_preprocessor()

    X_processed = preprocessor.fit_transform(X)

    if not np.isfinite(X_processed).all():
        raise ValueError(
            "Preprocessed features contain non-finite values."
        )

    feature_names = preprocessor.get_feature_names_out().tolist()

    print(f"Original feature count: {X.shape[1]}")
    print(f"Transformed feature count: {X_processed.shape[1]}")
    print(f"Training matrix shape: {X_processed.shape}")

    # 5. Train Random Forest T-Learner
    print("\nTraining Random Forest T-Learner...")

    selected_params = (
        DEFAULT_MODEL_PARAMS.copy()
        if model_params is None
        else model_params.copy()
    )

    model = RandomForestTLearner(
        model_params=selected_params
    )

    model.fit(
        X=X_processed,
        treatment=treatment.to_numpy(),
        y=y.to_numpy(),
    )

    if not model.is_fitted:
        raise RuntimeError("Model training did not complete successfully.")

    print("Treatment model trained.")
    print("Control model trained.")

    # 6. Create output directory and save artifacts
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\nSaving fitted artifacts...")

    save_preprocessor(
        preprocessor,
        preprocessor_path,
    )

    joblib.dump(
        model,
        model_path,
    )

    # 7. Save training metadata
    metadata = {
        "model_name": "RandomForestTLearner",
        "model_parameters": selected_params,
        "training_rows": int(len(X)),
        "treatment_definition": {
            "treatment": "Mens E-Mail",
            "control": "No E-Mail",
        },
        "outcome": "conversion",
        "feature_columns": FEATURE_COLUMNS,
        "transformed_feature_count": int(X_processed.shape[1]),
        "transformed_feature_names": feature_names,
        "treatment_counts": {
            str(int(key)): int(value)
            for key, value in treatment_counts.items()
        },
        "conversion_summary": {
            str(int(index)): {
                "customers": int(row["count"]),
                "conversions": int(row["sum"]),
                "conversion_rate": float(row["mean"]),
            }
            for index, row in conversion_counts.iterrows()
        },
        "training_data_file": data_path.name,
        "evaluation_note": (
            "The complete eligible dataset was used for final training. "
            "Training performance is not an independent evaluation result."
        ),
    }

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nSaved artifacts:")
    print(f"Preprocessor: {preprocessor_path}")
    print(f"Model:        {model_path}")
    print(f"Metadata:     {metadata_path}")

    print("\nFinal training completed successfully.")

    return {
        "model": model,
        "preprocessor": preprocessor,
        "metadata": metadata,
        "preprocessor_path": preprocessor_path,
        "model_path": model_path,
        "metadata_path": metadata_path,
    }


def main():
    train_final_model()


if __name__ == "__main__":
    main()
