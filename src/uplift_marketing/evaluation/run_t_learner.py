
from pathlib import Path

import numpy as np
import pandas as pd

from uplift_marketing.data.prepare_data import (
    load_raw_data,
    filter_experiment_groups,
    select_features_and_outcomes,
    build_preprocessor,
)

from uplift_marketing.evaluation.baseline import (
    calculate_ate,
)

from uplift_marketing.modeling.t_learner import TLearner

from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "hillstrom.csv"


def main():
    print("Loading Hillstrom dataset...")

    df = load_raw_data(DATA_PATH)

    print("Filtering treatment and control groups...")

    experiment_df = filter_experiment_groups(df)

    X, treatment, outcomes = select_features_and_outcomes(
        experiment_df
    )

    y = outcomes["conversion"]

    print(f"Total experiment customers: {len(X)}")

    print("\nSplitting training and test data...")

    (
        X_train,
        X_test,
        treatment_train,
        treatment_test,
        y_train,
        y_test,
    ) = train_test_split(
        X,
        treatment,
        y,
        test_size=0.20,
        random_state=42,
        stratify=treatment,
    )

    print(f"Training customers: {len(X_train)}")
    print(f"Test customers: {len(X_test)}")

    print("\nFitting preprocessing pipeline...")

    preprocessor = build_preprocessor()

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    print(
        "Transformed training feature shape:",
        X_train_processed.shape,
    )

    print(
        "Transformed test feature shape:",
        X_test_processed.shape,
    )

    print("\nTraining T-Learner...")

    model = TLearner(
        model_params={
            "max_iter": 1000,
            "random_state": 42,
        }
    )

    model.fit(
        X_train_processed,
        treatment_train,
        y_train,
    )

    print("Treatment and control models trained successfully.")

    print("\nGenerating potential outcome predictions...")

    mu_1, mu_0 = model.predict_potential_outcomes(
        X_test_processed
    )

    uplift = mu_1 - mu_0

    predictions = pd.DataFrame(
        {
            "actual_treatment": treatment_test.to_numpy(),
            "actual_conversion": y_test.to_numpy(),
            "predicted_conversion_treatment": mu_1,
            "predicted_conversion_control": mu_0,
            "predicted_uplift": uplift,
        },
        index=X_test.index,
    )

    print("\nPREDICTED UPLIFT SUMMARY")
    print("=" * 55)

    print(f"Mean predicted treatment outcome: {mu_1.mean():.6f}")
    print(f"Mean predicted control outcome:   {mu_0.mean():.6f}")
    print(f"Mean predicted uplift:             {uplift.mean():.6f}")

    print("\nPredicted uplift distribution:")
    print(
        pd.Series(uplift).describe().to_string()
    )

    print("\nPredicted uplift categories:")

    print(
        pd.Series(
            np.where(
                uplift > 0,
                "Positive",
                np.where(uplift < 0, "Negative", "Zero"),
            )
        ).value_counts()
    )

    print("\nObserved test-set treatment effect:")

    observed_test_ate = calculate_ate(
        y_test,
        treatment_test,
    )

    print(
        f"Observed test ATE: "
        f"{observed_test_ate['ate']:.6f}"
    )

    print(
        f"Mean predicted uplift: "
        f"{uplift.mean():.6f}"
    )

    print("\nT-Learner training and prediction completed!")

    return model, preprocessor, predictions


if __name__ == "__main__":
    main()
