
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from uplift_marketing.data.prepare_data import (
    load_raw_data,
    filter_experiment_groups,
    select_features_and_outcomes,
    build_preprocessor,
)

from uplift_marketing.modeling.t_learner import TLearner


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "hillstrom.csv"


def main():
    print("Loading dataset...")

    df = load_raw_data(DATA_PATH)
    experiment_df = filter_experiment_groups(df)

    X, treatment, outcomes = select_features_and_outcomes(
        experiment_df
    )

    y = outcomes["conversion"]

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

    print("\nPreprocessing features...")

    preprocessor = build_preprocessor()

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    print("\nTraining Logistic Regression T-Learner...")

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

    print("\nGenerating potential outcome predictions...")

    mu1, mu0 = model.predict_potential_outcomes(
        X_test_processed
    )

    uplift = mu1 - mu0

    diagnostic_df = pd.DataFrame(
        {
            "mu1": mu1,
            "mu0": mu0,
            "predicted_uplift": uplift,
            "actual_treatment": treatment_test.to_numpy(),
            "actual_conversion": y_test.to_numpy(),
        }
    )

    print("\nTREATMENT MODEL PREDICTION SUMMARY")
    print("=" * 60)

    print(pd.Series(mu1).describe())

    print("\nCONTROL MODEL PREDICTION SUMMARY")
    print("=" * 60)

    print(pd.Series(mu0).describe())

    print("\nPREDICTED UPLIFT SUMMARY")
    print("=" * 60)

    print(pd.Series(uplift).describe())

    print("\nPREDICTED UPLIFT DISTRIBUTION")
    print("=" * 60)

    print(f"Positive: {(uplift > 0).sum()}")
    print(f"Negative: {(uplift < 0).sum()}")
    print(f"Zero: {(uplift == 0).sum()}")

    print("\nPOTENTIAL OUTCOME CORRELATION")
    print("=" * 60)

    print(
        "Correlation between mu1 and mu0:",
        np.corrcoef(mu1, mu0)[0, 1],
    )

    print("\nPOTENTIAL OUTCOME DIFFERENCE")
    print("=" * 60)

    print(
        diagnostic_df[
            ["mu1", "mu0", "predicted_uplift"]
        ].corr()
    )

    print("\nPREDICTED UPLIFT QUANTILES")
    print("=" * 60)

    print(
        diagnostic_df["predicted_uplift"].quantile(
            [0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1]
        )
    )

    print("\nTOP 10 CUSTOMERS BY PREDICTED UPLIFT")
    print("=" * 60)

    print(
        diagnostic_df.sort_values(
            "predicted_uplift",
            ascending=False,
        ).head(10).to_string(index=False)
    )

    print("\nBOTTOM 10 CUSTOMERS BY PREDICTED UPLIFT")
    print("=" * 60)

    print(
        diagnostic_df.sort_values(
            "predicted_uplift",
            ascending=True,
        ).head(10).to_string(index=False)
    )

    output_dir = PROJECT_ROOT / "reports" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "t_learner_prediction_diagnostics.csv"

    diagnostic_df.to_csv(output_path, index=False)

    print("\nSaved diagnostics:")
    print(output_path)

    print("\nDiagnostic analysis completed.")


if __name__ == "__main__":
    main()
