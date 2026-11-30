
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from uplift_marketing.data.prepare_data import (
    load_raw_data,
    filter_experiment_groups,
    select_features_and_outcomes,
    build_preprocessor,
)

from uplift_marketing.modeling.rf_t_learner import (
    RandomForestTLearner,
)

from uplift_marketing.evaluation.bootstrap_policy import (
    bootstrap_policy_advantage,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "hillstrom.csv"

OUTPUT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "results"
    / "rf_policy_bootstrap_50pct.csv"
)


def main():
    print("Loading Hillstrom dataset...")

    df = load_raw_data(DATA_PATH)
    experiment_df = filter_experiment_groups(df)

    X, treatment, outcomes = select_features_and_outcomes(
        experiment_df
    )

    y = outcomes["conversion"]

    print(f"Total customers: {len(X)}")

    print("\nRecreating the existing train/test split...")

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

    print("\nTraining Random Forest T-Learner...")

    model = RandomForestTLearner(
        model_params={
            "n_estimators": 300,
            "min_samples_leaf": 20,
            "max_features": "sqrt",
            "random_state": 42,
            "n_jobs": -1,
        }
    )

    model.fit(
        X_train_processed,
        treatment_train,
        y_train,
    )

    print("Random Forest training completed.")

    print("\nGenerating test-set uplift predictions...")

    predicted_uplift = model.predict_uplift(
        X_test_processed
    )

    print("\nRunning bootstrap policy analysis...")
    print("Targeting fraction: 50%")
    print("Bootstrap repetitions: 2,000")
    print("Assumed treatment probability: 0.50")

    result = bootstrap_policy_advantage(
        treatment=treatment_test.to_numpy(),
        outcomes=y_test.to_numpy(),
        predicted_uplift=predicted_uplift,
        targeting_fraction=0.50,
        n_bootstrap=2000,
        treatment_probability=0.50,
        confidence_level=0.95,
        random_state=42,
    )

    print("\nRANDOM FOREST POLICY BOOTSTRAP RESULTS")
    print("=" * 65)

    print(
        f"Customers selected: "
        f"{result['customers_selected']:,}"
    )

    print(
        f"Model incremental conversions: "
        f"{result['model_incremental_conversions']:.3f}"
    )

    print(
        f"Expected random incremental conversions: "
        f"{result['random_expected_incremental_conversions']:.3f}"
    )

    print(
        f"Estimated model advantage: "
        f"{result['model_advantage']:.3f}"
    )

    print(
        f"Bootstrap standard error: "
        f"{result['bootstrap_standard_error']:.3f}"
    )

    print(
        f"95% confidence interval: "
        f"[{result['confidence_interval_lower']:.3f}, "
        f"{result['confidence_interval_upper']:.3f}]"
    )

    print(
        f"Bootstrap proportion of positive advantages: "
        f"{result['bootstrap_probability_positive']:.3f}"
    )

    print("\nSaving results...")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame([result])
    results_df.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved: {OUTPUT_PATH}")

    print("\nBootstrap analysis completed successfully!")

    return result


if __name__ == "__main__":
    main()
