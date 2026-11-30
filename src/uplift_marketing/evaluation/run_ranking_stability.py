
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

from uplift_marketing.evaluation.ranking_stability import (
    calculate_ranking_stability,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "hillstrom.csv"

OUTPUT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "results"
    / "rf_ranking_stability.csv"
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

    print("\nCalculating ranking stability...")
    print("Targeting fractions: 10%, 20%, 50%")
    print("Bootstrap repetitions: 200")
    
    stability_results = calculate_ranking_stability(
        predicted_uplift=predicted_uplift,
        targeting_fractions=[0.10, 0.20, 0.50],
        n_bootstrap=200,
        random_state=42,
    )

    print("\nRANDOM FOREST RANKING STABILITY")
    print("=" * 85)

    print(
        stability_results.to_string(
            index=False,
            formatters={
                "targeting_fraction": "{:.0%}".format,
                "bootstrap_mean_unique_customers": "{:.1f}".format,
                "mean_jaccard_similarity": "{:.4f}".format,
                "std_jaccard_similarity": "{:.4f}".format,
                "jaccard_2_5_percentile": "{:.4f}".format,
                "jaccard_97_5_percentile": "{:.4f}".format,
            },
        )
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    stability_results.to_csv(OUTPUT_PATH, index=False)

    print(f"\nSaved results: {OUTPUT_PATH}")
    print("\nRanking stability analysis completed successfully!")

    return stability_results


if __name__ == "__main__":
    main()
