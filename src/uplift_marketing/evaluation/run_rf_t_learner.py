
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

from uplift_marketing.evaluation.uplift_metrics import (
    evaluate_uplift_model,
)

from uplift_marketing.evaluation.policy_benchmark import (
    evaluate_targeting_policies,
)

from uplift_marketing.evaluation.targeting_strategies import (
    evaluate_targeting_strategies,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "hillstrom.csv"


def main():
    print("Loading Hillstrom dataset...")

    df = load_raw_data(DATA_PATH)
    experiment_df = filter_experiment_groups(df)

    X, treatment, outcomes = select_features_and_outcomes(
        experiment_df
    )

    y = outcomes["conversion"]

    print(f"Total customers: {len(X)}")

    print("\nCreating train/test split...")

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

    print(f"Training shape: {X_train_processed.shape}")
    print(f"Test shape: {X_test_processed.shape}")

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

    print("\nGenerating test-set potential outcome predictions...")

    mu1, mu0 = model.predict_potential_outcomes(
        X_test_processed
    )

    predicted_uplift = mu1 - mu0

    print("\nEvaluating uplift ranking...")

    evaluation = evaluate_uplift_model(
        treatment=treatment_test.to_numpy(),
        outcomes=y_test.to_numpy(),
        predicted_uplift=predicted_uplift,
        n_deciles=10,
    )

    print("\nRANDOM FOREST UPLIFT BY DECILE")
    print("=" * 90)

    print(
        evaluation["decile_results"].to_string(
            index=False,
            formatters={
                "treatment_conversion_rate": "{:.4%}".format,
                "control_conversion_rate": "{:.4%}".format,
                "observed_uplift": "{:.4%}".format,
                "mean_predicted_uplift": "{:.4%}".format,
            },
        )
    )

    print("\nRANDOM FOREST OVERALL METRICS")
    print("=" * 55)

    print(f"AUUC: {evaluation['auuc']:.6f}")
    print(
        f"Qini coefficient: "
        f"{evaluation['qini_coefficient']:.6f}"
    )

    print("\nRANDOM FOREST PREDICTION SUMMARY")
    print("=" * 55)

    print(f"Mean uplift: {predicted_uplift.mean():.6f}")
    print(f"Median uplift: {pd.Series(predicted_uplift).median():.6f}")
    print(f"Minimum uplift: {predicted_uplift.min():.6f}")
    print(f"Maximum uplift: {predicted_uplift.max():.6f}")

    print(f"Positive predictions: {(predicted_uplift > 0).sum()}")
    print(f"Negative predictions: {(predicted_uplift < 0).sum()}")
    print(f"Zero predictions: {(predicted_uplift == 0).sum()}")

    print("\nEvaluating existing uplift targeting benchmark...")

    policy_results = evaluate_targeting_policies(
        treatment=treatment_test.to_numpy(),
        outcomes=y_test.to_numpy(),
        predicted_uplift=predicted_uplift,
        targeting_fractions=[
            0.1, 0.2, 0.3, 0.4, 0.5,
            0.6, 0.7, 0.8, 0.9, 1.0,
        ],
        n_simulations=1000,
        random_state=42,
    )

    print("\nEXISTING UPLIFT POLICY BENCHMARK")
    print("=" * 110)
    print(policy_results.to_string(index=False))

    print("\nComparing uplift and treatment-response targeting...")

    strategy_results = evaluate_targeting_strategies(
        treatment=treatment_test.to_numpy(),
        outcomes=y_test.to_numpy(),
        predicted_uplift=predicted_uplift,
        predicted_treatment_response=mu1,
        targeting_fractions=[0.1, 0.2, 0.3, 0.5],
        n_simulations=1000,
        random_state=42,
    )

    print("\nTARGETING STRATEGY COMPARISON")
    print("=" * 110)

    print(
        strategy_results.to_string(
            index=False,
            formatters={
                "targeting_fraction": "{:.0%}".format,
                "estimated_incremental_conversions": "{:.3f}".format,
                "random_mean_incremental_conversions": "{:.3f}".format,
                "random_std_incremental_conversions": "{:.3f}".format,
                "random_2_5_percentile": "{:.3f}".format,
                "random_97_5_percentile": "{:.3f}".format,
                "advantage_vs_random": "{:.3f}".format,
            },
        )
    )

    output_dir = PROJECT_ROOT / "reports" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    decile_path = output_dir / "rf_t_learner_decile_results.csv"
    curve_path = output_dir / "rf_t_learner_uplift_curve.csv"
    policy_path = output_dir / "rf_targeting_policy_comparison.csv"
    strategy_path = output_dir / "rf_targeting_strategy_comparison.csv"

    evaluation["decile_results"].to_csv(decile_path, index=False)
    evaluation["uplift_curve"].to_csv(curve_path, index=False)
    policy_results.to_csv(policy_path, index=False)
    strategy_results.to_csv(strategy_path, index=False)

    print("\nSaved Random Forest evaluation files:")
    print(decile_path)
    print(curve_path)
    print(policy_path)
    print(strategy_path)

    print("\nRandom Forest evaluation completed successfully!")

    return {
        **evaluation,
        "policy_results": policy_results,
        "strategy_results": strategy_results,
        "predicted_uplift": predicted_uplift,
        "predicted_treatment_response": mu1,
        "predicted_control_response": mu0,
    }


if __name__ == "__main__":
    main()
