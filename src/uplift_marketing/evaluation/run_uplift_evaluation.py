
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split

from uplift_marketing.data.prepare_data import (
    load_raw_data,
    filter_experiment_groups,
    select_features_and_outcomes,
    build_preprocessor,
)

from uplift_marketing.modeling.t_learner import TLearner

from uplift_marketing.evaluation.uplift_metrics import (
    evaluate_uplift_model,
)

from uplift_marketing.evaluation.policy_benchmark import (
    evaluate_targeting_policies,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "hillstrom.csv"


def main():
    print("Loading Hillstrom dataset...")

    df = load_raw_data(DATA_PATH)

    print("Filtering experiment groups...")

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

    print(f"Transformed training shape: {X_train_processed.shape}")
    print(f"Transformed test shape: {X_test_processed.shape}")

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

    print("T-Learner training completed.")

    print("\nGenerating test-set uplift predictions...")

    predicted_uplift = model.predict_uplift(X_test_processed)

    print("\nEvaluating uplift ranking...")

    evaluation = evaluate_uplift_model(
        treatment=treatment_test.to_numpy(),
        outcomes=y_test.to_numpy(),
        predicted_uplift=predicted_uplift,
        n_deciles=10,
    )

    decile_results = evaluation["decile_results"]
    uplift_curve = evaluation["uplift_curve"]

    print("\nUPLIFT BY DECILE")
    print("=" * 90)

    print(
        decile_results.to_string(
            index=False,
            formatters={
                "treatment_conversion_rate": "{:.4%}".format,
                "control_conversion_rate": "{:.4%}".format,
                "observed_uplift": "{:.4%}".format,
                "mean_predicted_uplift": "{:.4%}".format,
            },
        )
    )

    print("\nOVERALL UPLIFT METRICS")
    print("=" * 55)

    print(f"AUUC: {evaluation['auuc']:.6f}")
    print(f"Qini coefficient: {evaluation['qini_coefficient']:.6f}")

    print("\nPREDICTED UPLIFT SUMMARY")
    print("=" * 55)

    print(f"Mean predicted uplift: {predicted_uplift.mean():.6f}")
    print(
        f"Median predicted uplift: "
        f"{pd.Series(predicted_uplift).median():.6f}"
    )
    print(f"Minimum predicted uplift: {predicted_uplift.min():.6f}")
    print(f"Maximum predicted uplift: {predicted_uplift.max():.6f}")

    positive_count = (predicted_uplift > 0).sum()
    negative_count = (predicted_uplift < 0).sum()
    zero_count = (predicted_uplift == 0).sum()

    print(f"Positive predictions: {positive_count}")
    print(f"Negative predictions: {negative_count}")
    print(f"Zero predictions: {zero_count}")

    print("\nEvaluating model-based vs random targeting...")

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

    print("\nTARGETING POLICY COMPARISON")
    print("=" * 110)

    print(
        policy_results.to_string(
            index=False,
            formatters={
                "targeting_fraction": "{:.0%}".format,
                "model_incremental_conversions": "{:.3f}".format,
                "random_mean_incremental_conversions": "{:.3f}".format,
                "random_std_incremental_conversions": "{:.3f}".format,
                "random_2_5_percentile": "{:.3f}".format,
                "random_97_5_percentile": "{:.3f}".format,
                "model_minus_random_mean": "{:.3f}".format,
            },
        )
    )

    output_dir = PROJECT_ROOT / "reports" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    decile_path = output_dir / "t_learner_decile_results.csv"
    curve_path = output_dir / "t_learner_uplift_curve.csv"
    policy_path = output_dir / "targeting_policy_comparison.csv"

    decile_results.to_csv(decile_path, index=False)
    uplift_curve.to_csv(curve_path, index=False)
    policy_results.to_csv(policy_path, index=False)

    print("\nSaved evaluation files:")
    print(decile_path)
    print(curve_path)
    print(policy_path)

    print("\nUplift evaluation completed successfully!")

    return {
        **evaluation,
        "policy_results": policy_results,
    }


if __name__ == "__main__":
    main()
