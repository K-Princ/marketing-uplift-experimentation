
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

from uplift_marketing.modeling.rf_t_learner import (
    RandomForestTLearner,
)

from uplift_marketing.evaluation.uplift_metrics import (
    evaluate_uplift_model,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "hillstrom.csv"

OUTPUT_DIR = PROJECT_ROOT / "reports" / "results"

RANDOM_SEEDS = [42, 21, 7, 100, 2026]

MODEL_PARAMS = {
    "n_estimators": 300,
    "min_samples_leaf": 20,
    "max_features": "sqrt",
    "random_state": 42,
    "n_jobs": -1,
}

TARGETING_FRACTION = 0.50

# Working assumption based on the approximately balanced experiment arms.
# Verify the exact assignment probability from the experiment documentation.
TREATMENT_PROBABILITY = 0.50


def calculate_policy_advantage(
    treatment,
    outcomes,
    predicted_uplift,
    targeting_fraction=TARGETING_FRACTION,
    treatment_probability=TREATMENT_PROBABILITY,
):
    """
    Estimate the model policy advantage over expected random targeting.

    Uses inverse-propensity weighting with an explicitly supplied
    treatment assignment probability.
    """
    treatment = np.asarray(treatment, dtype=int)
    outcomes = np.asarray(outcomes, dtype=int)
    predicted_uplift = np.asarray(predicted_uplift, dtype=float)

    n_customers = len(treatment)

    if not (
        len(outcomes) == n_customers
        and len(predicted_uplift) == n_customers
    ):
        raise ValueError("Policy evaluation inputs must have equal lengths.")

    n_selected = max(
        1,
        int(np.ceil(n_customers * targeting_fraction)),
    )

    ranking = np.argsort(
        -predicted_uplift,
        kind="mergesort",
    )

    selected_indices = ranking[:n_selected]

    contributions = (
        treatment * outcomes / treatment_probability
        - (1 - treatment)
        * outcomes
        / (1 - treatment_probability)
    )

    model_policy_value = float(
        contributions[selected_indices].sum()
    )

    overall_value = float(contributions.sum())

    actual_fraction = n_selected / n_customers

    random_expected_value = actual_fraction * overall_value

    return {
        "customers_selected": n_selected,
        "model_incremental_conversions": model_policy_value,
        "random_expected_incremental_conversions": random_expected_value,
        "model_advantage": model_policy_value - random_expected_value,
    }


def run_single_experiment(X, treatment, y, seed):
    """
    Train and evaluate one Random Forest T-Learner using one split seed.
    """
    print("\n" + "=" * 75)
    print(f"RUNNING EXPERIMENT WITH RANDOM SEED: {seed}")
    print("=" * 75)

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
        random_state=seed,
        stratify=treatment,
    )

    print(f"Training customers: {len(X_train)}")
    print(f"Test customers: {len(X_test)}")

    preprocessor = build_preprocessor()

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    model_params = MODEL_PARAMS.copy()

    # Use the run seed for both the split and model random state.
    model_params["random_state"] = seed

    model = RandomForestTLearner(
        model_params=model_params,
    )

    model.fit(
        X_train_processed,
        treatment_train,
        y_train,
    )

    predicted_uplift = model.predict_uplift(
        X_test_processed,
    )

    evaluation = evaluate_uplift_model(
        treatment=treatment_test.to_numpy(),
        outcomes=y_test.to_numpy(),
        predicted_uplift=predicted_uplift,
        n_deciles=10,
    )

    policy = calculate_policy_advantage(
        treatment=treatment_test.to_numpy(),
        outcomes=y_test.to_numpy(),
        predicted_uplift=predicted_uplift,
    )

    treatment_array = treatment_test.to_numpy()
    outcome_array = y_test.to_numpy()

    treatment_rate = float(
        outcome_array[treatment_array == 1].mean()
    )

    control_rate = float(
        outcome_array[treatment_array == 0].mean()
    )

    observed_ate = treatment_rate - control_rate

    result = {
        "random_seed": seed,
        "training_customers": len(X_train),
        "test_customers": len(X_test),
        "test_conversions": int(outcome_array.sum()),
        "treatment_conversion_rate": treatment_rate,
        "control_conversion_rate": control_rate,
        "observed_test_ate": observed_ate,
        "auuc": float(evaluation["auuc"]),
        "qini_coefficient": float(evaluation["qini_coefficient"]),
        "customers_selected": policy["customers_selected"],
        "model_incremental_conversions": policy[
            "model_incremental_conversions"
        ],
        "random_expected_incremental_conversions": policy[
            "random_expected_incremental_conversions"
        ],
        "model_advantage": policy["model_advantage"],
        "mean_predicted_uplift": float(predicted_uplift.mean()),
        "median_predicted_uplift": float(np.median(predicted_uplift)),
    }

    print(f"Test conversions: {result['test_conversions']}")
    print(f"Observed test ATE: {observed_ate:.6f}")
    print(f"AUUC: {result['auuc']:.6f}")
    print(f"Qini: {result['qini_coefficient']:.6f}")
    print(
        "50% targeting model advantage: "
        f"{result['model_advantage']:.3f}"
    )

    return result


def main():
    print("Loading Hillstrom dataset...")

    df = load_raw_data(DATA_PATH)
    experiment_df = filter_experiment_groups(df)

    X, treatment, outcomes = select_features_and_outcomes(
        experiment_df,
    )

    y = outcomes["conversion"]

    print(f"Total experiment customers: {len(X)}")
    print(f"Random seeds: {RANDOM_SEEDS}")

    results = []

    for seed in RANDOM_SEEDS:
        result = run_single_experiment(
            X=X,
            treatment=treatment,
            y=y,
            seed=seed,
        )

        results.append(result)

    results_df = pd.DataFrame(results)

    summary_columns = [
        "observed_test_ate",
        "auuc",
        "qini_coefficient",
        "model_incremental_conversions",
        "random_expected_incremental_conversions",
        "model_advantage",
        "mean_predicted_uplift",
    ]

    summary_df = results_df[summary_columns].agg(
        ["mean", "std", "min", "max"],
    ).T

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_path = OUTPUT_DIR / "rf_repeated_training_results.csv"
    summary_path = OUTPUT_DIR / "rf_repeated_training_summary.csv"

    results_df.to_csv(results_path, index=False)
    summary_df.to_csv(summary_path)

    print("\n" + "=" * 85)
    print("REPEATED RANDOM FOREST TRAINING RESULTS")
    print("=" * 85)

    print(
        results_df.to_string(
            index=False,
            formatters={
                "treatment_conversion_rate": "{:.4%}".format,
                "control_conversion_rate": "{:.4%}".format,
                "observed_test_ate": "{:.4%}".format,
                "auuc": "{:.4f}".format,
                "qini_coefficient": "{:.4f}".format,
                "model_incremental_conversions": "{:.3f}".format,
                "random_expected_incremental_conversions": "{:.3f}".format,
                "model_advantage": "{:.3f}".format,
                "mean_predicted_uplift": "{:.6f}".format,
                "median_predicted_uplift": "{:.6f}".format,
            },
        )
    )

    print("\nREPEATED TRAINING SUMMARY")
    print("=" * 65)
    print(summary_df.to_string(float_format=lambda value: f"{value:.6f}"))

    print("\nSaved results:")
    print(results_path)
    print(summary_path)

    print("\nRepeated training evaluation completed successfully!")

    return results_df, summary_df


if __name__ == "__main__":
    main()
