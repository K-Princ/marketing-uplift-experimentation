
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from uplift_marketing.data.prepare_data import (
    load_raw_data,
    filter_experiment_groups,
    select_features_and_outcomes,
    build_preprocessor,
)
from uplift_marketing.evaluation.uplift_metrics import (
    calculate_uplift_curve,
    calculate_auuc,
    calculate_qini_coefficient,
)
from uplift_marketing.evaluation.training_stability import (
    bootstrap_training_indices,
    calculate_selection_overlap,
)
from uplift_marketing.evaluation.policy_benchmark import (
    _estimate_incremental_conversions,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "hillstrom.csv"
RESULTS_DIR = PROJECT_ROOT / "reports" / "results"

BOOTSTRAP_SEEDS = [42, 21, 7, 100, 2026]
MODEL_RANDOM_STATE = 42
TARGETING_FRACTION = 0.50


def load_experiment_data():
    """Load and prepare the Mens E-Mail vs No E-Mail experiment data."""
    df = load_raw_data(DATA_PATH)
    experiment_df = filter_experiment_groups(df)

    X, treatment, outcomes = select_features_and_outcomes(experiment_df)
    y = outcomes["conversion"]

    return X, treatment, y


def create_fixed_train_test_split(X, treatment, y):
    """Create one fixed, stratified evaluation cohort."""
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

    return (
        X_train,
        X_test,
        treatment_train,
        treatment_test,
        y_train,
        y_test,
    )


def fit_and_predict(
    X_train,
    treatment_train,
    y_train,
    X_test,
    bootstrap_seed,
):
    """
    Bootstrap the training data within treatment/outcome strata.

    The Random Forest random_state remains fixed at 42 across runs.
    Only the bootstrap training sample changes.
    """
    bootstrap_indices = bootstrap_training_indices(
        treatment=treatment_train.to_numpy(),
        outcomes=y_train.to_numpy(),
        random_state=bootstrap_seed,
    )

    X_bootstrap = X_train.iloc[bootstrap_indices]
    treatment_bootstrap = treatment_train.iloc[bootstrap_indices]
    y_bootstrap = y_train.iloc[bootstrap_indices]

    preprocessor = build_preprocessor()

    X_bootstrap_transformed = preprocessor.fit_transform(X_bootstrap)
    X_test_transformed = preprocessor.transform(X_test)

    treatment_values = treatment_bootstrap.to_numpy()
    y_values = y_bootstrap.to_numpy()

    treatment_mask = treatment_values == 1
    control_mask = treatment_values == 0

    treatment_model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=20,
        max_features="sqrt",
        random_state=MODEL_RANDOM_STATE,
        n_jobs=-1,
    )

    control_model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=20,
        max_features="sqrt",
        random_state=MODEL_RANDOM_STATE,
        n_jobs=-1,
    )

    treatment_model.fit(
        X_bootstrap_transformed[treatment_mask],
        y_values[treatment_mask],
    )

    control_model.fit(
        X_bootstrap_transformed[control_mask],
        y_values[control_mask],
    )

    mu1 = treatment_model.predict_proba(X_test_transformed)[:, 1]
    mu0 = control_model.predict_proba(X_test_transformed)[:, 1]

    predicted_uplift = mu1 - mu0

    return predicted_uplift, len(np.unique(bootstrap_indices))


def calculate_policy_advantage(
    treatment,
    outcomes,
    predicted_uplift,
    targeting_fraction=TARGETING_FRACTION,
):
    """Estimate model policy value and its advantage over random targeting."""
    treatment = np.asarray(treatment)
    outcomes = np.asarray(outcomes)
    predicted_uplift = np.asarray(predicted_uplift)

    n_customers = len(treatment)
    n_selected = max(1, int(np.ceil(n_customers * targeting_fraction)))

    ranking = np.argsort(-predicted_uplift, kind="mergesort")
    selected_indices = ranking[:n_selected]

    treatment_probability = 0.50

    model_value = _estimate_incremental_conversions(
        treatment,
        outcomes,
        selected_indices,
        treatment_probability,
    )

    full_sample_ate = _estimate_incremental_conversions(
        treatment,
        outcomes,
        np.arange(n_customers),
        treatment_probability,
    )

    random_expected_value = targeting_fraction * full_sample_ate

    return {
        "customers_selected": n_selected,
        "model_incremental_conversions": model_value,
        "random_expected_incremental_conversions": random_expected_value,
        "policy_advantage": model_value - random_expected_value,
    }


def run_experiment():
    """Run the fixed-cohort training-sample sensitivity experiment."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X, treatment, y = load_experiment_data()

    (
        X_train,
        X_test,
        treatment_train,
        treatment_test,
        y_train,
        y_test,
    ) = create_fixed_train_test_split(X, treatment, y)

    print("=" * 72)
    print("FIXED-COHORT TRAINING-SAMPLE SENSITIVITY")
    print("=" * 72)
    print(f"Training pool: {len(X_train):,}")
    print(f"Fixed test cohort: {len(X_test):,}")
    print(f"Test conversions: {int(y_test.sum()):,}")
    print(f"Fixed Random Forest random_state: {MODEL_RANDOM_STATE}")
    print(f"Bootstrap seeds: {BOOTSTRAP_SEEDS}")
    print()

    treatment_test_array = treatment_test.to_numpy()
    y_test_array = y_test.to_numpy()

    predictions_by_seed = {}
    result_rows = []

    for seed in BOOTSTRAP_SEEDS:
        predicted_uplift, unique_training_rows = fit_and_predict(
            X_train=X_train,
            treatment_train=treatment_train,
            y_train=y_train,
            X_test=X_test,
            bootstrap_seed=seed,
        )

        predictions_by_seed[str(seed)] = predicted_uplift

        uplift_curve = calculate_uplift_curve(
            treatment_test_array,
            y_test_array,
            predicted_uplift,
        )

        auuc = calculate_auuc(uplift_curve)
        qini = calculate_qini_coefficient(uplift_curve)

        policy_results = calculate_policy_advantage(
            treatment=treatment_test_array,
            outcomes=y_test_array,
            predicted_uplift=predicted_uplift,
        )

        test_ate = (
            y_test_array[treatment_test_array == 1].mean()
            - y_test_array[treatment_test_array == 0].mean()
        )

        result_rows.append(
            {
                "bootstrap_seed": seed,
                "model_random_state": MODEL_RANDOM_STATE,
                "training_rows": len(X_train),
                "unique_bootstrap_training_rows": unique_training_rows,
                "test_customers": len(X_test),
                "test_conversions": int(y_test.sum()),
                "test_ate": test_ate,
                "auuc": auuc,
                "qini": qini,
                "customers_selected": policy_results["customers_selected"],
                "model_incremental_conversions": (
                    policy_results["model_incremental_conversions"]
                ),
                "random_expected_incremental_conversions": (
                    policy_results[
                        "random_expected_incremental_conversions"
                    ]
                ),
                "policy_advantage": policy_results["policy_advantage"],
                "mean_predicted_uplift": float(predicted_uplift.mean()),
                "median_predicted_uplift": float(
                    np.median(predicted_uplift)
                ),
            }
        )

        print(
            f"Bootstrap seed {seed:>4}: "
            f"AUUC={auuc:.6f}, "
            f"Qini={qini:.6f}, "
            f"50% policy advantage="
            f"{policy_results['policy_advantage']:+.3f}"
        )

    results_df = pd.DataFrame(result_rows)

    summary_columns = [
        "test_ate",
        "auuc",
        "qini",
        "model_incremental_conversions",
        "random_expected_incremental_conversions",
        "policy_advantage",
        "mean_predicted_uplift",
        "median_predicted_uplift",
    ]

    summary_df = (
        results_df[summary_columns]
        .agg(["mean", "std", "min", "max"])
        .T
        .reset_index()
        .rename(columns={"index": "metric"})
    )

    overlap_df = calculate_selection_overlap(
        predictions_by_model=predictions_by_seed,
        targeting_fractions=(0.10, 0.20, 0.50),
    )

    predictions_df = pd.DataFrame(
        {
            "test_row_position": np.arange(len(X_test)),
            "treatment": treatment_test_array,
            "conversion": y_test_array,
            **{
                f"uplift_seed_{seed}": predictions
                for seed, predictions in predictions_by_seed.items()
            },
        }
    )

    results_path = (
        RESULTS_DIR / "rf_fixed_cohort_sample_sensitivity.csv"
    )
    summary_path = (
        RESULTS_DIR / "rf_fixed_cohort_sample_sensitivity_summary.csv"
    )
    overlap_path = (
        RESULTS_DIR / "rf_fixed_cohort_sample_sensitivity_overlap.csv"
    )
    predictions_path = (
        RESULTS_DIR / "rf_fixed_cohort_sample_sensitivity_predictions.csv"
    )

    results_df.to_csv(results_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    overlap_df.to_csv(overlap_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)

    print()
    print("=" * 72)
    print("SUMMARY")
    print("=" * 72)
    print(summary_df.to_string(index=False))

    print()
    print("=" * 72)
    print("PAIRWISE CUSTOMER SELECTION OVERLAP")
    print("=" * 72)
    print(overlap_df.to_string(index=False))

    print()
    print("Saved results:")
    print(results_path)
    print(summary_path)
    print(overlap_path)
    print(predictions_path)


if __name__ == "__main__":
    run_experiment()
