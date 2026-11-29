
from pathlib import Path

from uplift_marketing.data.prepare_data import (
    load_raw_data,
    filter_experiment_groups,
    select_features_and_outcomes,
)
from uplift_marketing.evaluation.baseline import (
    calculate_all_outcomes,
    apply_bonferroni_correction,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "hillstrom.csv"


def main():
    print("Loading dataset...")
    df = load_raw_data(DATA_PATH)

    print("Selecting experiment groups...")
    experiment_df = filter_experiment_groups(df)

    _, treatment, outcomes = select_features_and_outcomes(experiment_df)

    print("Calculating baseline treatment effects...")
    raw_results = calculate_all_outcomes(outcomes, treatment)

    print("Applying Bonferroni multiple-testing correction...")
    results = apply_bonferroni_correction(raw_results, alpha=0.05)

    number_of_tests = len(results)
    corrected_alpha = 0.05 / number_of_tests

    print("\nBASELINE TREATMENT EFFECT RESULTS")
    print("=" * 65)
    print(f"Number of outcomes tested: {number_of_tests}")
    print(f"Family-wise significance level: 0.05")
    print(f"Bonferroni per-test significance threshold: {corrected_alpha:.6f}")

    for outcome_name, result in results.items():
        print(f"\nOutcome: {outcome_name}")
        print("-" * 65)

        print(f"Treatment mean: {result['treatment_mean']:.6f}")
        print(f"Control mean:   {result['control_mean']:.6f}")
        print(f"ATE:            {result['ate']:.6f}")

        if outcome_name in ["conversion", "visit"]:
            print(f"ATE percentage points: {result['ate'] * 100:.4f}")
        elif outcome_name == "spend":
            print(f"ATE dollars per customer: ${result['ate']:.4f}")

        print(
            "Unadjusted 95% confidence interval: "
            f"[{result['ci_lower']:.6f}, {result['ci_upper']:.6f}]"
        )
        print(f"Confidence interval method: {result['ci_method']}")
        print(f"Statistical test: {result['test_name']}")
        print(f"Test statistic: {result['test_statistic']:.4f}")

        print(f"Raw p-value: {result['raw_p_value']:.6e}")
        print(
            "Bonferroni-adjusted p-value: "
            f"{result['adjusted_p_value']:.6e}"
        )

        print(f"Treatment count: {result['treatment_count']}")
        print(f"Control count:   {result['control_count']}")

        if result["significant_after_correction"]:
            print(
                "Result: Statistically significant after "
                "Bonferroni correction at family-wise alpha = 0.05."
            )
        else:
            print(
                "Result: Not statistically significant after "
                "Bonferroni correction at family-wise alpha = 0.05."
            )

    print("\nBaseline analysis completed successfully!")


if __name__ == "__main__":
    main()
