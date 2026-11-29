
import numpy as np
import pandas as pd


def _validate_uplift_inputs(
    treatment,
    outcomes,
    predicted_uplift,
):
    """Validate treatment, outcome, and predicted uplift inputs."""
    treatment = np.asarray(treatment)
    outcomes = np.asarray(outcomes)
    predicted_uplift = np.asarray(predicted_uplift, dtype=float)

    if not (
        len(treatment) == len(outcomes) == len(predicted_uplift)
    ):
        raise ValueError(
            "Treatment, outcomes, and predicted uplift must have equal lengths."
        )

    if len(treatment) == 0:
        raise ValueError("Evaluation data must not be empty.")

    if pd.isna(treatment).any() or pd.isna(outcomes).any():
        raise ValueError(
            "Treatment and outcomes must not contain missing values."
        )

    if not np.isin(treatment, [0, 1]).all():
        raise ValueError("Treatment must contain only 0 and 1.")

    if not np.isin(outcomes, [0, 1]).all():
        raise ValueError("Binary outcomes must contain only 0 and 1.")

    if not np.isfinite(predicted_uplift).all():
        raise ValueError(
            "Predicted uplift must contain only finite numeric values."
        )

    if not np.any(treatment == 1):
        raise ValueError("Evaluation data must contain treatment customers.")

    if not np.any(treatment == 0):
        raise ValueError("Evaluation data must contain control customers.")

    return (
        treatment.astype(int),
        outcomes.astype(int),
        predicted_uplift,
    )


def calculate_uplift_by_decile(
    treatment,
    outcomes,
    predicted_uplift,
    n_deciles=10,
):
    """
    Calculate observed treatment-control conversion differences by decile.

    Decile 1 contains customers with the highest predicted uplift.
    """
    treatment, outcomes, predicted_uplift = _validate_uplift_inputs(
        treatment,
        outcomes,
        predicted_uplift,
    )

    if not isinstance(n_deciles, int) or isinstance(n_deciles, bool) or n_deciles < 1:
        raise ValueError("n_deciles must be a positive integer.")

    if n_deciles > len(treatment):
        raise ValueError(
            "n_deciles cannot exceed the number of evaluation customers."
        )

    df = pd.DataFrame(
        {
            "treatment": treatment,
            "outcome": outcomes,
            "predicted_uplift": predicted_uplift,
        }
    )

    df = df.sort_values(
        "predicted_uplift",
        ascending=False,
        kind="mergesort",
    ).reset_index(drop=True)

    positions = np.array_split(
        np.arange(len(df)),
        n_deciles,
    )

    df["decile"] = 0

    for decile_number, indices in enumerate(positions, start=1):
        df.loc[indices, "decile"] = decile_number

    rows = []

    for decile_number, group in df.groupby("decile", sort=True):
        treatment_group = group[group["treatment"] == 1]
        control_group = group[group["treatment"] == 0]

        treatment_count = len(treatment_group)
        control_count = len(control_group)

        treatment_rate = (
            treatment_group["outcome"].mean()
            if treatment_count > 0
            else np.nan
        )

        control_rate = (
            control_group["outcome"].mean()
            if control_count > 0
            else np.nan
        )

        observed_uplift = (
            treatment_rate - control_rate
            if treatment_count > 0 and control_count > 0
            else np.nan
        )

        rows.append(
            {
                "decile": int(decile_number),
                "customers": int(len(group)),
                "treatment_count": int(treatment_count),
                "control_count": int(control_count),
                "treatment_conversion_rate": float(treatment_rate),
                "control_conversion_rate": float(control_rate),
                "observed_uplift": float(observed_uplift),
                "mean_predicted_uplift": float(
                    group["predicted_uplift"].mean()
                ),
            }
        )

    return pd.DataFrame(rows)


def calculate_uplift_curve(
    treatment,
    outcomes,
    predicted_uplift,
):
    """
    Calculate the cumulative uplift-gain curve.

    Customers are ranked by predicted uplift, highest first.

    At each prefix:
        gain = cumulative treatment conversions
               - cumulative treatment count
                 * overall control conversion rate

    The overall control conversion rate is fixed across all prefixes.
    """
    treatment, outcomes, predicted_uplift = _validate_uplift_inputs(
        treatment,
        outcomes,
        predicted_uplift,
    )

    df = pd.DataFrame(
        {
            "treatment": treatment,
            "outcome": outcomes,
            "predicted_uplift": predicted_uplift,
        }
    )

    df = df.sort_values(
        "predicted_uplift",
        ascending=False,
        kind="mergesort",
    ).reset_index(drop=True)

    overall_control_rate = outcomes[treatment == 0].mean()

    df["cumulative_customers"] = np.arange(1, len(df) + 1)

    df["cumulative_fraction_targeted"] = (
        df["cumulative_customers"] / len(df)
    )

    df["cumulative_treatment_count"] = (
        df["treatment"].eq(1).cumsum()
    )

    df["cumulative_treatment_conversions"] = (
        ((df["treatment"] == 1) & (df["outcome"] == 1)).cumsum()
    )

    gain = (
        df["cumulative_treatment_conversions"].to_numpy()
        - df["cumulative_treatment_count"].to_numpy()
        * overall_control_rate
    )

    x_values = np.concatenate(
        ([0.0], df["cumulative_fraction_targeted"].to_numpy())
    )

    gain_values = np.concatenate(
        ([0.0], gain.astype(float))
    )

    random_gain = x_values * gain_values[-1]

    return pd.DataFrame(
        {
            "fraction_targeted": x_values,
            "cumulative_gain": gain_values,
            "random_gain": random_gain,
        }
    )


def calculate_auuc(uplift_curve):
    """Calculate area under the cumulative uplift-gain curve."""
    required_columns = {
        "fraction_targeted",
        "cumulative_gain",
    }

    if not required_columns.issubset(uplift_curve.columns):
        raise ValueError(
            f"Uplift curve must contain columns: {sorted(required_columns)}"
        )

    x = uplift_curve["fraction_targeted"].to_numpy(dtype=float)
    y = uplift_curve["cumulative_gain"].to_numpy(dtype=float)

    if len(x) < 2:
        raise ValueError("Uplift curve must contain at least two points.")

    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Uplift curve must contain finite values.")

    if np.any(np.diff(x) < 0):
        raise ValueError(
            "fraction_targeted must be sorted in ascending order."
        )

    return float(np.trapezoid(y, x))


def calculate_qini_coefficient(uplift_curve):
    """Calculate area between model gain and random-targeting baseline."""
    required_columns = {
        "fraction_targeted",
        "cumulative_gain",
        "random_gain",
    }

    if not required_columns.issubset(uplift_curve.columns):
        raise ValueError(
            f"Uplift curve must contain columns: {sorted(required_columns)}"
        )

    x = uplift_curve["fraction_targeted"].to_numpy(dtype=float)
    gain = uplift_curve["cumulative_gain"].to_numpy(dtype=float)
    random_gain = uplift_curve["random_gain"].to_numpy(dtype=float)

    if len(x) < 2:
        raise ValueError("Uplift curve must contain at least two points.")

    if not (
        np.isfinite(x).all()
        and np.isfinite(gain).all()
        and np.isfinite(random_gain).all()
    ):
        raise ValueError("Uplift curve must contain finite values.")

    if np.any(np.diff(x) < 0):
        raise ValueError(
            "fraction_targeted must be sorted in ascending order."
        )

    return float(np.trapezoid(gain - random_gain, x))


def evaluate_uplift_model(
    treatment,
    outcomes,
    predicted_uplift,
    n_deciles=10,
):
    """Calculate the main uplift evaluation outputs."""
    treatment, outcomes, predicted_uplift = _validate_uplift_inputs(
        treatment,
        outcomes,
        predicted_uplift,
    )

    decile_results = calculate_uplift_by_decile(
        treatment,
        outcomes,
        predicted_uplift,
        n_deciles=n_deciles,
    )

    uplift_curve = calculate_uplift_curve(
        treatment,
        outcomes,
        predicted_uplift,
    )

    return {
        "decile_results": decile_results,
        "uplift_curve": uplift_curve,
        "auuc": calculate_auuc(uplift_curve),
        "qini_coefficient": calculate_qini_coefficient(uplift_curve),
    }
