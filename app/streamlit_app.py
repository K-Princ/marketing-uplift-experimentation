
"""Streamlit dashboard for marketing uplift modeling."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


# ---------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from uplift_marketing.modeling.predict_uplift import (
    load_inference_artifacts,
    predict_customer_uplift,
)


st.set_page_config(
    page_title="Marketing Uplift Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


FEATURE_COLUMNS = [
    "recency",
    "history",
    "mens",
    "womens",
    "newbie",
    "history_segment",
    "zip_code",
    "channel",
]


# ---------------------------------------------------------
# MODEL LOADING
# ---------------------------------------------------------

@st.cache_resource
def load_model_artifacts():
    """Load model artifacts once and cache them."""
    return load_inference_artifacts()


# ---------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------

def render_sidebar():
    """Render dashboard navigation."""

    st.sidebar.title("Marketing Uplift")

    st.sidebar.caption(
        "Experimentation & Prediction"
    )

    st.sidebar.divider()

    page = st.sidebar.radio(
        "Navigation",
        [
            "Project Overview",
            "Single Customer Prediction",
            "Batch Customer Prediction",
            "Business Impact Analysis",
            "Model Information",
        ],
    )

    st.sidebar.divider()

    st.sidebar.caption(
        "Experimental model demonstration"
    )

    return page


# ---------------------------------------------------------
# PROJECT OVERVIEW
# ---------------------------------------------------------

def render_overview():
    """Render project overview."""

    st.title("Marketing Uplift Modeling Dashboard")

    st.markdown(
        """
        Estimate the incremental impact of marketing email
        campaigns on customer conversion.

        Unlike traditional propensity models, uplift modeling
        estimates how a customer's conversion probability may
        change when they receive a marketing treatment.
        """
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Training customers",
        "42,613",
    )

    col2.metric(
        "Original features",
        "8",
    )

    col3.metric(
        "Model",
        "Random Forest",
    )

    st.subheader("Experiment design")

    exp1, exp2 = st.columns(2)

    with exp1:
        st.markdown(
            """
            **Treatment group**

            Mens E-Mail

            **Control group**

            No E-Mail
            """
        )

    with exp2:
        st.markdown(
            """
            **Primary outcome**

            Conversion

            **Secondary outcomes**

            Visit and spend
            """
        )

    st.divider()

    st.subheader("How uplift is calculated")

    st.latex(
        r"\text{Uplift}(x) = \hat{\mu}_1(x) - \hat{\mu}_0(x)"
    )

    st.markdown(
        """
        - **μ₁:** Predicted conversion probability under email treatment.
        - **μ₀:** Predicted conversion probability without email treatment.
        """
    )

    st.info(
        "These are model-estimated conditional effects, "
        "not guaranteed individual customer outcomes."
    )

    st.divider()

    st.subheader("Project technology stack")

    st.markdown(
        """
        - Python and Pandas
        - Scikit-learn and Random Forest
        - Causal inference and uplift modeling
        - FastAPI for model serving
        - Streamlit for the interactive dashboard
        - Pytest for automated testing
        """
    )


# ---------------------------------------------------------
# SINGLE CUSTOMER PREDICTION
# ---------------------------------------------------------

def render_single_prediction(artifacts):
    """Render single-customer prediction interface."""

    st.title("Single Customer Prediction")

    st.markdown(
        """
        Enter customer information to estimate the difference
        between conversion probability under email treatment
        and no-email control.
        """
    )

    st.divider()

    with st.form("customer_prediction_form"):

        st.subheader("Customer information")

        col1, col2 = st.columns(2)

        with col1:

            recency = st.number_input(
                "Recency (months)",
                min_value=0.0,
                value=2.0,
                step=1.0,
            )

            history = st.number_input(
                "Historical spend ($)",
                min_value=0.0,
                value=727.63,
                step=10.0,
            )

            mens = st.selectbox(
                "Past mens purchase",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No",
            )

            womens = st.selectbox(
                "Past womens purchase",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No",
            )

            newbie = st.selectbox(
                "New customer",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No",
            )

        with col2:

            history_segment = st.selectbox(
                "Historical spend segment",
                [
                    "1) $0 - $100",
                    "2) $100 - $200",
                    "3) $200 - $350",
                    "4) $350 - $500",
                    "5) $500 - $750",
                    "6) $750 - $1,000",
                    "7) $1,000 +",
                ],
            )

            zip_code = st.selectbox(
                "Zip code category",
                [
                    "Urban",
                    "Surburban",
                    "Rural",
                ],
            )

            channel = st.selectbox(
                "Marketing channel",
                [
                    "Web",
                    "Phone",
                    "Multichannel",
                ],
            )

        submitted = st.form_submit_button(
            "Predict Customer Uplift",
            type="primary",
            use_container_width=True,
        )

    if submitted:

        customer = pd.DataFrame(
            [
                {
                    "recency": recency,
                    "history": history,
                    "mens": mens,
                    "womens": womens,
                    "newbie": newbie,
                    "history_segment": history_segment,
                    "zip_code": zip_code,
                    "channel": channel,
                }
            ]
        )

        try:

            predictions = predict_customer_uplift(
                customer,
                artifacts,
            )

            result = predictions.iloc[0]

            probability_treatment = float(
                result["predicted_conversion_if_emailed"]
            )

            probability_control = float(
                result["predicted_conversion_if_not_emailed"]
            )

            uplift = float(
                result["estimated_uplift"]
            )

            st.divider()

            st.subheader("Prediction results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Conversion if emailed",
                f"{probability_treatment:.2%}",
            )

            col2.metric(
                "Conversion without email",
                f"{probability_control:.2%}",
            )

            col3.metric(
                "Estimated uplift",
                f"{uplift:+.2%}",
            )

            if uplift > 0:

                st.success(
                    "Model suggestion: Consider targeting this customer."
                )

            else:

                st.warning(
                    "Model suggestion: Do not target based on "
                    "the current uplift estimate."
                )

            comparison = pd.DataFrame(
                {
                    "Scenario": [
                        "Mens E-Mail",
                        "No E-Mail",
                    ],
                    "Predicted conversion probability": [
                        probability_treatment,
                        probability_control,
                    ],
                }
            )

            st.bar_chart(
                comparison.set_index("Scenario"),
                horizontal=True,
            )

            st.caption(
                "This is an experimental model-based suggestion. "
                "It does not account for campaign costs, treatment "
                "capacity, or prediction uncertainty."
            )

        except (ValueError, TypeError) as exc:

            st.error(
                f"Prediction input error: {exc}"
            )


# ---------------------------------------------------------
# BATCH CSV VALIDATION
# ---------------------------------------------------------

def validate_batch_csv(data):
    """Validate uploaded customer CSV structure."""

    if data.empty:
        raise ValueError("The uploaded CSV contains no customer records.")

    if not data.columns.is_unique:
        raise ValueError("The CSV contains duplicate column names.")

    if "customer_id" in data.columns:
        customer_ids = data["customer_id"].copy()
        features = data.drop(columns=["customer_id"])
    else:
        customer_ids = pd.Series(
            [f"Customer_{i + 1}" for i in range(len(data))],
            name="customer_id",
        )
        features = data.copy()

    missing_columns = [
        column
        for column in FEATURE_COLUMNS
        if column not in features.columns
    ]

    unexpected_columns = [
        column
        for column in features.columns
        if column not in FEATURE_COLUMNS
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if unexpected_columns:
        raise ValueError(
            f"Unexpected columns: {unexpected_columns}. "
            "Only the eight model features and optional customer_id "
            "are accepted."
        )

    if customer_ids.isna().any():
        raise ValueError("customer_id cannot contain missing values.")

    if customer_ids.astype(str).str.strip().eq("").any():
        raise ValueError("customer_id cannot contain empty values.")

    features = features.loc[:, FEATURE_COLUMNS].copy()

    return customer_ids.astype(str), features


# ---------------------------------------------------------
# BATCH CUSTOMER PREDICTION
# ---------------------------------------------------------

def render_batch_prediction(artifacts):
    """Render batch customer prediction interface."""

    st.title("Batch Customer Prediction")

    st.markdown(
        """
        Upload a CSV file containing customer features.
        The model will estimate treatment and control conversion
        probabilities, calculate uplift, and rank customers
        by their estimated uplift.
        """
    )

    st.info(
        "Required columns: recency, history, mens, womens, newbie, "
        "history_segment, zip_code, channel. An optional customer_id "
        "column is supported."
    )

    st.subheader("Upload customer data")

    uploaded_file = st.file_uploader(
        "Choose a customer CSV file",
        type=["csv"],
        help="Upload a CSV containing the eight required customer features.",
    )

    if uploaded_file is None:
        st.caption(
            "Upload a CSV file to preview and score customers."
        )
        return

    try:

        uploaded_file.seek(0)

        data = pd.read_csv(uploaded_file)

        customer_ids, features = validate_batch_csv(data)

        st.success(
            f"CSV loaded successfully: {len(features):,} customers."
        )

        st.subheader("Customer data preview")

        preview = features.copy()
        preview.insert(0, "customer_id", customer_ids.values)

        st.dataframe(
            preview.head(10),
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            f"Showing up to 10 of {len(features):,} customer records."
        )

        if st.button(
            "Generate Batch Predictions",
            type="primary",
            use_container_width=True,
        ):

            with st.spinner(
                "Generating uplift predictions..."
            ):

                predictions = predict_customer_uplift(
                    features,
                    artifacts,
                )

                results = pd.concat(
                    [
                        customer_ids.reset_index(drop=True),
                        predictions.reset_index(drop=True),
                    ],
                    axis=1,
                )

                results.insert(
                    0,
                    "source_row",
                    np.arange(1, len(results) + 1),
                )

                results = results.sort_values(
                    by="estimated_uplift",
                    ascending=False,
                ).reset_index(drop=True)

                results.insert(
                    0,
                    "uplift_rank",
                    np.arange(1, len(results) + 1),
                )

                results["uplift_percentage_points"] = (
                    results["estimated_uplift"] * 100
                )

                st.session_state["batch_predictions"] = results

                st.session_state["batch_customer_count"] = len(features)

        if "batch_predictions" in st.session_state:

            results = st.session_state["batch_predictions"]

            if len(results) != len(features):
                st.info(
                    "The displayed results belong to a previous upload. "
                    "Generate predictions again for the current file."
                )
                return

            st.divider()

            st.subheader("Batch prediction summary")

            positive_count = int(
                (results["estimated_uplift"] > 0).sum()
            )

            negative_count = int(
                (results["estimated_uplift"] <= 0).sum()
            )

            best_uplift = float(
                results["estimated_uplift"].max()
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Customers scored",
                f"{len(results):,}",
            )

            col2.metric(
                "Positive estimated uplift",
                f"{positive_count:,}",
            )

            col3.metric(
                "Non-positive estimated uplift",
                f"{negative_count:,}",
            )

            st.subheader("Ranked customer predictions")

            st.dataframe(
                results,
                use_container_width=True,
                hide_index=True,
            )

            st.subheader("Top customers by estimated uplift")

            top_customers = results.head(10).copy()

            chart_data = top_customers[
                [
                    "customer_id",
                    "estimated_uplift",
                ]
            ].set_index("customer_id")

            st.bar_chart(
                chart_data,
                horizontal=True,
            )

            st.caption(
                f"Highest estimated uplift: {best_uplift:+.2%}. "
                "Ranking is based on model estimates, not verified "
                "individual treatment effects."
            )

            csv_data = results.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Batch Predictions CSV",
                data=csv_data,
                file_name="marketing_uplift_predictions.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True,
            )

            st.warning(
                "Positive estimated uplift is not a guarantee of "
                "incremental conversions. The current ranking does "
                "not account for campaign costs, contact limits, "
                "or uncertainty in individual predictions."
            )

    except (ValueError, TypeError, pd.errors.ParserError) as exc:

        st.error(
            f"Could not process uploaded CSV: {exc}"
        )

    except Exception as exc:

        st.error(
            f"Unexpected batch prediction error: {exc}"
        )


# ---------------------------------------------------------
# BUSINESS IMPACT ANALYSIS
# ---------------------------------------------------------

def render_business_impact():
    """Display held-out targeting evaluation and illustrative economics."""

    st.title("Business Impact Analysis")

    st.markdown(
        """
        Compare uplift targeting and treatment-response targeting against
        random selection using the saved held-out evaluation results.

        These are experimental IPW policy estimates, not guaranteed campaign
        outcomes or forecasts for a future audience.
        """
    )

    results_path = (
        PROJECT_ROOT
        / "reports"
        / "results"
        / "rf_targeting_strategy_comparison.csv"
    )

    if not results_path.exists():
        st.error(
            "Targeting comparison results were not found. Run "
            "`python -m uplift_marketing.evaluation.run_rf_t_learner` "
            "from the project environment first."
        )
        return

    try:
        results = pd.read_csv(results_path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        st.error(f"Could not read targeting comparison results: {exc}")
        return

    required_columns = {
        "strategy",
        "targeting_fraction",
        "customers_selected",
        "estimated_incremental_conversions",
        "random_mean_incremental_conversions",
        "advantage_vs_random",
    }

    missing_columns = required_columns.difference(results.columns)

    if missing_columns:
        st.error(
            "The results file is missing required columns: "
            f"{sorted(missing_columns)}"
        )
        return

    results = results[
        results["strategy"].isin({"uplift", "treatment_response"})
    ].copy()

    if results.empty:
        st.error("No supported targeting strategies were found in the results.")
        return

    st.warning(
        "Experimental evaluation only: these estimates come from one "
        "held-out test split. They are not guaranteed incremental conversions. "
        "Phase 9 identified sensitivity to training samples and evaluation "
        "splits. Do not use this page as an autonomous campaign decision."
    )

    st.subheader("Evaluation context")

    col1, col2, col3 = st.columns(3)

    col1.metric("Held-out test customers", "8,523")
    col2.metric("Random simulations", "1,000")
    col3.metric("Evaluation method", "IPW")

    st.caption(
        "The random benchmark is shared by both model strategies at each "
        "capacity. Its percentiles describe random-selection variability, "
        "not confidence intervals for true policy value."
    )

    st.divider()

    st.subheader("Compare campaign capacities")

    capacities = sorted(
        results["targeting_fraction"].dropna().unique().tolist()
    )

    if not capacities:
        st.error("No valid campaign capacities are available.")
        return

    default_index = (
        capacities.index(0.5)
        if 0.5 in capacities
        else len(capacities) - 1
    )

    selected_fraction = st.selectbox(
        "Campaign contact capacity",
        options=capacities,
        index=default_index,
        format_func=lambda value: f"{value:.0%}",
    )

    selected = results[
        np.isclose(results["targeting_fraction"], selected_fraction)
    ].copy()

    if selected.empty:
        st.info("No results are available for this campaign capacity.")
        return

    selected_count = int(selected["customers_selected"].iloc[0])

    random_estimate = float(
        selected["random_mean_incremental_conversions"].iloc[0]
    )

    st.markdown(
        f"At **{selected_fraction:.0%}** capacity, the evaluation selects "
        f"**{selected_count:,} customers** from the held-out test cohort."
    )

    comparison = selected[
        [
            "strategy",
            "estimated_incremental_conversions",
            "random_mean_incremental_conversions",
            "advantage_vs_random",
        ]
    ].copy()

    comparison = comparison.rename(
        columns={
            "strategy": "Targeting strategy",
            "estimated_incremental_conversions": (
                "Estimated incremental conversions"
            ),
            "random_mean_incremental_conversions": (
                "Random benchmark"
            ),
            "advantage_vs_random": "Advantage vs random",
        }
    )

    comparison["Targeting strategy"] = comparison[
        "Targeting strategy"
    ].replace(
        {
            "uplift": "Uplift targeting",
            "treatment_response": "Treatment-response targeting",
        }
    )

    comparison = pd.concat(
        [
            comparison,
            pd.DataFrame(
                [
                    {
                        "Targeting strategy": "Random targeting",
                        "Estimated incremental conversions": random_estimate,
                        "Random benchmark": random_estimate,
                        "Advantage vs random": 0.0,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    st.dataframe(
        comparison.style.format(
            {
                "Estimated incremental conversions": "{:+.2f}",
                "Random benchmark": "{:+.2f}",
                "Advantage vs random": "{:+.2f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.bar_chart(
        comparison.set_index("Targeting strategy")[
            ["Estimated incremental conversions"]
        ],
        horizontal=True,
    )

    st.divider()

    st.subheader("Illustrative campaign economics")

    st.markdown(
        """
        Enter your own assumptions. No contact cost or contribution margin
        is assumed by the project.

        Contribution margin means the estimated contribution from one
        genuinely incremental conversion after variable product costs.
        """
    )

    cost_col, margin_col = st.columns(2)

    with cost_col:
        contact_cost = st.number_input(
            "Cost per contacted customer",
            min_value=0.0,
            value=0.0,
            step=0.01,
            help="Cost of sending and handling one campaign contact.",
        )

    with margin_col:
        contribution_margin = st.number_input(
            "Contribution margin per incremental conversion",
            min_value=0.0,
            value=0.0,
            step=1.0,
            help="Use contribution, not gross revenue, per additional conversion.",
        )

    campaign_cost = selected_count * contact_cost

    economics_rows = []

    for _, row in selected.iterrows():

        strategy = str(row["strategy"])

        incremental = float(
            row["estimated_incremental_conversions"]
        )

        incremental_contribution = (
            incremental * contribution_margin
        )

        net_contribution = (
            incremental_contribution - campaign_cost
        )

        roi = (
            net_contribution / campaign_cost
            if campaign_cost > 0
            else np.nan
        )

        economics_rows.append(
            {
                "Targeting strategy": (
                    "Uplift targeting"
                    if strategy == "uplift"
                    else "Treatment-response targeting"
                ),
                "Estimated incremental conversions": incremental,
                "Campaign contact cost": campaign_cost,
                "Estimated incremental contribution": (
                    incremental_contribution
                ),
                "Estimated net contribution": net_contribution,
                "Illustrative ROI": roi,
            }
        )

    random_contribution = (
        random_estimate * contribution_margin
    )

    random_net = (
        random_contribution - campaign_cost
    )

    random_roi = (
        random_net / campaign_cost
        if campaign_cost > 0
        else np.nan
    )

    economics_rows.append(
        {
            "Targeting strategy": "Random targeting",
            "Estimated incremental conversions": random_estimate,
            "Campaign contact cost": campaign_cost,
            "Estimated incremental contribution": random_contribution,
            "Estimated net contribution": random_net,
            "Illustrative ROI": random_roi,
        }
    )

    st.metric(
        "Illustrative campaign contact cost",
        f"${campaign_cost:,.2f}",
    )

    economics = pd.DataFrame(economics_rows)

    st.dataframe(
        economics.style.format(
            {
                "Estimated incremental conversions": "{:+.2f}",
                "Campaign contact cost": "${:,.2f}",
                "Estimated incremental contribution": "${:,.2f}",
                "Estimated net contribution": "${:,.2f}",
                "Illustrative ROI": lambda value: (
                    "N/A" if pd.isna(value) else f"{value:.1%}"
                ),
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    if contact_cost == 0.0 or contribution_margin == 0.0:
        st.info(
            "Enter non-zero contact cost and contribution margin assumptions "
            "to make the illustrative economics meaningful. Zero defaults "
            "are placeholders, not project assumptions."
        )

    st.caption(
        "Illustrative net contribution = estimated incremental conversions "
        "× user-entered contribution margin − campaign contact cost. "
        "Illustrative ROI = estimated net contribution ÷ campaign contact cost. "
        "These calculations inherit uncertainty in the IPW estimates and "
        "exclude fixed campaign costs, taxes, overhead, and downstream value."
    )

    st.divider()

    st.subheader("Performance across campaign capacities")

    capacity_chart = results.pivot(
        index="targeting_fraction",
        columns="strategy",
        values="advantage_vs_random",
    ).sort_index()

    capacity_chart = capacity_chart.rename(
        columns={
            "uplift": "Uplift targeting",
            "treatment_response": "Treatment-response targeting",
        }
    )

    capacity_chart.index = [
        f"{value:.0%}" for value in capacity_chart.index
    ]

    st.markdown(
        "Estimated advantage over random targeting, in incremental "
        "conversions. Positive values favor the model-based strategy."
    )

    st.bar_chart(capacity_chart)

    st.subheader("Interpretation and limitations")

    st.markdown(
        """
        - Uplift targeting did not consistently outperform random selection
          at smaller campaign capacities.
        - Treatment-response targeting performed better at some capacities.
        - Uplift targeting showed promising results at 30% and 50% capacity
          in this particular held-out evaluation.
        - Random-selection percentiles are not confidence intervals for
          model superiority.
        - Phase 9 repeated-training experiments showed sensitivity to
          training samples and evaluation splits.
        - A prospective randomized campaign is needed before treating these
          estimates as evidence of future campaign performance.
        """
    )

    st.warning(
        "Model status: experimental candidate. Use human review and "
        "prospective randomized validation before any live targeting decision."
    )


# ---------------------------------------------------------
# MODEL INFORMATION
# ---------------------------------------------------------

def render_model_information(artifacts):
    """Display trained model metadata."""

    st.title("Model Information")

    metadata = artifacts["metadata"]

    st.markdown(
        "Details of the final trained Random Forest T-Learner."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Training rows",
        f"{metadata['training_rows']:,}",
    )

    col2.metric(
        "Original features",
        len(metadata["feature_columns"]),
    )

    col3.metric(
        "Transformed features",
        metadata["transformed_feature_count"],
    )

    st.subheader("Model configuration")

    st.json(
        metadata["model_parameters"]
    )

    st.subheader("Treatment definition")

    treatment = metadata["treatment_definition"]

    treatment_col, control_col = st.columns(2)

    treatment_col.info(
        f"Treatment: {treatment['treatment']}"
    )

    control_col.info(
        f"Control: {treatment['control']}"
    )

    st.subheader("Feature columns")

    features = pd.DataFrame(
        {
            "Feature": metadata["feature_columns"]
        }
    )

    st.dataframe(
        features,
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Transformed feature names")

    transformed_features = pd.DataFrame(
        {
            "Transformed feature": metadata[
                "transformed_feature_names"
            ]
        }
    )

    st.dataframe(
        transformed_features,
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Training conversion summary")

    conversion_summary = pd.DataFrame(
        metadata["conversion_summary"]
    ).T

    st.dataframe(
        conversion_summary,
        use_container_width=True,
    )

    st.info(
        metadata["evaluation_note"]
    )


# ---------------------------------------------------------
# APPLICATION ENTRY POINT
# ---------------------------------------------------------

def main():
    """Run the Streamlit dashboard."""

    try:

        artifacts = load_model_artifacts()

    except Exception:

        st.error(
            "Could not load model artifacts. "
            "Verify that the trained model files exist "
            "inside the project's models directory."
        )

        st.stop()

    page = render_sidebar()

    if page == "Project Overview":

        render_overview()

    elif page == "Single Customer Prediction":

        render_single_prediction(artifacts)

    elif page == "Batch Customer Prediction":

        render_batch_prediction(artifacts)

    elif page == "Business Impact Analysis":

        render_business_impact()

    elif page == "Model Information":

        render_model_information(artifacts)


if __name__ == "__main__":
    main()
