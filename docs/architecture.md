# System Architecture

## 1. Project Overview

This project implements an end-to-end marketing uplift modeling workflow for estimating the incremental effect of an email marketing campaign on customer conversion.

The system uses the Hillstrom Email Marketing Dataset and a Random Forest T-Learner to estimate individual-level conditional treatment effects (CATE).

The project includes:

- Data inspection and validation
- Exploratory data analysis
- Feature engineering and preprocessing
- Causal effect estimation
- Uplift model training and evaluation
- Model artifact persistence
- Customer-level inference
- FastAPI prediction service
- Streamlit interactive dashboard
- Unit and integration testing

The model is an experimental candidate and has not been validated for autonomous production targeting.

## 2. High-Level Architecture

```mermaid
flowchart TD
    A["Hillstrom Raw Dataset"] --> B["Data Validation and Inspection"]
    B --> C["Exploratory Data Analysis"]
    C --> D["Data Preparation and Feature Engineering"]
    D --> E["Train / Test Split"]
    E --> F["Preprocessing Pipeline"]
    F --> G["Random Forest T-Learner"]
    G --> H["Model Evaluation and Reliability Analysis"]
    G --> I["Final Model Training"]
    I --> J["Saved Model Artifacts"]
    J --> K["Inference Pipeline"]
    K --> L["FastAPI Prediction Service"]
    K --> M["Streamlit Dashboard"]
    L --> N["Customer Uplift Predictions"]
    M --> N
    H --> O["Evaluation Reports"]
```

## 3. Data Layer

### Dataset

The project uses the Hillstrom Email Marketing Dataset.

The original dataset contains 64,000 customer records and three experimental groups:

- Mens E-Mail
- No E-Mail
- Womens E-Mail

For the initial binary treatment analysis:

- Treatment: Mens E-Mail
- Control: No E-Mail
- Excluded group: Womens E-Mail

The primary outcome is `conversion`. Secondary outcomes include `visit` and `spend`.

### Data storage

- `data/raw/`: Original dataset, excluded from Git.
- `data/processed/`: Reserved for processed datasets.
- `data/sample_customers.csv`: Small sample for demonstrating batch inference.

The raw dataset is not committed to the repository. Users must obtain it separately and follow its applicable terms.

## 4. Modeling and Training Layer

### Data preparation

The data preparation module performs:

- Dataset loading and validation
- Treatment-group filtering
- Feature and outcome selection
- Train/test splitting
- Numerical feature scaling
- Categorical feature encoding
- Preprocessor persistence

The preprocessing pipeline is fitted on training data during model evaluation to avoid test-data leakage.

### Uplift model

The selected experimental candidate is a Random Forest T-Learner.

The T-Learner trains two separate outcome models:

- Treatment model: estimates conversion probability under email treatment.
- Control model: estimates conversion probability without email treatment.

For a customer with features \(X\), predicted uplift is:

\[
\hat{\tau}(X) = \hat{\mu}_1(X) - \hat{\mu}_0(X)
\]

Where:

- \(\hat{\mu}_1(X)\): Estimated conversion probability under treatment.
- \(\hat{\mu}_0(X)\): Estimated conversion probability under control.
- \(\hat{\tau}(X)\): Estimated incremental treatment effect.

### Model artifacts

The final training pipeline saves:

- `models/final_preprocessor.joblib`
- `models/final_rf_t_learner.joblib`
- `models/final_model_metadata.json`

The binary model and preprocessor artifacts are excluded from Git. The metadata file records model configuration and training information.

Users need to run the final training pipeline to regenerate the binary artifacts.

## 5. Inference Layer

The inference module is responsible for:

1. Loading the saved preprocessor and model.
2. Validating incoming customer features.
3. Applying the saved preprocessing pipeline.
4. Estimating treatment and control conversion probabilities.
5. Calculating predicted uplift.
6. Generating a model-based targeting suggestion.

The inference output includes:

| Field | Description |
|---|---|
| `mu1` | Estimated conversion probability under email treatment |
| `mu0` | Estimated conversion probability under control |
| `uplift` | Difference between treatment and control probabilities |
| `recommendation` | Model-based targeting suggestion |

A positive predicted uplift indicates that the model estimates a higher conversion probability under treatment. It does not guarantee that an individual customer will convert because of the email.

## 6. Application Layer

### FastAPI

The API exposes the model through HTTP endpoints.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Checks API and model availability |
| `GET /model-info` | Returns model metadata |
| `POST /predict` | Generates uplift predictions for customer records |

FastAPI uses Pydantic schemas to validate incoming requests and response structures.

### Streamlit

The Streamlit dashboard provides an interactive interface with:

- Project Overview
- Single Customer Prediction
- Batch Customer Prediction
- Model Information
- Business Impact Analysis

The batch prediction interface accepts customer feature data in CSV format and provides downloadable prediction results.

The Business Impact Analysis page compares targeting strategies and allows users to explore illustrative business assumptions.

## 7. Evaluation Layer

The project evaluates model performance using multiple approaches:

- Baseline treatment effect estimation
- Uplift curves
- AUUC and Qini metrics
- Targeting policy benchmarking
- Random targeting comparisons
- Bootstrap policy uncertainty
- Ranking stability
- Repeated training experiments
- Fixed-cohort training sample sensitivity
- Business impact analysis

Evaluation results are stored under `reports/` and `reports/results/`.

The current evaluation findings are based on historical experimental data and should not be interpreted as proof of future campaign profitability or guaranteed targeting performance.

## 8. Testing Layer

The test suite covers:

- Data validation
- Data preparation
- Baseline effect estimation
- T-Learner behavior
- Random Forest T-Learner behavior
- Uplift evaluation metrics
- Policy benchmarking
- Bootstrap and stability analysis
- Final model training
- Inference validation
- FastAPI endpoints
- Batch CSV validation
- Targeting strategy comparison

Tests are executed with:

```powershell
python -m pytest -q
```

## 9. Repository Structure

```text
marketing-uplift-experimentation/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── sample_customers.csv
│   └── README.md
│
├── docs/
│   ├── architecture.md
│   ├── causal_inference_foundations.md
│   ├── data_dictionary.md
│   ├── decisions.md
│   └── project_charter.md
│
├── models/
│   └── final_model_metadata.json
│
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb
│
├── reports/
│   ├── figures/
│   ├── results/
│   └── analysis_reports/
│
├── src/
│   └── uplift_marketing/
│       ├── api/
│       ├── data/
│       ├── evaluation/
│       └── modeling/
│
├── tests/
│
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## 10. Current Limitations and Future Improvements

The project is a portfolio implementation and is not yet a production-grade marketing decision system.

Current limitations include:

- Historical experimental data may not represent current customer behavior.
- Model reliability varies across training samples and data splits.
- Individual treatment effects cannot be directly observed.
- Targeting recommendations currently use predicted uplift without a fully validated cost-sensitive decision threshold.
- Business impact calculations depend on user-provided assumptions.
- No live campaign feedback or automated model monitoring is implemented.
- No production deployment, authentication, or operational alerting has been established.

Potential future improvements include:

- Prospective randomized campaign validation
- More extensive repeated model comparisons
- Cost-sensitive targeting optimization
- Model drift and performance monitoring
- Automated retraining workflows
- Production deployment with authentication and observability

---

**Architecture status:** Experimental end-to-end portfolio implementation.