# Model Card: Marketing Uplift Prediction Model

## 1. Model Overview

| Field | Description |
|---|---|
| Model name | Marketing Uplift Prediction Model |
| Model type | Random Forest T-Learner |
| Problem type | Causal machine learning / uplift modeling |
| Primary outcome | Customer conversion |
| Treatment | Mens E-Mail |
| Control | No E-Mail |
| Training dataset | Hillstrom Email Marketing Dataset |
| Implementation | Scikit-learn |
| Model status | Experimental portfolio model |
| Intended deployment | Local demonstration through FastAPI and Streamlit |

### Model purpose

The model estimates the difference between a customer's predicted conversion probability under email treatment and under no-email control.

The estimated uplift is:

\[
\hat{\tau}(x)=\hat{\mu}_1(x)-\hat{\mu}_0(x)
\]

Where:

- \(\hat{\mu}_1(x)\): estimated conversion probability under email treatment.
- \(\hat{\mu}_0(x)\): estimated conversion probability under no-email control.
- \(\hat{\tau}(x)\): estimated conditional treatment effect.

A positive predicted uplift indicates that the model estimates a higher conversion probability under treatment.

These are model-based conditional effect estimates. They are not directly observed individual treatment effects.

## 2. Intended Use

### Intended uses

The model is intended for:

- Demonstrating an end-to-end uplift modeling workflow.
- Exploring customer-level treatment-effect estimation.
- Comparing uplift-based and treatment-response-based targeting.
- Demonstrating model inference through an API.
- Supporting educational and portfolio discussions about causal machine learning.
- Exploring hypothetical campaign allocation scenarios.

### Out-of-scope uses

The model is not approved for:

- Autonomous production marketing decisions.
- Guaranteed prediction of individual customer behavior.
- Financial or revenue guarantees.
- High-stakes decisions about individuals.
- Deployment without prospective experimentation and further validation.
- Treating a positive predicted uplift as proof that contacting a customer will cause a conversion.

## 3. Training Data

### Dataset

The model uses the Hillstrom Email Marketing Dataset, a historical email marketing experiment.

The original dataset contains 64,000 customer observations and three experiment groups:

| Group | Role |
|---|---|
| Mens E-Mail | Treatment |
| No E-Mail | Control |
| Womens E-Mail | Excluded from the initial binary experiment |

The binary modeling dataset contains 42,613 observations.

| Group | Observations |
|---|---:|
| Treatment | 21,307 |
| Control | 21,306 |
| Total | 42,613 |

### Outcome definition

The primary outcome is `conversion`, a binary indicator of whether a customer converted.

Secondary outcomes examined during analysis include:

- `visit`
- `spend`

The final uplift model predicts conversion probabilities rather than directly predicting spending or revenue.

### Treatment definition

\[
T =
\begin{cases}
1 & \text{Mens E-Mail}\\
0 & \text{No E-Mail}
\end{cases}
\]

The Womens E-Mail group is excluded from the initial binary treatment-control model.

### Dataset limitations

- The dataset represents a historical experiment.
- Its findings may not generalize to a different customer population, campaign, or time period.
- The model does not establish that the same treatment effects will occur in a future campaign.
- The dataset does not provide a customer identifier suitable for establishing unique customer identity from identical feature rows.

## 4. Model Architecture

### Random Forest T-Learner

The selected experimental candidate is a Random Forest T-Learner.

A T-Learner trains two separate outcome models:

1. A treatment model using customers who received the email.
2. A control model using customers who did not receive the email.

The estimated uplift is calculated by subtracting the control model's prediction from the treatment model's prediction.

\[
\hat{\tau}(x)=\hat{\mu}_1(x)-\hat{\mu}_0(x)
\]

### Model configuration

The Random Forest configuration used in the modeling experiments is:

| Parameter | Value |
|---|---|
| Model | RandomForestClassifier |
| Number of estimators | 300 |
| Minimum samples per leaf | 20 |
| Maximum features | `sqrt` |
| Random state | 42 |
| Number of jobs | -1 |

### Feature preprocessing

The preprocessing pipeline transforms eight original customer features into numeric model inputs.

It includes:

- Standard scaling for continuous features.
- Passthrough for binary features.
- One-hot encoding for categorical features.
- `handle_unknown="ignore"` for previously unseen categorical values.

The final training pipeline fits the preprocessor on the eligible modeling dataset before fitting the treatment and control models.

The transformed feature count is recorded in the generated model metadata.

## 5. Input Features

The model uses eight customer features.

| Feature | Description | Type |
|---|---|---|
| `recency` | Recency of the customer's previous purchase | Numeric |
| `history` | Historical customer spending | Numeric |
| `mens` | Previous mens merchandise indicator | Binary |
| `womens` | Previous womens merchandise indicator | Binary |
| `newbie` | New customer indicator | Binary |
| `history_segment` | Customer historical spending segment | Categorical |
| `zip_code` | Customer geographic classification | Categorical |
| `channel` | Customer acquisition channel | Categorical |

The inference pipeline validates the expected feature schema and rejects missing or invalid values.

Unknown categorical labels are accepted by the preprocessing pipeline because the one-hot encoder ignores previously unseen categories.

## 6. Model Outputs

For each customer, the inference pipeline produces:

| Output | Meaning |
|---|---|
| `mu1` | Predicted conversion probability under email treatment |
| `mu0` | Predicted conversion probability under no-email control |
| `uplift` | Difference between `mu1` and `mu0` |
| `recommendation` | Model-based suggestion derived from the sign of predicted uplift |

The current recommendation logic is:

- `consider_targeting` when predicted uplift is greater than zero.
- `do_not_target_based_on_model` otherwise.

This is a simple experimental decision rule. It does not incorporate uncertainty, contact cost, customer-level constraints, or campaign capacity.

## 7. Evaluation Methodology

The project evaluates the model using causal and business-oriented evaluation methods.

### Uplift evaluation

- AUUC
- Qini coefficient
- Uplift by decile
- Uplift curve

### Policy evaluation

- Uplift-based targeting
- Random targeting
- Treatment-response-based targeting
- Inverse-propensity-weighted incremental conversion estimates

### Reliability evaluation

- Bootstrap policy uncertainty
- Ranking stability
- Repeated training across different splits and model seeds
- Fixed-cohort training-sample sensitivity

Classification accuracy and ROC-AUC are not treated as the primary measures of uplift-model quality.

## 8. Experimental Results

### Initial model comparison

On the initial evaluation split:

| Model | AUUC | Qini coefficient |
|---|---:|---:|
| Logistic Regression T-Learner | 14.355272 | 0.858557 |
| Random Forest T-Learner | 16.791051 | 3.294336 |

The Random Forest produced higher uplift evaluation metrics on this particular split.

This result motivated further investigation but does not establish consistent superiority.

### Initial policy evaluation

The Random Forest showed a positive estimated policy advantage over random targeting at several campaign capacities in the initial evaluation.

At 50% targeting capacity, the initial evaluation estimated approximately 19 additional conversions relative to random targeting.

However, this result was not consistently reproduced across the later reliability experiments.

### Fixed-cohort training-sample sensitivity

A controlled experiment varied the bootstrap training sample while holding the test cohort and Random Forest random state fixed.

Five training-sample runs produced:

| Metric | Result |
|---|---:|
| Mean AUUC | 13.199346 |
| AUUC standard deviation | 2.027746 |
| Mean Qini coefficient | -0.297369 |
| Mean policy advantage over random | -2.2 conversions |
| Policy advantage standard deviation | 3.898718 |
| Runs with positive policy advantage | 1 out of 5 |

Top-customer ranking overlap also varied across fitted models.

These results indicate that the model's targeting performance is sensitive to the training sample.

### Repeated training across splits and seeds

A separate repeated-training experiment varied both the train/test split and model seed.

The results showed substantial variation in estimated policy advantage. Only two of five runs produced a positive advantage over random targeting.

This reinforces the need for further validation before relying on the model for operational decisions.

### Interpretation

The Random Forest T-Learner is retained as the leading experimental candidate because of its initial evaluation performance.

However, the reliability experiments do not support treating it as a stable or production-ready targeting policy.

The Logistic Regression T-Learner remains a simpler benchmark.

## 9. Uncertainty and Reliability

Uplift modeling involves uncertainty because the individual treatment effect cannot be directly observed.

The project investigated several sources of uncertainty:

**Bootstrap policy uncertainty**

The bootstrap policy analysis evaluated uncertainty in policy estimates conditional on a fitted model and its fixed predictions. It does not include model retraining uncertainty.

**Ranking stability**

Bootstrap evaluation cohorts were used to examine the overlap of customers selected by a fixed set of predictions.

**Repeated training**

Different train/test splits and model seeds were used to examine how model performance changes across repeated experiments.

**Training-sample sensitivity**

Bootstrap training samples were used to examine changes in predictions, rankings, and policy performance on a fixed test cohort.

The experiments indicate that the model's performance and customer rankings can change materially across training samples.

## 10. Limitations and Risks

### Statistical limitations

- Individual treatment effects cannot be directly observed.
- CATE estimates are conditional estimates, not known individual causal effects.
- The historical dataset may not represent future campaign populations.
- Estimated treatment effects contain statistical uncertainty.
- Model performance varies across training samples and evaluation splits.
- A positive uplift estimate does not guarantee a positive realized outcome.

### Modeling limitations

- The current model uses a T-Learner architecture.
- The treatment and control outcome models are trained separately.
- The current recommendation threshold is zero.
- The decision rule does not account for prediction uncertainty.
- The model does not directly optimize profit or campaign cost.

### Business limitations

- Contact costs and contribution margins are not learned from the dataset.
- Illustrative business impact calculations depend on user-entered assumptions.
- Estimated incremental conversions are not guaranteed campaign results.
- The analysis does not replace a prospective randomized campaign experiment.

### Responsible use

Model predictions should be used as experimental decision support, not as an unquestioned source of truth.

Before any real campaign deployment, the model should undergo:

- Independent evaluation on an appropriate holdout population.
- Prospective randomized experimentation.
- Subgroup and stability analysis.
- Business cost and benefit validation.
- Operational and data-quality review.
- Ongoing monitoring of campaign outcomes and model performance.

## 11. Deployment

The project includes two interfaces for model inference.

### FastAPI

The REST API exposes:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service and model health |
| GET | `/model-info` | Model metadata |
| POST | `/predict` | Customer uplift predictions |

### Streamlit

The interactive dashboard supports:

- Project overview.
- Single-customer prediction.
- Batch CSV prediction.
- Business impact exploration.
- Model information.

The application loads locally generated model artifacts.

The trained model binaries are not committed to Git. Run the final training pipeline before launching the API or dashboard if the artifacts are not already present.

## 12. Reproducibility

The final training pipeline is implemented in:

`src/uplift_marketing/modeling/train_final_model.py`

The inference pipeline is implemented in:

`src/uplift_marketing/modeling/predict_uplift.py`

The generated model metadata is stored in:

`models/final_model_metadata.json`

Automated tests are located in:

`tests/`

Run the test suite using:

```powershell
pytest -v
```

For complete setup and execution instructions, see the root [`README.md`](../README.md).

## 13. Future Improvements

Potential future improvements include:

- More extensive repeated evaluation of both Logistic Regression and Random Forest models.
- Additional uplift model architectures.
- Better uncertainty estimation for individual predictions.
- More robust policy evaluation.
- Cost-sensitive targeting thresholds.
- Prospective randomized validation.
- Model monitoring and drift detection.
- Containerized deployment and CI/CD.
- Improved subgroup performance and fairness assessment.

These are future opportunities, not claims about currently implemented functionality.

## 14. References and Project Documentation

- [Project README](../README.md)
- [Project Architecture](architecture.md)
- [Causal Inference Foundations](causal_inference_foundations.md)
- [Data Dictionary](data_dictionary.md)
- [Final Model Selection](../reports/final_model_selection.md)
- [Model Comparison](../reports/model_comparison.md)
- [Phase 9 Reliability Assessment](../reports/phase_9_reliability_assessment.md)
- [Business Impact Analysis](../reports/business_impact_analysis.md)

---

**Model status: Experimental — not approved for autonomous production targeting.**