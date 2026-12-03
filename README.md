# Marketing Uplift Modeling & Experiment Analysis

**An end-to-end machine learning portfolio project that uses causal inference and uplift modeling to estimate the incremental impact of email marketing campaigns and explore customer targeting strategies.**

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Machine Learning](https://img.shields.io/badge/ML-Uplift_Modeling-orange)
![API](https://img.shields.io/badge/API-FastAPI-009688)
![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit-red)
![Tests](https://img.shields.io/badge/Tests-Pytest-brightgreen)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 1. Project Overview

Traditional marketing campaigns often target customers based on their probability of purchasing a product.

However, customers who are already likely to purchase may not need additional marketing incentives.

**Uplift modeling** takes a different approach. It estimates how a customer's expected behavior may change as a result of a marketing intervention.

This project applies causal inference, statistical experiment analysis, and machine learning to an email marketing experiment.

The objective is to estimate incremental conversion effects, rank customers by predicted uplift, and evaluate whether uplift-based targeting can improve campaign outcomes compared with alternative targeting strategies.

The project covers the machine learning lifecycle, from dataset validation and experimentation analysis to model training, inference, API development, and an interactive dashboard.

## 2. Business Problem

Imagine an e-commerce company planning an email marketing campaign with a limited contact budget.

The company wants to decide which customers should receive promotional emails.

A conventional response model estimates:

- Who is likely to purchase after receiving an email?

An uplift model estimates:

- For whom is the email expected to increase the probability of purchasing?

The distinction matters because a customer who would purchase without an email may not generate incremental value from being contacted.

This project investigates whether customer-level treatment-effect estimates can support more effective marketing allocation.

## 3. Dataset and Experiment Design

The project uses the **Hillstrom Email Marketing Dataset**, a historical customer-level marketing experiment.

The experiment contains three groups:

| Experiment group | Role in this project |
|---|---|
| Mens E-Mail | Treatment |
| No E-Mail | Control |
| Womens E-Mail | Excluded from the initial binary experiment |

The initial analysis focuses on the comparison between Mens E-Mail and No E-Mail.

**Treatment definition:**

- \(T=1\): Mens E-Mail
- \(T=0\): No E-Mail

**Outcomes:**

- Primary outcome: `conversion`
- Secondary outcomes: `visit` and `spend`

The dataset contains 64,000 observations across the original three groups. The binary treatment-control analysis uses 42,613 eligible observations.

The raw dataset is not included in this GitHub repository. See [`data/README.md`](data/README.md) for dataset handling and acquisition information.

## 4. Methodology

### 4.1 Exploratory Data Analysis

- Dataset structure and data quality checks
- Treatment and control group comparison
- Covariate balance analysis
- Outcome distributions
- Conversion and visit rate analysis
- Statistical hypothesis testing

### 4.2 Causal Inference

The project introduces and applies the potential outcomes framework.

The main estimands include:

- Average Treatment Effect (ATE)
- Conditional Average Treatment Effect (CATE)

The uplift estimate is defined as:

\[
\widehat{\tau}(x)=\hat{\mu}_1(x)-\hat{\mu}_0(x)
\]

Where:

- \(\hat{\mu}_1(x)\) is the estimated conversion probability under email treatment.
- \(\hat{\mu}_0(x)\) is the estimated conversion probability under no-email control.

The difference represents the model-estimated conditional treatment effect, not an observable individual treatment effect.

### 4.3 Uplift Modeling

The project implements:

- Logistic Regression T-Learner
- Random Forest T-Learner

The T-Learner trains separate outcome models for the treatment and control groups.

Predicted uplift is calculated by subtracting the control outcome prediction from the treatment outcome prediction.

### 4.4 Model Evaluation

The evaluation framework includes:

- AUUC (Area Under the Uplift Curve)
- Qini coefficient
- Uplift by decile
- Incremental conversion estimation
- Uplift-based versus random targeting
- Treatment-response-based targeting comparison
- Bootstrap policy uncertainty
- Ranking stability
- Repeated training and sample sensitivity analysis

The project does not rely on classification accuracy or ROC-AUC as the primary measure of uplift-model quality.

### 4.5 Business Impact Analysis

The project compares three targeting strategies:

1. **Uplift targeting:** rank customers by estimated treatment effect.
2. **Treatment-response targeting:** rank customers by predicted conversion probability under treatment.
3. **Random targeting:** select customers without model-based ranking.

The analysis examines different campaign capacities and estimates incremental conversions using an inverse-propensity-weighted approach.

The dashboard also allows users to enter illustrative contact costs and contribution margins to explore potential business economics.

These calculations are exploratory and should not be interpreted as validated profit estimates.

## 5. Selected Experimental Findings

### 5.1 Baseline Treatment Effect

The initial treatment-control analysis produced the following results:

| Outcome | Estimated treatment effect |
|---|---:|
| Conversion | +0.6805 percentage points |
| Visit | +7.659 percentage points |
| Average spend per customer | +$0.7698 |

For conversion, the estimated treatment effect was approximately **+0.6805 percentage points**, with a 95% confidence interval of approximately **[0.5014, 0.8641] percentage points**.

These are historical experiment-level comparisons, not predictions of future campaign performance.

### 5.2 Uplift Model Reliability

The Random Forest T-Learner showed promising results in the initial evaluation split.

However, additional reliability experiments revealed meaningful sensitivity to training samples and data splits.

In the fixed-cohort training-sample sensitivity experiment:

- Mean policy advantage over random targeting was approximately -2.2 incremental conversions.
- Only one of five training-sample runs produced a positive policy advantage.
- Top-customer ranking overlap varied across fitted models.

These findings are important: a promising result on one evaluation split does not establish that a targeting policy will consistently outperform random selection.

### 5.3 Targeting Strategy Comparison

The targeting strategy analysis showed that the relative performance of uplift targeting and treatment-response targeting varied with campaign capacity.

For example, at 50% targeting capacity, the estimated uplift-targeting advantage over random selection was approximately 19 incremental conversions in the evaluated cohort.

This is an experimental result from a particular evaluation setup, not a guaranteed campaign improvement.

See the detailed reports in [`reports/`](reports/).

## 6. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Main programming language |
| Pandas, NumPy | Data processing and numerical computation |
| Scikit-learn | Preprocessing and machine learning |
| SciPy, Statsmodels | Statistical analysis |
| Matplotlib, Seaborn | Exploratory visualization |
| Jupyter Notebook | Exploratory data analysis |
| FastAPI | REST API and model serving |
| Uvicorn | API server |
| Streamlit | Interactive prediction dashboard |
| Pytest | Automated testing |
| Joblib | Model artifact persistence |
| Git and GitHub | Version control and project hosting |

