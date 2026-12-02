
# Final Model Selection Report

## 1. Business Objective

The objective of this project is to identify customers who are most likely to generate incremental conversions when targeted with a marketing email campaign.

The project uses uplift modeling to estimate heterogeneous treatment effects rather than simply predicting purchase probability.

## 2. Candidate Models

Two T-Learner models were evaluated:

1. Logistic Regression T-Learner
2. Random Forest T-Learner

Both models estimate treatment and control potential outcomes separately.

Predicted uplift is calculated as:

Uplift(X) = P(Y=1 | T=1, X) - P(Y=1 | T=0, X)

## 3. Initial Test-Split Comparison

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| AUUC | 14.355272 | 16.791051 |
| Qini | 0.858557 | 3.294336 |
| Policy advantage at 50% | -6.718 | +19.282 |

Random Forest achieved higher AUUC and Qini on the original evaluation split.

It also showed a stronger estimated policy advantage on that split.

## 4. Reliability Considerations

Subsequent reliability experiments focused on Random Forest.

Findings included:

- Only two of five repeated train/test split experiments showed positive policy advantage.
- Only one of five controlled bootstrap training-sample experiments showed positive policy advantage.
- Customer-selection overlap at the top 10% targeting level was low in the controlled training-sample experiment.
- Mean predicted uplift remained relatively stable even though customer rankings varied.

These findings indicate that the Random Forest model's targeting recommendations are sensitive to data variation.

Logistic Regression has not undergone equivalent repeated reliability experiments. Therefore, a fully balanced reliability comparison is not available.

## 5. Final Experimental Model Selection

The Random Forest T-Learner is selected as the leading experimental candidate.

Reasons:

1. Higher AUUC on the original test split.
2. Higher Qini coefficient on the original test split.
3. Promising initial targeting-policy performance.
4. Ability to model nonlinear relationships and interactions.

Logistic Regression is retained as the simpler benchmark model.

## 6. Production Readiness

The selected Random Forest model is not considered production-ready.

Further validation is required, including:

- Equivalent repeated reliability experiments for Logistic Regression.
- More repeated training samples.
- Stable customer-ranking validation.
- Stronger policy-value uncertainty analysis.
- Business-value evaluation incorporating campaign costs.
- Prospective randomized validation before real-world deployment.

## 7. Limitations

- The dataset represents a historical marketing experiment.
- The test cohort contains relatively few conversions.
- Customer-level treatment effects cannot be directly observed.
- AUUC and Qini are evaluation metrics, not guarantees of future campaign profitability.
- Model rankings are sensitive to training-sample variation.
- Results may not generalize to modern marketing campaigns or different customer populations.

## 8. Conclusion

The Random Forest T-Learner is the leading experimental candidate based on the initial model comparison.

However, its reliability experiments revealed inconsistent policy performance and unstable customer rankings.

It is therefore retained as an experimental model rather than approved for production deployment.

The project will proceed with this model as the primary demonstration candidate while preserving Logistic Regression as a benchmark.
