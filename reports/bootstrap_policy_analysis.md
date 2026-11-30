# Random Forest Policy Bootstrap Analysis

## 1. Objective

This analysis estimates the uncertainty in the Random Forest T-Learner's targeting advantage over random targeting.

The evaluation focuses on the policy that selects the top 50% of customers according to predicted uplift.

## 2. Experimental evaluation setup

- Dataset: Hillstrom Email Marketing Dataset
- Comparison: Mens E-Mail treatment versus No E-Mail control
- Outcome: conversion
- Train/test split: 80/20
- Random state: 42
- Test customers: 8,523
- Model: Random Forest T-Learner
- Number of trees per outcome model: 300
- Minimum samples per leaf: 20
- Targeting fraction: 50%
- Bootstrap repetitions: 2,000
- Assumed treatment assignment probability: 0.50
- Confidence level: 95%

The existing training pipeline and model configuration were reproduced without modifying the original Random Forest runner.

## 3. Results

| Metric | Result |
|---|---:|
| Customers selected | 4,262 |
| Model incremental conversions | 46.000 |
| Expected random incremental conversions | 27.003 |
| Estimated model advantage | +18.997 |
| Bootstrap standard error | 8.967 |
| 95% confidence interval lower bound | +1.996 |
| 95% confidence interval upper bound | +36.022 |
| Bootstrap proportion of positive estimates | 98.3% |

## 4. Interpretation

The estimated model advantage is approximately 19 incremental conversions compared with the expected value of randomly selecting the same proportion of customers.

The 95% percentile bootstrap confidence interval ranges from approximately 2 to 36 incremental conversions. The interval is entirely above zero, providing evidence of a positive targeting advantage under this evaluation procedure.

The bootstrap proportion of positive estimates is 98.3%. This is a descriptive property of the bootstrap distribution. It is not a p-value or the probability that the model is truly superior.

## 5. Methodology

The analysis uses a pairs bootstrap on the held-out test records.

For each bootstrap repetition:

1. Sample test records with replacement.
2. Keep each sampled record's treatment assignment, conversion outcome, and predicted uplift together.
3. Rank the sampled records by predicted uplift.
4. Select the top 50%.
5. Estimate incremental conversions using inverse-propensity weighting.
6. Estimate the expected random-targeting value as the selected fraction multiplied by the full-sample incremental conversion estimate.
7. Calculate the model advantage as the difference between these two policy estimates.

The 2.5th and 97.5th percentiles of the bootstrap advantage distribution form the reported 95% percentile confidence interval.

## 6. Limitations

### Conditional on the fitted model

The model and its predictions are held fixed. This bootstrap does not include uncertainty caused by retraining the model on different training samples.

### Assumed treatment probability

The analysis uses a treatment probability of 0.50. This is a working assumption based on the approximately balanced treatment and control groups. The exact randomization probability should be verified from the experiment documentation.

### Single train/test split

The results use one stratified 80/20 split with random state 42. Performance may vary under different splits.

### Sparse conversion outcome

There were only 89 conversions in the held-out test set. This limits the precision of subgroup and policy estimates.

### Historical experiment

The results come from a historical randomized marketing experiment. They do not guarantee the same effect in a future campaign or a different customer population.

## 7. Conclusion

The Random Forest T-Learner shows a positive estimated targeting advantage at the 50% targeting level in this held-out test sample.

The bootstrap confidence interval is encouraging, but further reliability checks are needed before selecting the model as the final solution. In particular, ranking stability, alternative targeting fractions, and robustness to the treatment-probability assumption should be investigated.

**Current conclusion:** promising evidence of targeting value, not yet sufficient evidence for production deployment.