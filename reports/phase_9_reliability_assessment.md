
# Phase 9: Statistical Uncertainty and Model Reliability Assessment

## 1. Objective

The objective of this phase was to evaluate whether the Random Forest T-Learner produces reliable uplift estimates and consistent customer-targeting recommendations.

A model with promising uplift metrics on one train/test split may not generalize consistently. Therefore, this phase evaluates:

- Uncertainty in estimated targeting-policy value.
- Stability of customer rankings.
- Performance across different train/test splits.
- Sensitivity to training-sample variation.

## 2. Bootstrap Policy Uncertainty

The first experiment evaluated uncertainty in the estimated advantage of the Random Forest targeting policy over random targeting.

### Experimental setup

- Fixed held-out test cohort: 8,523 customers.
- Targeting fraction: 50%.
- Bootstrap repetitions: 2,000.
- Model predictions held fixed.
- Treatment probability assumed to be 0.50.

### Results

| Metric | Result |
|---|---:|
| Model incremental conversions | 46.000 |
| Random expected incremental conversions | 27.003 |
| Model advantage | +18.997 |
| Bootstrap standard error | 8.967 |
| 95% percentile confidence interval | [1.996, 36.022] |
| Fraction of bootstrap estimates above zero | 0.983 |

### Interpretation

The bootstrap analysis produced a positive estimated policy advantage, with a percentile confidence interval above zero.

However, this uncertainty estimate is conditional on the fitted model and its predictions. It does not include model retraining uncertainty.

The proportion of positive bootstrap estimates is not a p-value or posterior probability.

## 3. Customer-Ranking Stability

The second experiment evaluated how consistently the model selected the same customers when the evaluation cohort was resampled.

Predictions were held fixed while bootstrap evaluation samples were generated.

### Results

| Targeting fraction | Mean Jaccard similarity | Standard deviation |
|---|---:|---:|
| 10% | 0.6185 | 0.0179 |
| 20% | 0.6235 | 0.0121 |
| 50% | 0.6271 | 0.0068 |

### Interpretation

Customer-selection overlap was moderate, with mean Jaccard similarity around 0.62.

This experiment measures selection overlap conditional on fixed model predictions. It does not measure whether the model has identified the true individual treatment effects.

The bootstrap procedure also changes which customers appear in each evaluation sample, contributing to selection variation.

## 4. Repeated Training Across Different Splits

The third experiment trained and evaluated the Random Forest T-Learner using five different random seeds.

Each seed generated a different stratified 80/20 train/test split. The model random state also varied with the seed.

### Results

| Metric | Mean | Standard deviation | Minimum | Maximum |
|---|---:|---:|---:|---:|
| Test ATE | 0.006334 | 0.001970 | 0.003987 | 0.008914 |
| AUUC | 15.222158 | 4.469027 | 9.091837 | 20.741426 |
| Qini | 1.725444 | 1.078869 | 0.595827 | 3.294336 |
| Model incremental conversions | 27.2 | 15.270887 | 4 | 46 |
| Random expected incremental conversions | 27.003 | 8.397413 | 17.002 | 38.004 |
| Policy advantage | 0.197 | 12.029044 | -13.002 | 18.997 |

Only two of the five runs produced positive policy advantage.

### Interpretation

Performance varied considerably across different train/test splits.

The Random Forest showed promising results in some runs, but its estimated advantage over random targeting was not consistent.

Because both the split and model seed changed, this experiment combines evaluation-cohort variation, training-sample variation, and Random Forest stochasticity.

Five runs are insufficient to establish a precise estimate of generalization variability.

## 5. Fixed-Cohort Training-Sample Sensitivity

The fourth experiment held the test cohort and Random Forest random state fixed while changing the bootstrap training sample.

This was designed to isolate sensitivity to the training sample within the complete training pipeline.

### Experimental setup

- Training pool: 34,090 customers.
- Fixed test cohort: 8,523 customers.
- Test conversions: 83.
- Bootstrap seeds: 42, 21, 7, 100, 2026.
- Random Forest random state: 42 for every run.
- Targeting fraction: 50%.

The preprocessing pipeline was refitted for each bootstrap sample.

### Results

| Bootstrap seed | AUUC | Qini | Policy advantage |
|---:|---:|---:|---:|
| 42 | 9.986781 | -3.509933 | -9 |
| 21 | 14.320191 | 0.823477 | -1 |
| 7 | 12.485718 | -1.010996 | -1 |
| 100 | 15.063482 | 1.566767 | +1 |
| 2026 | 14.140556 | 0.643842 | -1 |

### Summary

| Metric | Mean | Standard deviation |
|---|---:|---:|
| AUUC | 13.199346 | 2.027746 |
| Qini | -0.297369 | 2.027746 |
| Model incremental conversions | 24.8 | 3.898718 |
| Random expected incremental conversions | 27.0 | 0.000000 |
| Policy advantage | -2.2 | 3.898718 |
| Mean predicted uplift | 0.006929 | 0.000104 |

Only one of the five bootstrap samples produced a positive policy advantage.

### Customer-selection overlap

| Targeting fraction | Minimum Jaccard | Maximum Jaccard |
|---|---:|---:|
| 10% | 0.250733 | 0.348617 |
| 20% | 0.330991 | 0.404448 |
| 50% | 0.516186 | 0.579103 |

### Interpretation

The model's average predicted uplift was relatively stable across bootstrap samples.

However, customer rankings and policy advantages varied substantially.

At 10% targeting, pairwise Jaccard similarity ranged from approximately 0.25 to 0.35. This indicates considerable variation in the highest-priority customer lists.

The results suggest that training-sample variation is an important source of instability.

## 6. Overall Findings

The experiments reveal several important observations:

1. The Random Forest T-Learner achieved promising policy results in some evaluations.
2. Bootstrap policy uncertainty on one fitted model showed a positive estimated advantage at 50% targeting.
3. Customer rankings changed when the evaluation cohort was resampled.
4. Performance varied across different train/test splits.
5. The controlled training-sample experiment showed that customer rankings and policy advantage were sensitive to the bootstrap training sample.
6. Stable average predicted uplift did not guarantee stable customer selection.

The results should not be interpreted as proof that the model has no useful heterogeneous treatment effects. They indicate that the current evidence is insufficient to establish reliable customer-level targeting performance.

## 7. Limitations

- The test cohort contains relatively few conversions, making uplift estimates noisy.
- Only five seeds were used in the repeated-training and controlled training-sample experiments.
- The bootstrap policy analysis holds model predictions fixed.
- Ranking stability is not the same as causal ranking accuracy.
- The fixed-cohort experiment refits preprocessing for each bootstrap sample.
- The policy benchmark uses a treatment probability of 0.50.
- Results are specific to this historical dataset and experimental design.
- The analysis does not establish performance on a future marketing campaign.

## 8. Model Readiness Recommendation

The Random Forest T-Learner should be considered an experimental model rather than a production-ready targeting solution.

A production targeting decision should require stronger evidence of:

- Consistent policy improvement over random targeting.
- Stable customer rankings.
- Reliable performance across repeated evaluation splits.
- Appropriate uncertainty quantification.
- Business-value improvement after accounting for campaign costs.

The current experiments do not provide sufficient evidence to recommend deployment.

## 9. Conclusion

Phase 9 demonstrated why uplift-model evaluation must go beyond a single AUUC or Qini score.

A model may show promising aggregate metrics while producing unstable customer-level recommendations.

The Random Forest T-Learner remains a useful experimental benchmark, but further validation is required before production deployment.

The next phase will consolidate model selection, document the final modeling decisions, and prepare the project for reproducible demonstration and deployment.
