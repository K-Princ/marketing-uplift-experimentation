
# Fixed-Cohort Training-Sample Sensitivity Analysis

## 1. Objective

This experiment evaluates how sensitive the Random Forest T-Learner is to changes in its training sample.

Unlike the earlier repeated-training experiment, this experiment holds the evaluation cohort and Random Forest random state fixed while changing the bootstrap training sample.

The goal is to isolate training-sample sensitivity in the complete model-training pipeline.

## 2. Experimental Design

- Training pool: 34,090 customers
- Fixed test cohort: 8,523 customers
- Test conversions: 83
- Bootstrap seeds: 42, 21, 7, 100, 2026
- Random Forest random state: 42 for every run
- Targeting fraction for policy comparison: 50%
- Model: Random Forest T-Learner
- Number of trees: 300
- Minimum samples per leaf: 20
- Maximum features: sqrt

Bootstrap sampling is performed separately within the four treatment/outcome strata, preserving each stratum's original sample count.

For each bootstrap sample:
1. Resample the training observations.
2. Fit the preprocessing pipeline on that sample.
3. Train separate treatment and control Random Forest models.
4. Predict potential outcomes on the same fixed test cohort.
5. Calculate predicted uplift as the difference between treatment and control predictions.
6. Evaluate AUUC, Qini, policy advantage, and customer-selection overlap.

The preprocessing pipeline is refitted for each bootstrap sample. Therefore, the experiment measures sensitivity of the complete training pipeline.

## 3. Results

| Bootstrap seed | AUUC | Qini | Policy advantage |
|---:|---:|---:|---:|
| 42 | 9.986781 | -3.509933 | -9 |
| 21 | 14.320191 | 0.823477 | -1 |
| 7 | 12.485718 | -1.010996 | -1 |
| 100 | 15.063482 | 1.566767 | +1 |
| 2026 | 14.140556 | 0.643842 | -1 |

### Summary statistics

| Metric | Mean | Standard deviation | Minimum | Maximum |
|---|---:|---:|---:|---:|
| Test ATE | 0.006334 | 0.000000 | 0.006334 | 0.006334 |
| AUUC | 13.199346 | 2.027746 | 9.986781 | 15.063482 |
| Qini | -0.297369 | 2.027746 | -3.509933 | 1.566767 |
| Model incremental conversions | 24.8 | 3.898718 | 18 | 28 |
| Random expected incremental conversions | 27.0 | 0.000000 | 27 | 27 |
| Policy advantage | -2.2 | 3.898718 | -9 | 1 |
| Mean predicted uplift | 0.006929 | 0.000104 | 0.006827 | 0.007098 |
| Median predicted uplift | 0.004193 | 0.000248 | 0.003796 | 0.004446 |

Only one of the five bootstrap training samples produced a positive policy advantage over random targeting at 50%.

## 4. Customer-Selection Stability

Pairwise Jaccard similarity was calculated between the selected customer sets from different bootstrap-trained models.

| Targeting fraction | Minimum Jaccard | Maximum Jaccard |
|---|---:|---:|
| 10% | 0.250733 | 0.348617 |
| 20% | 0.330991 | 0.404448 |
| 50% | 0.516186 | 0.579103 |

The top 10% customer selections show particularly low overlap.

This indicates that different bootstrap training samples produce substantially different high-priority customer lists.

## 5. Interpretation

The average predicted uplift is relatively stable across bootstrap samples. However, the customer rankings and estimated policy advantages are not equally stable.

This distinction matters for marketing deployment. A targeting model must not only estimate an overall treatment effect but also reliably identify which customers are expected to benefit most.

The results do not demonstrate a consistent advantage over random targeting.

The Random Forest T-Learner therefore requires further validation before it can be recommended for deployment.

## 6. Limitations

- Only five bootstrap training samples were evaluated.
- The test cohort contains 83 conversions, making subgroup-level estimates noisy.
- The model is evaluated on one fixed test cohort.
- The bootstrap procedure measures sensitivity to training observations, including preprocessing variation.
- The policy-value estimate uses a treatment probability of 0.50.
- The experiment does not measure uncertainty from retraining across entirely new datasets.
- Jaccard similarity measures selection overlap, not whether the selected customers are truly the customers with the highest individual treatment effects.
- Results are conditional on the fitted model and the chosen evaluation design.

## 7. Conclusion

The Random Forest T-Learner has shown promising uplift performance in some evaluations, but its targeting recommendations are sensitive to training-sample variation.

The current evidence is insufficient to establish a reliable targeting advantage over random selection.

Model selection should prioritize consistent policy performance and stable customer rankings rather than relying only on a favorable AUUC or Qini result from a single split.
