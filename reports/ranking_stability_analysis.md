# Random Forest Ranking Stability Analysis

## 1. Objective

This analysis evaluates how consistently the Random Forest T-Learner selects customers with the highest predicted uplift when the held-out evaluation sample is resampled.

The analysis considers three targeting fractions: 10%, 20%, and 50%.

## 2. Methodology

- Model: Random Forest T-Learner
- Dataset: Hillstrom Email Marketing Dataset
- Evaluation sample: 8,523 customers
- Train/test split: 80/20
- Random state: 42
- Bootstrap repetitions: 200
- Targeting fractions: 10%, 20%, 50%
- Ranking metric: Jaccard similarity

The fitted model and its predictions are held fixed.

For each bootstrap repetition:

1. Sample test customer indices with replacement.
2. Rank the sampled customers by their fixed predicted uplift.
3. Select the top fraction of sampled records.
4. Map selected records back to their original customer indices.
5. Remove repeated customer indices.
6. Calculate Jaccard similarity between the bootstrap selection and the original full-test-set top-k selection.

Jaccard similarity is:

J(A, B) = |A intersection B| / |A union B|

## 3. Results

| Targeting fraction | Reference customers selected | Mean unique bootstrap customers | Mean Jaccard similarity | Standard deviation |
|---|---:|---:|---:|---:|
| 10% | 853 | 538.2 | 0.6185 | 0.0179 |
| 20% | 1,705 | 1,077.8 | 0.6235 | 0.0121 |
| 50% | 4,262 | 2,690.0 | 0.6271 | 0.0068 |

### Jaccard percentile ranges

| Targeting fraction | 2.5th percentile | 97.5th percentile |
|---|---:|---:|
| 10% | 0.5739 | 0.6460 |
| 20% | 0.5950 | 0.6429 |
| 50% | 0.6127 | 0.6382 |

These are percentiles of the bootstrap similarity distribution, not confidence intervals for a population-level ranking-stability parameter.

## 4. Interpretation

Mean Jaccard similarity is approximately 0.62 for all three targeting fractions.

The 50% targeting group has the highest observed mean similarity (0.6271), while the 10% group has the lowest (0.6185).

The standard deviation of similarity decreases as the targeting fraction increases.

The results show substantial but incomplete overlap between bootstrap selections and the original full-test-set selections.

## 5. Important methodological limitations

### Bootstrap sampling affects overlap

Sampling with replacement means that some original customers are absent from a bootstrap sample, while others appear multiple times.

Because repeated customer indices are deduplicated before calculating Jaccard similarity, the number of unique selected customers is lower than the original target-group size.

Therefore, the Jaccard score reflects both sample inclusion variation and changes in selected membership.

### Fixed model predictions

The Random Forest is not retrained in each bootstrap repetition. This analysis measures selection stability conditional on the fitted model and its predictions.

It does not measure how much rankings would change if the model were retrained using different training samples.

### No customer identifier

The dataset does not contain a dedicated customer ID in the inspected columns. Original row positions are used as customer identifiers within this analysis only.

## 6. Conclusion

The Random Forest's bootstrap selections show mean Jaccard similarity around 0.62 at all three targeting fractions.

This is a useful descriptive selection-overlap diagnostic, but it should not be interpreted as ranking accuracy or evidence of retraining stability.

Further analysis should examine model retraining across repeated training samples and evaluate whether the model consistently outperforms random targeting under those alternative fits.

**Current conclusion:** moderate selection overlap under fixed-model bootstrap resampling; retraining stability remains untested.