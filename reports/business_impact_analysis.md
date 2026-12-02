# Business Impact Analysis and Targeting Strategy

## 1. Executive Summary

This analysis compares three customer targeting strategies for the Hillstrom email marketing experiment:

1. Uplift targeting using predicted incremental conversion probability.
2. Treatment-response targeting using predicted conversion probability under email treatment.
3. Random targeting without model-based ranking.

The Random Forest T-Learner was evaluated on a held-out test set of 8,523 customers.

Uplift targeting showed promising results at 30% and 50% campaign capacity. However, it did not consistently outperform random targeting or treatment-response targeting at smaller campaign capacities.

These findings are exploratory and do not establish production-ready campaign effectiveness.

## 2. Evaluation Design

### Dataset and experimental groups

- Dataset: Hillstrom Email Marketing Dataset.
- Treatment: Mens E-Mail.
- Control: No E-Mail.
- Primary outcome: Conversion.
- Eligible customers: 42,613.
- Training customers: 34,090.
- Test customers: 8,523.
- Train/test split: 80/20.
- Random state: 42.
- Stratification: Treatment assignment.

The Womens E-Mail group was excluded from this binary experiment.

### Model

Random Forest T-Learner with separate treatment and control classifiers.

Parameters:

- `n_estimators=300`
- `min_samples_leaf=20`
- `max_features=sqrt`
- `random_state=42`
- `n_jobs=-1`

Potential outcome predictions:

- `mu1`: estimated conversion probability under email treatment.
- `mu0`: estimated conversion probability under control.
- Predicted uplift: `mu1 - mu0`.

## 3. Targeting Strategies

### Uplift targeting

Customers are ranked by predicted uplift:

`predicted_uplift = mu1 - mu0`

Customers with the highest estimated incremental response are selected first.

### Treatment-response targeting

Customers are ranked by `mu1`, their estimated conversion probability under email treatment.

This is a treatment-response baseline, not a separately trained conventional propensity model.

### Random targeting

Customers are selected randomly without using model scores.

Both model-based strategies use the same random selections for each campaign capacity when calculating their random benchmark.

## 4. Evaluation Method

Incremental conversions are estimated using inverse-propensity weighting.

For a selected customer group:

`IPW = T*Y/p - (1-T)*Y/(1-p)`

Where:

- `T` is observed treatment assignment.
- `Y` is observed conversion outcome.
- `p` is the observed treatment-assignment proportion.

The contributions are summed over selected customers.

The random benchmark is generated using 1,000 random selections at each campaign capacity.

Random-selection percentiles describe variability across random selections. They are not confidence intervals for true policy value or for the difference between targeting strategies.

## 5. Results

### Estimated incremental conversions

| Campaign capacity | Customers selected | Uplift targeting | Treatment-response targeting | Random benchmark |
|---|---:|---:|---:|---:|
| 10% | 853 | 3.998 | -0.002 | 5.174 |
| 20% | 1,705 | 9.995 | 17.994 | 10.368 |
| 30% | 2,557 | 21.992 | 15.993 | 16.120 |
| 50% | 4,262 | 45.988 | 35.987 | 26.964 |

### Advantage over random targeting

| Campaign capacity | Uplift advantage | Treatment-response advantage |
|---|---:|---:|
| 10% | -1.176 | -5.176 |
| 20% | -0.373 | 7.626 |
| 30% | 5.872 | -0.127 |
| 50% | 19.024 | 9.023 |

### Interpretation

- At 10% capacity, neither model-based strategy outperformed random targeting.
- At 20%, treatment-response targeting performed better than uplift targeting.
- At 30%, uplift targeting outperformed both alternatives.
- At 50%, uplift targeting produced the highest estimated incremental conversion count.

The results suggest that uplift ranking may be useful when campaign capacity is moderate or relatively high, but the advantage is not consistent across all targeting fractions.

## 6. Business Recommendation

The Random Forest T-Learner is a promising experimental targeting candidate, not a validated production campaign policy.

For a hypothetical campaign with 50% contact capacity, uplift targeting estimated approximately 46 incremental conversions compared with approximately 27 under its random benchmark.

This estimate should not be interpreted as a guaranteed outcome.

Before using the model in a live marketing campaign, further validation should include:

- Repeated training and evaluation splits.
- Independent randomized campaign validation.
- Uncertainty estimates for policy-value differences.
- Contact costs and contribution margin.
- Campaign-level budget constraints.
- Monitoring for changes in customer response behavior.

## 7. Limitations

1. The results come from one held-out split.
2. Phase 9 identified sensitivity to training samples and evaluation splits.
3. Random-selection percentiles are not confidence intervals for model superiority.
4. Individual treatment effects are not directly observable.
5. Treatment-response ranking is not a conventional untreated purchase-propensity model.
6. The analysis does not calculate campaign profit or ROI.
7. No contact cost, gross margin, or campaign budget assumptions have been supplied.
8. Historical experimental results do not guarantee future campaign performance.

## 8. Final Conclusion

Uplift targeting showed promising potential over treatment-response and random targeting at 30% and 50% campaign capacity in this held-out evaluation.

However, the model's previously observed reliability limitations mean that these results should be treated as exploratory.

The appropriate next step is a prospective randomized validation campaign with pre-defined targeting and control policies.

**Model status: Experimental candidate — not approved for autonomous production targeting.**