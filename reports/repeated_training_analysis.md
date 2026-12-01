# Random Forest Repeated Training Analysis

## 1. Objective

This experiment evaluates how Random Forest T-Learner performance changes across different train/test splits and model random seeds.

The primary business question is whether the model consistently outperforms expected random targeting when selecting the top 50% of customers by predicted uplift.

## 2. Experimental setup

- Dataset: Hillstrom Email Marketing Dataset
- Experiment groups: Mens E-Mail versus No E-Mail
- Outcome: conversion
- Train/test split: 80/20
- Stratification: treatment assignment
- Random seeds: 42, 21, 7, 100, 2026
- Model: Random Forest T-Learner
- Number of trees per outcome model: 300
- Minimum samples per leaf: 20
- Maximum features: sqrt
- Targeting fraction: 50%
- Assumed treatment probability: 0.50

Each run uses a different stratified train/test split. The model random state is also changed to match the run seed. Preprocessing is fitted separately on each training sample.

## 3. Results by run

| Seed | Test conversions | Test ATE | AUUC | Qini | Model advantage |
|---:|---:|---:|---:|---:|---:|
| 42 | 83 | 0.006334 | 16.7911 | 3.2943 | +18.997 |
| 21 | 85 | 0.003987 | 9.0918 | 0.5958 | -13.002 |
| 7 | 80 | 0.007507 | 16.8558 | 0.8586 | -2.004 |
| 100 | 69 | 0.004926 | 12.6307 | 2.1335 | +2.998 |
| 2026 | 98 | 0.008914 | 20.7414 | 1.7449 | -6.004 |

## 4. Summary statistics

| Metric | Mean | Standard deviation | Minimum | Maximum |
|---|---:|---:|---:|---:|
| Observed test ATE | 0.006334 | 0.001970 | 0.003987 | 0.008914 |
| AUUC | 15.222158 | 4.469027 | 9.091837 | 20.741426 |
| Qini coefficient | 1.725444 | 1.078869 | 0.595827 | 3.294336 |
| Model incremental conversions | 27.200 | 15.270887 | 4.000 | 46.000 |
| Expected random incremental conversions | 27.003168 | 8.397413 | 17.001995 | 38.004459 |
| Model advantage | 0.196832 | 12.029044 | -13.001995 | 18.996832 |
| Mean predicted uplift | 0.006858 | 0.000463 | 0.006338 | 0.007490 |

## 5. Interpretation

### 5.1 Targeting policy performance

The estimated 50% targeting advantage is positive in two of the five runs and negative in three.

The average estimated advantage is approximately 0.197 incremental conversions, with a standard deviation of approximately 12.029.

This indicates that the positive result from the original seed-42 experiment is not consistently reproduced across these five runs.

### 5.2 Uplift ranking metrics

AUUC ranges from approximately 9.09 to 20.74.

The Qini coefficient is positive in all five runs, but its magnitude varies substantially.

Positive ranking metrics do not guarantee that a particular targeting policy will consistently produce positive business value.

### 5.3 Overall treatment effect

The observed test ATE is positive in all five runs, ranging from approximately 0.399 to 0.891 percentage points.

This describes the treatment-control conversion difference in the respective test samples. It does not establish that the model can reliably identify which customers benefit most.

## 6. Limitations

### Different training and test samples

Both the training/test split and model random seed change across runs. The observed metric variation therefore combines training variation and evaluation-sample variation.

This experiment does not isolate the effect of retraining alone.

### Small number of runs

Five runs provide an initial robustness diagnostic, not a definitive estimate of performance variability.

### Sparse conversion outcome

The test sets contain between 69 and 98 conversions. This makes uplift ranking and targeting policy estimates sensitive to a relatively small number of outcomes.

### Treatment probability assumption

The inverse-propensity-weighted policy evaluation assumes a treatment probability of 0.50. The exact assignment probability should be verified from the experiment documentation.

### No customer-level identity

The inspected dataset has no dedicated customer ID. Since test samples differ across runs, this experiment does not compare the overlap of selected individual customers across independently trained models.

## 7. Conclusion

The Random Forest T-Learner demonstrates positive overall treatment-control differences and positive Qini coefficients across the five runs.

However, its 50% targeting advantage is inconsistent: only two of five runs produce a positive estimate. The average advantage is close to zero relative to its observed variability.

The original seed-42 result should therefore not be treated as representative evidence of reliable targeting performance.

**Current conclusion:** the Random Forest is a promising experimental model, but its business targeting advantage has not demonstrated sufficient robustness across repeated train/test splits.

Further evaluation should isolate training variation using a fixed evaluation cohort and multiple training samples, where the data structure permits it.