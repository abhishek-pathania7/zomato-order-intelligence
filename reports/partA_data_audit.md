# Part A: data audit

## Cleaning log

| Step | Rows | Missing cells |
|---|---|---|
| raw | 12400 | 1245 |
| 1 remove duplicates | 12000 | 1200 |
| 2 standardise strings | 12000 | 1440 |
| 3 correct types | 12000 | 1440 |
| 4 remove impossible values | 11960 | 1437 |
| 5 train set after split (124 outliers flagged) | 9568 | 1148 |
| 5 test set after split (30 outliers flagged) | 2392 | 289 |
| 6 train set after imputation | 9568 | 0 |
| 6 test set after imputation | 2392 | 0 |

Outlier fences from the training set: -589.0 to 2059.0 INR. Flagged rows are kept.
Imputation values (training set only): {'distance_km': np.float64(3.56), 'prep_time_min': np.float64(18.2), 'rider_load': np.float64(2.0), 'weather': 'clear'}

## Mean delivery time, orders and cancellation rate by city and weather

| city | weather | mean_delivery_min | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

## Percentage of orders above 60 minutes by city

| city | pct_over_60_min |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

NumPy check: max abs difference 0.00e+00 (percentages) and 1.42e-14 (5 by 3 matrix).

## Skewness (training set)

| index | before_log | after_log |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0892 |
| order_value_inr | 10.5761 | 0.6671 |

## Three features most correlated with delivery_time_min

| index | correlation |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| rider_load | 0.1915 |

## Data-quality table

| dimension | defect | rows_affected | fixed_by_cleaning_step |
|---|---|---|---|
| accuracy | items equal to 0 or negative distance | 40 | 4 |
| completeness | missing cells in 4 columns (incl. text NA) | 1440 | 2 (NA) and imputation in task 4 |
| consistency | dates in day-first format | 2400 | 3 |
| consistency | city spelling, case and spaces | 1438 | 2 |
| consistency | order value stored as text | 1200 | 3 |
| timeliness | timestamps outside 2026-01-01 to 2026-04-30 | 0 | none needed |

## Hypothesis tests (alpha = 0.05)

Shapiro-Wilk p-values on 500-row samples: clear 2.175e-09, rain 9.232e-06. Both normal: False.

### Test 1: clear vs rain
- Test: Mann-Whitney U test
- H0: mean delivery time is equal in clear and rain
- H1: the means differ
- Statistic: 5216525.0000
- p-value: 3.27e-65
- Significance level: 0.05
- Decision: Rain changes delivery time, so the ETA model should use weather.

### Test 2: five cities
- Test: Kruskal-Wallis test
- H0: delivery time is the same in all five cities
- H1: at least one city differs
- Statistic: 2.9936
- p-value: 0.5589
- Significance level: 0.05
- Decision: No evidence that cities differ.

### Test 3: payment mode vs cancellation
- Test: chi-square test of independence
- H0: payment_mode and cancelled are independent
- H1: they are associated
- Statistic: 182.2249
- p-value: 2.917e-39
- Significance level: 0.05
- Decision: Payment mode and cancellation are linked.

### Observed frequencies

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

### Expected frequencies

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1810.2690 | 126.7310 |
| cod | 1701.8585 | 119.1415 |
| upi | 4577.5414 | 320.4586 |
| wallet | 852.3311 | 59.6689 |

### Test 4: 95 percent confidence interval
- Mean 53.917, s 14.557, n 9568
- 95 percent CI: 53.625 to 54.208 minutes
