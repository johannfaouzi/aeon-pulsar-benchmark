# PULSAR in aeon: exact vs histogram quantiles, and the original

Analysis of the `aeon-pulsar-benchmark` results: aeon at commit `ec698da7`, the original PULSAR at commit `ca06b4c`, scikit-learn 1.9.1, numba 0.68.1, on one 8-core Arm laptop. Every run was sequential and single-threaded.

## Summary

- **Accuracy: the three implementations are indistinguishable.** Over 25 UCR datasets × 10 resamples, the mean accuracies are 0.9080 (original), 0.9083 (exact port) and 0.9084 (histogram port). No pairwise difference is significant (exact Wilcoxon p ≥ 0.70), and the median per-dataset difference is 0 in every comparison.
- **Run time: the histogram port is the fastest, the exact port the slowest.** Over all 250 runs, the total time (fit + predict) was 2.99 h for the histogram port, 3.58 h for the original and 5.70 h for the exact port. The histogram port fits and predicts faster than the original on all 25 datasets; the exact port is slower on most, increasingly so with series length.
- **The cost of exact quantiles is in the pooling and grows with series length.** In feature extraction alone, the exact port's fit time grows faster with series length (log-log slope 1.13–1.15) than the original's (0.74–0.95) and the histogram port's (0.83–0.86), so it is 2.2–2.3× slower than the histogram port at 100 time points and 5.3× slower at 2000.
- **Recommendation:** exact quantiles buy no accuracy and cost 1.8× in fit time and 3.3× in predict time (geometric means over datasets). Make `quantile_method="histogram"` the default, which also matches the published method, or drop the option.

## Accuracy

![Per-dataset accuracy differences between the implementations](accuracy_differences.png)

Each point is one dataset's difference in mean test accuracy (10 resamples) between two implementations, in percentage points; the black tick is the median. The p-values are two-sided exact Wilcoxon signed-rank tests across the 25 datasets, with ties at zero dropped. The largest difference, +2.0 pp for the exact port on Beef, is 0.6 of a test case on average (30 test cases).

Mean test accuracy over 10 resamples, datasets in order of series length:

| Dataset | Original | Exact | Histogram |
|---|---|---|---|
| ItalyPowerDemand | 0.9649 | 0.9636 | 0.9641 |
| ElectricDevices | 0.8838 | 0.8839 | 0.8823 |
| ECG200 | 0.8940 | 0.8890 | 0.8930 |
| SwedishLeaf | 0.9682 | 0.9694 | 0.9686 |
| FaceAll | 0.9721 | 0.9730 | 0.9720 |
| GunPoint | 0.9887 | 0.9887 | 0.9887 |
| Wafer | 0.9993 | 0.9992 | 0.9993 |
| Adiac | 0.8182 | 0.8148 | 0.8143 |
| Strawberry | 0.9778 | 0.9765 | 0.9784 |
| ArrowHead | 0.8543 | 0.8566 | 0.8589 |
| Coffee | 1.0000 | 1.0000 | 1.0000 |
| Lightning7 | 0.7781 | 0.7781 | 0.7740 |
| Beef | 0.7967 | 0.8167 | 0.8100 |
| FordA | 0.9853 | 0.9842 | 0.9852 |
| Earthquakes | 0.7388 | 0.7324 | 0.7353 |
| Car | 0.9133 | 0.9133 | 0.9167 |
| Computers | 0.8300 | 0.8300 | 0.8284 |
| NonInvasiveFetalECGThorax1 | 0.9549 | 0.9566 | 0.9553 |
| UWaveGestureLibraryAll | 0.9775 | 0.9778 | 0.9780 |
| Mallat | 0.9700 | 0.9717 | 0.9753 |
| StarLightCurves | 0.9817 | 0.9819 | 0.9818 |
| SemgHandMovementCh2 | 0.8620 | 0.8596 | 0.8591 |
| EthanolLevel | 0.7952 | 0.7944 | 0.7962 |
| HandOutlines | 0.9389 | 0.9386 | 0.9397 |
| Rock | 0.8560 | 0.8580 | 0.8560 |

Pairwise comparisons of the dataset means (wins are for the first variant):

| Comparison | Wins | Ties | Losses | Mean difference | Exact Wilcoxon p |
|---|---|---|---|---|---|
| exact vs original | 10 | 3 | 12 | +0.03 pp | 0.82 |
| histogram vs original | 11 | 3 | 11 | +0.04 pp | 0.95 |
| exact vs histogram | 12 | 1 | 12 | -0.01 pp | 0.70 |

95% bootstrap confidence intervals of the mean difference over datasets: exact − original [−0.11, +0.24] pp, histogram − original [−0.08, +0.19] pp, exact − histogram [−0.10, +0.08] pp. Across the 250 paired runs, the exact port matched the original's accuracy exactly in 68 runs and the histogram port in 73. For scale, the accuracy of a dataset varies across resamples with a median standard deviation of 1.4 pp.

## Run time

![Run time of the aeon ports relative to the original](runtime_ratios.png)

Each point is one dataset's mean fit or predict time for an aeon port, divided by the original's.

Total time over all 250 runs:

| Variant | Fit (h) | Predict (h) | Total (h) |
|---|---|---|---|
| original | 2.65 | 0.93 | 3.58 |
| exact | 3.58 | 2.12 | 5.7 |
| histogram | 2.43 | 0.56 | 2.99 |

Per-dataset time ratios (exact Wilcoxon p < 0.001 for every comparison):

|  | Geometric mean | Range | First faster on |
|---|---|---|---|
| Fit: exact / original | 1.34× | 0.80–2.45× | 5/25 |
| Fit: histogram / original | 0.75× | 0.48–0.99× | 25/25 |
| Fit: exact / histogram | 1.77× | 1.03–3.47× | 0/25 |
| Predict: exact / original | 2.12× | 1.55–3.66× | 0/25 |
| Predict: histogram / original | 0.64× | 0.52–0.93× | 25/25 |
| Predict: exact / histogram | 3.31× | 1.81–5.79× | 0/25 |

Where the fit time of the aeon ports goes, over all runs (other = series representations, scaling and the classifiers):

| Variant | Local statistics (%) | Pooling (%) | Fisher score (%) | Other (%) |
|---|---|---|---|---|
| exact | 9.9 | 32.6 | 0.2 | 57.2 |
| histogram | 5.0 | 10.4 | 0.2 | 84.4 |

The classifiers dominate the fit time on large training sets (on ElectricDevices, with 8,926 training cases, the three implementations fit in 529–545 s), which hides the quantile method's cost there. Exact quantiles make the pooling 2.1–6.8× slower than the histogram (geometric mean 3.5×), the ratio rising with series length, and the local statistics about 3× slower.

## Scaling of the feature extraction

![Feature extraction fit time against series length](scaling_fit_time.png)

Synthetic two-class random walks, one run per size; only the transformer is timed.

Transformer fit time (s):

| Cases × time points | Original | Exact | Histogram |
|---|---|---|---|
| 100 × 100 | 0.45 | 0.41 | 0.19 |
| 100 × 250 | 0.80 | 1.09 | 0.38 |
| 100 × 500 | 1.28 | 2.37 | 0.65 |
| 100 × 1000 | 2.27 | 5.33 | 1.19 |
| 100 × 2000 | 4.14 | 12.20 | 2.28 |
| 500 × 100 | 1.22 | 1.98 | 0.87 |
| 500 × 250 | 2.68 | 5.28 | 1.80 |
| 500 × 500 | 5.00 | 11.85 | 3.15 |
| 500 × 1000 | 9.64 | 26.55 | 5.89 |
| 500 × 2000 | 19.13 | 60.49 | 11.36 |
| 1000 × 100 | 2.20 | 3.89 | 1.72 |
| 1000 × 250 | 5.04 | 10.63 | 3.58 |
| 1000 × 500 | 9.60 | 23.54 | 6.30 |
| 1000 × 1000 | 19.01 | 53.06 | 11.77 |
| 1000 × 2000 | 38.03 | 120.96 | 22.73 |

## Caveats

- One machine, one thread, sequential runs; absolute times will differ elsewhere, the ratios less so.
- The original's fit time is not split into stages, so its feature extraction and classifiers cannot be compared separately on the UCR data; the scaling experiment compares the feature extraction alone.
- 25 datasets chosen to span sizes and lengths, not the full UCR archive.
- For datasets with a class of fewer than 5 training cases, the original's `cv="prefit"` calibration was replaced by scikit-learn's `FrozenEstimator`, which gives the same probabilities.

`per_dataset_summary.csv` has the sizes, mean accuracies and mean fit and predict times of every dataset.
