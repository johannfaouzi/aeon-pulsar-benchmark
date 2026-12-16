# Benchmark: PULSAR in aeon, exact vs histogram quantiles

This repository checks the port of PULSAR to [aeon](https://github.com/aeon-toolkit/aeon), proposed in PR #XXXX, against the original implementation, and compares two ways of computing medians and interquartile ranges in it.

PULSAR (Cabello and Kulik, ICDM 2025; [original code](https://github.com/stevcabello/PULSAR)) is an interval-based time series classifier. It computes local statistics on dilated sliding intervals of several series representations, pools these sequences of statistics over hierarchical partitions, keeps the most discriminative pooled features by Fisher score, and averages the calibrated probabilities of an extra trees ensemble and a ridge classifier.

Medians and IQRs appear twice in PULSAR: as local statistics of the intervals and as pooling operators over the partitions. The original approximates them with a 64 bin histogram. The aeon port offers both methods through `quantile_method`:

- `"exact"`: linear interpolation between sorted values, as numpy does;
- `"histogram"`: the approximation of the original, which reproduces its features.

The questions are whether the exact method changes the accuracy, what it costs in run time, and how both aeon variants compare with the original.

## Reproducing the results

The benchmark tests the exact code of the pull request: `requirements.txt` installs aeon from the PR branch, pinned to a commit. The other dependencies are pinned to the versions used for the results. The results were obtained with Python 3.13.9 on macOS (Apple silicon).

```bash
python -m venv .venv && source .venv/bin/activate
make install    # pip install -r requirements.txt
make original   # clone the original implementation into external/PULSAR
make test       # aeon's PULSARTransformer gives the same features as the original
make quick      # a few minutes, to check that everything runs
```

Then, depending on the time available:

```bash
make analyze                    # seconds: rebuild report/ from the committed results/
make dataset DATASET=Coffee     # minutes: re-run one dataset and compare with results/
make full                       # hours: re-run everything (an interrupted run resumes)
```

`make accuracy PRESET=ucr112` runs the 112 equal-length univariate UCR datasets (days on a laptop). `make scaling` runs the synthetic experiment alone.

`results/` contains the raw results of the reported run: `accuracy.csv` and `scaling.csv`, with one row per run. `analysis/` contains the analysis summarised under Results below, with its figures; `make analyze` builds a separate, automatic report in `report/`. `results/environment-*.json` records the package versions, the aeon commit, the commit of the original implementation, the machine and the arguments. Without Make, the commands are in the `Makefile`, and `python benchmark.py accuracy --help` and `python benchmark.py scaling --help` list every option.

The datasets are downloaded by aeon from the UCR/UEA archive on first use. The original implementation uses `pyfftw` for the periodogram; if it is not installed, `benchmark.py` substitutes numpy's FFT, which gives the same values. When a class has fewer than 5 training cases, the original calibrates its classifiers with `cv="prefit"`, which scikit-learn removed after version 1.7; `benchmark.py` replaces it with `FrozenEstimator`, which gives the same probabilities (checked against scikit-learn 1.6.1, the version pinned by the original).

## Design

- **Variants:**
  - `original`: the authors' code at commit `ca06b4c`, with its default parameters;
  - `exact` and `histogram`: `PULSARClassifier` from aeon with the same default parameters and `quantile_method="exact"` or `"histogram"`.
- **Accuracy experiment:**
  - datasets: the `small` preset (15 UCR datasets, 10 to 1000 training cases, 24 to 1024 time points) and the `large` preset (10 UCR datasets with long series or many cases);
  - resamples: 10. Resample 0 is the original train/test split, and the others come from aeon's `stratified_resample_data`. Every variant sees the same splits, and resample `i` uses seed `i`;
  - metrics: test accuracy, fit time and predict time. For the aeon variants, the fit time is split into local statistics, pooling and Fisher score.
- **Scaling experiment:** synthetic random walks with two classes (a bump at a random position in class 1), with 100, 500 and 1000 cases and 100 to 2000 time points. Only the feature extraction is timed (transformer fit and transform), so that the classifiers do not hide the cost of the quantile method.
- **Timing:** the runs are sequential, and the aeon variants run on one thread (`--n-jobs 1`), like the original, so that the times are comparable. A warm-up run compiles the numba functions before the timed runs.
- **Comparison:** the tables report the mean over the resamples run by every variant, the average ranks, wins/ties/losses and two-sided Wilcoxon signed-rank tests across datasets. The critical difference diagram uses `aeon.visualisation.plot_critical_difference`.
- **Test:** `tests/test_matches_original.py` checks that the global (level 0) features of the histogram variant match those of the original on GunPoint and ArrowHead, and that both select the same number of features. The finer-level features depend on random draws of pooling operators, which use different random number generators in the two implementations.

## Results

The reported run is `make full`: 25 UCR datasets × 10 resamples × 3 variants, and the scaling experiment, on a MacBook Air (Apple silicon, 8 cores, macOS, Python 3.13.9), with aeon at commit `ec698da7` and the original at commit `ca06b4c`. The full analysis, with every table, is in [`analysis/REPORT.md`](analysis/REPORT.md), and the per-dataset means in [`analysis/per_dataset_summary.csv`](analysis/per_dataset_summary.csv).

**In short:** the three implementations are equally accurate. The histogram variant is faster than the original on every dataset; the exact variant is slower, and more so for long series. Exact quantiles cost run time and gain no accuracy, so the pull request keeps only the histogram method: the `quantile_method` parameter, which exists at commit `ec698da7` for this comparison, has been removed since.

### Accuracy

![Per-dataset differences in mean test accuracy between the implementations](analysis/accuracy_differences.png)

Each point is one dataset's difference in mean test accuracy (over the 10 resamples) between two implementations, in percentage points; the black tick is the median.

| | Mean accuracy (25 datasets) | Average rank |
|---|---|---|
| original | 0.9080 | 1.96 |
| exact | 0.9083 | 2.04 |
| histogram | 0.9084 | 2.00 |

| Comparison | Wins / ties / losses | Mean difference | Wilcoxon p |
|---|---|---|---|
| exact vs original | 10 / 3 / 12 | +0.03 pp | 0.82 |
| histogram vs original | 11 / 3 / 11 | +0.04 pp | 0.95 |
| exact vs histogram | 12 / 1 / 12 | −0.01 pp | 0.70 |

The median per-dataset difference is 0 in every comparison, and the 95% bootstrap confidence intervals of the mean differences lie within ±0.25 percentage points. For scale, the accuracy of a dataset varies from resample to resample with a median standard deviation of 1.4 points. The largest difference, +2.0 points for the exact variant on Beef, is 0.6 of a test case on average (30 test cases). The p-values are from two-sided exact Wilcoxon signed-rank tests across the 25 datasets, with ties at zero dropped.

### Run time

![Run time of the aeon variants relative to the original, per dataset](analysis/runtime_ratios.png)

Each point is one dataset's mean fit or predict time for an aeon variant, divided by the original's.

| | Total time, 250 runs (fit + predict) | Fit time vs original | Predict time vs original |
|---|---|---|---|
| original | 3.58 h | 1 | 1 |
| exact | 5.70 h | 1.34× (faster on 5/25 datasets) | 2.12× (faster on 0/25) |
| histogram | 2.99 h | 0.75× (faster on 25/25) | 0.64× (faster on 25/25) |

The ratios are geometric means over the datasets. Against the histogram variant, the exact variant takes 1.77× the fit time and 3.31× the predict time. Its extra cost is mainly in the pooling, the step that computes medians and IQRs over long partitions: 33% of its fit time against 10% for the histogram variant, and 2.1 to 6.8 times slower, the ratio rising with series length. On large training sets the classifiers take most of the fit time (ElectricDevices, with 8,926 training cases, fits in 529 to 545 s with every variant), which hides the cost of the quantile method there.

### Scaling of the feature extraction

![Feature extraction fit time against series length, on synthetic data](analysis/scaling_fit_time.png)

With the classifiers left out, the exact variant's fit time grows faster with series length than the others' (log-log slope 1.13 to 1.15, against 0.74 to 0.95 for the original and 0.83 to 0.86 for the histogram variant). It is 2.2 to 2.3 times slower than the histogram variant at 100 time points and 5.3 times slower at 2000. At 1000 cases of 2000 time points, the fit takes 38.0 s with the original, 121.0 s with the exact variant and 22.7 s with the histogram variant.

### Limitations

- One machine, one thread, sequential runs: absolute times will differ elsewhere, the ratios less so.
- The original's fit time is not split into stages, so on the UCR datasets its feature extraction and classifiers cannot be compared with the aeon variants' separately; the scaling experiment compares the feature extraction alone, with one run per size.
- 25 datasets chosen to span sizes and lengths, not the whole UCR archive.
