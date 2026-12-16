"""Benchmark the aeon port of PULSAR against the original implementation.

Three variants are compared:

- ``original``: the authors' implementation (https://github.com/stevcabello/PULSAR),
  cloned into ``external/PULSAR`` by ``make original``.
- ``exact``: ``PULSARClassifier(quantile_method="exact")`` from aeon.
- ``histogram``: ``PULSARClassifier(quantile_method="histogram")`` from aeon, which
  reproduces the 64 bin approximation of medians and IQRs of the original.

Two experiments:

``accuracy``
    UCR datasets x resamples. Records the test accuracy, the fit and predict times
    and, for the aeon variants, the time spent in the local statistics, the pooling
    and the Fisher score during fit. All variants see the same splits and seeds.
``scaling``
    Synthetic two-class data on a grid of (n_cases, n_timepoints). Times the
    feature extraction only (transformer fit and transform), so that the cost of
    the quantile method is not hidden by the classifiers.

The runs are sequential and the aeon variants use one thread by default
(``--n-jobs 1``), like the original, so that the times are comparable. Results
are appended to CSV files row by row; an interrupted run resumes where it
stopped.
"""

import argparse
import contextlib
import csv
import importlib.metadata
import io
import json
import os
import platform
import random
import sys
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ORIGINAL_PATH = HERE / "external" / "PULSAR"
VARIANTS = ("original", "exact", "histogram")
PRESETS = {
    "quick": ["GunPoint", "ItalyPowerDemand"],
    # 15 datasets, 10 to 1000 train cases, length 24 to 1024
    "small": [
        "Coffee",
        "ECG200",
        "GunPoint",
        "ItalyPowerDemand",
        "ArrowHead",
        "Beef",
        "Car",
        "Lightning7",
        "Adiac",
        "SwedishLeaf",
        "FaceAll",
        "Strawberry",
        "Computers",
        "Earthquakes",
        "Wafer",
    ],
    # long series or many cases, where the quantile method matters most
    "large": [
        "Mallat",
        "StarLightCurves",
        "HandOutlines",
        "FordA",
        "ElectricDevices",
        "UWaveGestureLibraryAll",
        "NonInvasiveFetalECGThorax1",
        "Rock",
        "SemgHandMovementCh2",
        "EthanolLevel",
    ],
}
ACCURACY_FIELDS = [
    "dataset",
    "resample",
    "variant",
    "n_jobs",
    "n_train",
    "n_test",
    "n_timepoints",
    "n_classes",
    "accuracy",
    "fit_s",
    "predict_s",
    "local_s",
    "pool_s",
    "fisher_s",
    "n_features",
]
SCALING_FIELDS = [
    "n_cases",
    "n_timepoints",
    "variant",
    "n_jobs",
    "fit_s",
    "transform_s",
    "local_s",
    "pool_s",
    "fisher_s",
    "n_features",
]


# ---------------------------------------------------------------------------
# Timing of the internals of the aeon port
# ---------------------------------------------------------------------------

_TIMES = {"local": 0.0, "pool": 0.0, "fisher": 0.0}


def instrument_port():
    """Wrap the numba kernels and the Fisher score of the aeon port with timers."""
    import aeon.transformations.collection.interval_based._pulsar as module

    def timed(name, function):
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                _TIMES[name] += time.perf_counter() - start

        return wrapper

    for name, attribute in (
        ("local", "_local_statistic_sequences"),
        ("pool", "_pool_partitions"),
        ("fisher", "_fisher_scores"),
    ):
        setattr(module, attribute, timed(name, getattr(module, attribute)))


def reset_times():
    for name in _TIMES:
        _TIMES[name] = 0.0


def recorded_times():
    return {f"{name}_s": round(value, 4) for name, value in _TIMES.items()}


NO_TIMES = {"local_s": "", "pool_s": "", "fisher_s": ""}


# ---------------------------------------------------------------------------
# The original implementation
# ---------------------------------------------------------------------------


def import_original(path=ORIGINAL_PATH):
    """Import the original PULSAR class, with a numpy stand-in for pyfftw."""
    path = Path(path)
    if not (path / "pulsar.py").exists():
        raise SystemExit(
            f"The original implementation is not in {path}: run `make original`, "
            "or leave out the original variant with --variants exact histogram."
        )
    try:
        import pyfftw  # noqa: F401
    except ImportError:
        # pyfftw is only used for the periodogram; numpy gives the same values.
        fake = types.ModuleType("pyfftw")
        fake.builders = types.SimpleNamespace(fft=lambda X: lambda: np.fft.fft(X))
        sys.modules["pyfftw"] = fake
    sys.path.insert(0, str(path))
    import pulsar

    # When a class has fewer than 5 training cases, the original calibrates with
    # cv="prefit", which scikit-learn removed after 1.7. FrozenEstimator replaces it
    # and gives the same probabilities.
    pulsar.CalibratedClassifierCV = _calibrated_classifier
    return pulsar.PULSAR


def _calibrated_classifier(estimator, method="sigmoid", cv=None):
    """CalibratedClassifierCV, with cv="prefit" mapped to FrozenEstimator."""
    from sklearn.calibration import CalibratedClassifierCV

    if isinstance(cv, str) and cv == "prefit":
        from sklearn.frozen import FrozenEstimator

        return CalibratedClassifierCV(FrozenEstimator(estimator), method=method)
    return CalibratedClassifierCV(estimator, method=method, cv=cv)


# ---------------------------------------------------------------------------
# Running one variant
# ---------------------------------------------------------------------------


def run_classifier(variant, Xtr, ytr, Xte, seed, n_jobs, PULSAR):
    """Fit and predict one variant; return predictions, times and feature count."""
    reset_times()
    if variant == "original":
        classes, ytr_int = np.unique(ytr, return_inverse=True)
        random.seed(seed)
        np.random.seed(seed)
        model = PULSAR()
        with contextlib.redirect_stdout(io.StringIO()):
            start = time.perf_counter()
            model.fit(Xtr[:, 0, :].astype(np.float32), ytr_int)
            fit_s = time.perf_counter() - start
            start = time.perf_counter()
            # The original returns class indices, not labels.
            pred = classes[model.predict(Xte[:, 0, :].astype(np.float32))]
            predict_s = time.perf_counter() - start
        return pred, fit_s, predict_s, NO_TIMES, model.scaler.n_features_in_

    from aeon.classification.interval_based import PULSARClassifier

    model = PULSARClassifier(quantile_method=variant, random_state=seed, n_jobs=n_jobs)
    start = time.perf_counter()
    model.fit(Xtr, ytr)
    fit_s = time.perf_counter() - start
    times = recorded_times()  # fit only
    start = time.perf_counter()
    pred = model.predict(Xte)
    predict_s = time.perf_counter() - start
    return pred, fit_s, predict_s, times, model.transformer_.n_features_out_


def run_transformer(variant, X, y, n_jobs, PULSAR):
    """Feature extraction only; return fit and transform times and feature count."""
    reset_times()
    if variant == "original":
        random.seed(0)
        np.random.seed(0)
        model = PULSAR()
        Z = X[:, 0, :].astype(np.float32)
        with contextlib.redirect_stdout(io.StringIO()):
            start = time.perf_counter()
            Xt = model.fit_transform(Z, y)
            fit_s = time.perf_counter() - start
            start = time.perf_counter()
            model.transform(Z)
            transform_s = time.perf_counter() - start
        return fit_s, transform_s, NO_TIMES, Xt.shape[1]

    from aeon.transformations.collection.interval_based import PULSARTransformer

    model = PULSARTransformer(quantile_method=variant, random_state=0, n_jobs=n_jobs)
    start = time.perf_counter()
    Xt = model.fit_transform(X, y)
    fit_s = time.perf_counter() - start
    times = recorded_times()  # fit only
    start = time.perf_counter()
    model.transform(X)
    transform_s = time.perf_counter() - start
    return fit_s, transform_s, times, Xt.shape[1]


def warm_up(variants, n_jobs, PULSAR):
    """Compile the numba functions so that the first timed run is not penalised."""
    rng = np.random.RandomState(0)
    X = rng.normal(size=(20, 1, 60))
    y = np.repeat([0, 1], 10)
    for variant in variants:
        run_classifier(variant, X, y, X, 0, n_jobs, PULSAR)
        run_transformer(variant, X, y, n_jobs, PULSAR)
    reset_times()


# ---------------------------------------------------------------------------
# Results files
# ---------------------------------------------------------------------------


def done_keys(path, key_fields):
    if not path.exists():
        return set()
    with open(path) as f:
        return {tuple(row[k] for k in key_fields) for row in csv.DictReader(f)}


def append_row(path, fields, row):
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new:
            writer.writeheader()
        writer.writerow(row)


def original_commit():
    head = ORIGINAL_PATH / ".git" / "HEAD"
    if not head.exists():
        return None
    ref = head.read_text().strip()
    if ref.startswith("ref: "):
        ref_file = ORIGINAL_PATH / ".git" / ref[5:]
        return ref_file.read_text().strip() if ref_file.exists() else ref
    return ref


def save_environment(args):
    """Record the versions, machine and arguments of the run."""
    packages = [
        "aeon",
        "numpy",
        "scipy",
        "scikit-learn",
        "numba",
        "pandas",
        "statsmodels",
        "pyfftw",
    ]
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    try:  # commit of aeon when installed from git (PEP 610)
        url = json.loads(
            importlib.metadata.distribution("aeon").read_text("direct_url.json")
        )
        versions["aeon_source"] = url.get("url")
        versions["aeon_commit"] = url.get("vcs_info", {}).get("commit_id")
    except (TypeError, ValueError, FileNotFoundError):
        pass
    versions["pulsar_original_commit"] = original_commit()
    environment = {
        "experiment": args.experiment,
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "packages": versions,
        "arguments": {k: v for k, v in vars(args).items() if k != "func"},
    }
    path = Path(args.results_dir) / f"environment-{args.experiment}.json"
    if path.exists():  # keep the record of earlier runs (e.g. the main run)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = path.with_name(f"environment-{args.experiment}-{stamp}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(environment, indent=2) + "\n")


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------


def load_split(name, resample, data_dir):
    """Resample 0 is the default split, the others are stratified resamples."""
    from aeon.benchmarking.resampling import stratified_resample_data
    from aeon.datasets import load_classification

    kwargs = {} if data_dir is None else {"extract_path": data_dir}
    Xtr, ytr = load_classification(name, split="train", **kwargs)
    Xte, yte = load_classification(name, split="test", **kwargs)
    if resample > 0:
        Xtr, ytr, Xte, yte = stratified_resample_data(
            Xtr, ytr, Xte, yte, random_state=resample
        )
    return Xtr, ytr, Xte, yte


def accuracy(args):
    if args.datasets is None:
        if args.preset == "ucr112":
            from aeon.datasets.tsc_datasets import univariate_equal_length

            args.datasets = sorted(univariate_equal_length)
        else:
            args.datasets = PRESETS[args.preset]
    save_environment(args)
    PULSAR = import_original() if "original" in args.variants else None
    instrument_port()
    warm_up(args.variants, args.n_jobs, PULSAR)

    path = Path(args.results_dir) / "accuracy.csv"
    done = done_keys(path, ["dataset", "resample", "variant", "n_jobs"])
    for name in args.datasets:
        for resample in range(args.resamples):
            todo = [
                v
                for v in args.variants
                if (name, str(resample), v, str(args.n_jobs)) not in done
            ]
            if not todo:
                continue
            try:
                Xtr, ytr, Xte, yte = load_split(name, resample, args.data_dir)
            except Exception as e:  # noqa: BLE001
                print(f"{name}: could not be loaded ({e}), skipped.", flush=True)
                break
            if Xtr.ndim != 3 or Xtr.shape[1] != 1:
                print(f"{name}: not univariate and equal length, skipped.")
                break
            for variant in todo:
                pred, fit_s, predict_s, times, n_features = run_classifier(
                    variant, Xtr, ytr, Xte, resample, args.n_jobs, PULSAR
                )
                row = dict(
                    dataset=name,
                    resample=resample,
                    variant=variant,
                    n_jobs=args.n_jobs,
                    n_train=len(ytr),
                    n_test=len(yte),
                    n_timepoints=Xtr.shape[2],
                    n_classes=len(np.unique(ytr)),
                    accuracy=round(float(np.mean(pred == yte)), 6),
                    fit_s=round(fit_s, 4),
                    predict_s=round(predict_s, 4),
                    n_features=n_features,
                    **times,
                )
                append_row(path, ACCURACY_FIELDS, row)
                print(
                    f"{name} resample {resample} {variant:9s} "
                    f"accuracy={row['accuracy']:.4f} fit={fit_s:.1f}s "
                    f"predict={predict_s:.1f}s",
                    flush=True,
                )


def synthetic(n_cases, n_timepoints, seed=0):
    """Random walks; class 1 has a bump at a random position."""
    rng = np.random.RandomState(seed)
    X = np.cumsum(rng.normal(size=(n_cases, 1, n_timepoints)), axis=2)
    y = np.arange(n_cases) % 2
    width = max(n_timepoints // 10, 3)
    bump = np.sin(np.linspace(0, np.pi, width)) * 3
    for i in np.flatnonzero(y == 1):
        start = rng.randint(0, n_timepoints - width + 1)
        X[i, 0, start : start + width] += bump
    return X, y


def scaling(args):
    save_environment(args)
    PULSAR = import_original() if "original" in args.variants else None
    instrument_port()
    warm_up(args.variants, args.n_jobs, PULSAR)

    path = Path(args.results_dir) / "scaling.csv"
    done = done_keys(path, ["n_cases", "n_timepoints", "variant", "n_jobs"])
    for n_cases in args.n_cases:
        for n_timepoints in args.n_timepoints:
            X, y = synthetic(n_cases, n_timepoints)
            for variant in args.variants:
                key = (str(n_cases), str(n_timepoints), variant, str(args.n_jobs))
                if key in done:
                    continue
                fit_s, transform_s, times, n_features = run_transformer(
                    variant, X, y, args.n_jobs, PULSAR
                )
                row = dict(
                    n_cases=n_cases,
                    n_timepoints=n_timepoints,
                    variant=variant,
                    n_jobs=args.n_jobs,
                    fit_s=round(fit_s, 4),
                    transform_s=round(transform_s, 4),
                    n_features=n_features,
                    **times,
                )
                append_row(path, SCALING_FIELDS, row)
                print(
                    f"n_cases={n_cases} n_timepoints={n_timepoints} "
                    f"{variant:9s} fit={fit_s:.2f}s transform={transform_s:.2f}s",
                    flush=True,
                )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="experiment", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS
    )
    common.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="threads of the aeon variants (the original uses 1)",
    )
    common.add_argument("--results-dir", default="results")

    acc = sub.add_parser(
        "accuracy",
        parents=[common],
        help="UCR datasets x resamples",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    acc.add_argument("--preset", choices=list(PRESETS) + ["ucr112"], default="small")
    acc.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="UCR dataset names, instead of --preset",
    )
    acc.add_argument("--resamples", type=int, default=10)
    acc.add_argument(
        "--data-dir",
        default=None,
        help="where aeon downloads the datasets (default: its own)",
    )
    acc.set_defaults(func=accuracy)

    sca = sub.add_parser(
        "scaling",
        parents=[common],
        help="synthetic data, feature extraction only",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sca.add_argument("--n-cases", type=int, nargs="+", default=[100, 500, 1000])
    sca.add_argument(
        "--n-timepoints", type=int, nargs="+", default=[100, 250, 500, 1000, 2000]
    )
    sca.set_defaults(func=scaling)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
