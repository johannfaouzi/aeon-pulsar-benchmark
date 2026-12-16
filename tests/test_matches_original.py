"""Check that aeon's PULSARTransformer computes the same features as the original.

The finer-level features depend on random draws of pooling operators, which use
different random number generators in the two implementations. The global
(level 0) features use every operator, so they can be compared one by one.
"""

import random
import sys
from pathlib import Path

import numpy as np
import pytest
from aeon.datasets import load_classification
from aeon.transformations.collection.interval_based import PULSARTransformer

ORIGINAL = Path(__file__).resolve().parents[1] / "external" / "PULSAR"
pytestmark = pytest.mark.skipif(
    not (ORIGINAL / "pulsar.py").exists(),
    reason="the original implementation is not in external/: run make original",
)

LOCAL_STATISTICS = ["mean", "stdev", "slope", "min", "max", "iqr", "median"]
POOLING = {
    "max_pooling": "max",
    "mean_pooling": "mean",
    "min_pooling": "min",
    "median_pooling": "median",
    "iqr_pooling": "iqr",
    "stdev_pooling": "std",
    "mean_crossing_pooling": "mean_crossings",
    "values_above_mean_pooling": "above_mean",
    "slope_pooling": "slope",
}


@pytest.fixture(scope="module")
def original():
    sys.path.insert(0, str(ORIGINAL))
    benchmark_dir = str(ORIGINAL.parents[1])
    sys.path.insert(0, benchmark_dir)
    from benchmark import import_original

    import_original()  # pyfftw stand-in if needed
    import utils
    from pulsar import PULSAR

    return utils, PULSAR


def original_global_features(utils, Z):
    lengths, dilations = utils.generate_fixed_intervals(Z.shape[1], [7, 9, 11], 16)
    _, features, _, _, info, _, _ = utils.compute_global_and_local_features_train(
        Z, lengths, dilations, LOCAL_STATISTICS, list(POOLING), 4, 0, 6, "original"
    )
    return features, info


@pytest.mark.parametrize("dataset", ["GunPoint", "ArrowHead"])
def test_global_features_match(original, dataset):
    """Histogram port vs original: same global features up to float32 precision.

    The original computes in float32, and its standard deviations as
    E[x^2] - mean^2, which loses precision on tiny local deviations: hence the
    tolerance of 3% of the largest absolute value of each feature. The counts of
    mean crossings and of values above the mean are divided by the partition
    length (minus one for crossings) in the original, and not in aeon.
    """
    utils, _ = original
    X, y = load_classification(dataset, split="train")
    expected, info = original_global_features(utils, X[:, 0, :].astype(np.float32))

    pulsar = PULSARTransformer(
        representations=["original"], quantile_method="histogram", random_state=0
    )
    Xt = pulsar.fit_transform(X, y)
    columns = {
        (
            f["interval_length"],
            f["dilation"],
            f["local_statistic"],
            f["pooling_operator"],
        ): i
        for i, f in enumerate(pulsar.feature_info_)
        if f.get("level") == 0
    }
    assert len(columns) == len(info)

    for j, (_, _, length, dilation, _, _, start, end, op, stat) in enumerate(info):
        stat = "std" if stat == "stdev" else stat
        op = POOLING[op]
        actual = Xt[:, columns[(length, dilation, stat, op)]].astype(np.float64)
        reference = expected[:, j].astype(np.float64)
        if op == "mean_crossings":
            reference = reference * (end - start - 1)
        elif op == "above_mean":
            reference = reference * (end - start)
        tolerance = 0.03 * np.abs(reference).max() + 1e-6
        np.testing.assert_allclose(
            actual,
            reference,
            rtol=0,
            atol=tolerance,
            err_msg=f"{stat} pooled with {op}, length {length}, dilation {dilation}",
        )


def test_same_number_of_features(original):
    """With all four representations, both select the same number of features."""
    _, PULSAR = original
    X, y = load_classification("GunPoint", split="train")
    random.seed(0)
    model = PULSAR()
    expected = model.fit_transform(X[:, 0, :].astype(np.float32), y.astype(int))
    pulsar = PULSARTransformer(quantile_method="histogram", random_state=0)
    assert pulsar.fit_transform(X, y).shape == expected.shape
