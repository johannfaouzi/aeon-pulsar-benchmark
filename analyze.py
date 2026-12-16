"""Build a Markdown report with tables and figures from the benchmark results."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

ORDER = ["original", "exact", "histogram"]
COLORS = {"original": "#4c72b0", "exact": "#dd8452", "histogram": "#55a868"}
PAIRS = [("exact", "original"), ("histogram", "original"), ("exact", "histogram")]


def to_markdown(df, floatfmt=".4f"):
    """Markdown table; integer columns stay integers, index levels become columns."""
    index = not isinstance(df.index, pd.MultiIndex)
    if not index:
        df = df.reset_index()
    df = df.copy()
    for column in df.columns:
        if pd.api.types.is_integer_dtype(df[column]):
            df[column] = df[column].astype(object)  # not converted to float
    return df.to_markdown(index=index, floatfmt=floatfmt)


def variants_in(df):
    return [v for v in ORDER if v in set(df["variant"])]


def pairwise(table, higher_is_better):
    """Wins/ties/losses and Wilcoxon signed-rank tests across datasets."""
    rows = []
    for a, b in PAIRS:
        if a not in table or b not in table:
            continue
        pair = table[[a, b]].dropna()
        diff = pair[a] - pair[b]
        if not higher_is_better:
            diff = -diff
        p = (
            wilcoxon(diff, zero_method="zsplit").pvalue
            if len(diff) > 1 and (diff != 0).any()
            else np.nan
        )
        rows.append(
            {
                "comparison": f"{a} vs {b}",
                "datasets": len(pair),
                "wins": int((diff > 0).sum()),
                "ties": int((diff == 0).sum()),
                "losses": int((diff < 0).sum()),
                "mean difference": (pair[a] - pair[b]).mean(),
                "Wilcoxon p": p,
            }
        )
    return pd.DataFrame(rows).set_index("comparison")


def plot_cd(table, path):
    from aeon.visualisation import plot_critical_difference

    table = table.dropna()
    if table.shape[0] < 2 or table.shape[1] < 2:
        return False
    fig, _ = plot_critical_difference(
        table.to_numpy(), list(table.columns), lower_better=False
    )
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return True


PLAIN = FuncFormatter(lambda value, _: f"{value:g}")


def plain_log_axes(ax):
    """Log scales on both axes, labelled with plain numbers."""
    ax.set_xscale("log")
    ax.set_yscale("log")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PLAIN)
        axis.set_minor_formatter(PLAIN)


def plot_fit_times(d, path):
    """Fit time per run against the size of the training set."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for v in variants_in(d):
        s = d[d.variant == v]
        ax.scatter(
            s.n_train * s.n_timepoints,
            s.fit_s,
            s=12,
            alpha=0.6,
            color=COLORS[v],
            label=v,
        )
    plain_log_axes(ax)
    ax.set_xlabel("Training cases × time points")
    ax.set_ylabel("Fit time (s)")
    ax.legend(frameon=False)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_scaling(s, value, ylabel, path):
    """One panel per number of cases: time against series length."""
    n_cases = sorted(s.n_cases.unique())
    fig, axes = plt.subplots(
        1, len(n_cases), figsize=(4 * len(n_cases), 3.5), sharey=True, squeeze=False
    )
    for ax, n in zip(axes[0], n_cases):
        for v in variants_in(s):
            t = s[(s.n_cases == n) & (s.variant == v)].sort_values("n_timepoints")
            if t[value].notna().any():
                ax.plot(t.n_timepoints, t[value], marker="o", color=COLORS[v], label=v)
        plain_log_axes(ax)
        ax.set_title(f"{n} cases")
        ax.set_xlabel("Time points")
    axes[0][0].set_ylabel(ylabel)
    axes[0][-1].legend(frameon=False)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def report_accuracy(d, out, lines):
    variants = variants_in(d)
    lines += [
        "## Accuracy",
        "",
        f"{d.dataset.nunique()} datasets, up to {d['resample'].max() + 1} resamples, "
        f"variants: {', '.join(variants)}.",
        "",
    ]
    # Compare variants on the dataset/resample pairs that all of them ran.
    complete = d.pivot_table(
        index=["dataset", "resample"], columns="variant", values="accuracy"
    ).dropna()
    table = complete.groupby(level="dataset").mean()[variants]
    lines += [
        "Mean test accuracy over the resamples run by every variant:",
        "",
        to_markdown(table),
        "",
        "Mean over the datasets: "
        + ", ".join(f"{v} {table[v].mean():.4f}" for v in variants),
        "",
        "Average rank (1 is best): "
        + ", ".join(
            f"{v} {r:.2f}"
            for v, r in table.rank(axis=1, ascending=False).mean().items()
        ),
        "",
        "Pairwise comparisons of the dataset means (wins are for the first "
        "variant; Wilcoxon signed-rank test across datasets):",
        "",
        to_markdown(pairwise(table, higher_is_better=True), floatfmt=".4g"),
        "",
    ]
    if plot_cd(table, out / "cd_accuracy.png"):
        lines += ["![Critical difference diagram](cd_accuracy.png)", ""]
    table.to_csv(out / "accuracy_per_dataset.csv")


def report_runtime(d, out, lines):
    variants = variants_in(d)
    keys = ["dataset", "resample"]
    complete = d.pivot_table(index=keys, columns="variant", values="fit_s").dropna()
    runs = complete.index
    d = d.set_index(keys).loc[runs].reset_index()

    totals = d.groupby("variant")[["fit_s", "predict_s"]].sum().loc[variants]
    totals["total_s"] = totals.sum(axis=1)
    lines += [
        "## Run time",
        "",
        "Total seconds over the runs done by every variant "
        f"({len(runs)} dataset/resample pairs, n_jobs="
        f"{', '.join(map(str, sorted(d.n_jobs.unique())))}):",
        "",
        to_markdown(totals, floatfmt=".1f"),
        "",
    ]
    if "original" in variants:
        ratios = totals["total_s"] / totals.loc["original", "total_s"]
        lines += [
            "Total time relative to the original: "
            + ", ".join(f"{v} {r:.2f}" for v, r in ratios.items()),
            "",
        ]

    per_dataset = d.pivot_table(index="dataset", columns="variant", values="fit_s")[
        variants
    ]
    sizes = d.groupby("dataset")[["n_train", "n_timepoints"]].first()
    lines += [
        "Mean fit time (s) per dataset:",
        "",
        to_markdown(
            sizes.join(per_dataset).sort_values("n_timepoints"), floatfmt=".2f"
        ),
        "",
        "Pairwise comparisons of the mean fit times (a win is a faster fit):",
        "",
        to_markdown(pairwise(per_dataset, higher_is_better=False), floatfmt=".4g"),
        "",
    ]

    port = d[d.variant.isin(["exact", "histogram"])]
    if len(port):
        parts = port.groupby("variant")[
            ["fit_s", "local_s", "pool_s", "fisher_s"]
        ].sum()
        parts["other_s"] = parts.fit_s - parts[["local_s", "pool_s", "fisher_s"]].sum(
            axis=1
        )
        share = parts[["local_s", "pool_s", "fisher_s", "other_s"]].div(
            parts.fit_s, axis=0
        )
        lines += [
            "Where the fit time of the aeon variants goes (share of the total "
            "fit time; other = series representations, classifiers, scaling):",
            "",
            to_markdown(share, floatfmt=".1%"),
            "",
        ]
    plot_fit_times(d, out / "fit_times.png")
    lines += ["![Fit time against training set size](fit_times.png)", ""]


def report_scaling(s, out, lines):
    variants = variants_in(s)
    table = s.pivot_table(
        index=["n_cases", "n_timepoints"], columns="variant", values="fit_s"
    )[variants]
    lines += [
        "## Scaling of the feature extraction",
        "",
        "Synthetic random walks with two classes. Transformer fit time (s):",
        "",
        to_markdown(table, floatfmt=".2f"),
        "",
        "Transformer transform time (s):",
        "",
        to_markdown(
            s.pivot_table(
                index=["n_cases", "n_timepoints"],
                columns="variant",
                values="transform_s",
            )[variants],
            floatfmt=".2f",
        ),
        "",
    ]
    port = s[s.variant.isin(["exact", "histogram"])]
    if len(port):
        lines += [
            "Time in the pooling step during fit (s), the step where medians and "
            "IQRs are computed over long partitions:",
            "",
            to_markdown(
                port.pivot_table(
                    index=["n_cases", "n_timepoints"],
                    columns="variant",
                    values="pool_s",
                ),
                floatfmt=".2f",
            ),
            "",
        ]
    plot_scaling(s, "fit_s", "Transformer fit time (s)", out / "scaling_fit.png")
    lines += ["![Fit time against series length](scaling_fit.png)", ""]
    if len(port):
        plot_scaling(
            port, "pool_s", "Pooling time during fit (s)", out / "scaling_pool.png"
        )
        lines += ["![Pooling time against series length](scaling_pool.png)", ""]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-dir", default="report")
    args = parser.parse_args(argv)

    results = Path(args.results_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# PULSAR in aeon: exact vs histogram quantiles, and the original", ""]
    found = False
    if (results / "accuracy.csv").exists():
        d = pd.read_csv(results / "accuracy.csv")
        report_accuracy(d, out, lines)
        report_runtime(d, out, lines)
        found = True
    if (results / "scaling.csv").exists():
        report_scaling(pd.read_csv(results / "scaling.csv"), out, lines)
        found = True
    if not found:
        raise SystemExit(f"No accuracy.csv or scaling.csv in {results}.")
    (out / "report.md").write_text("\n".join(lines))
    print(f"Report written to {out / 'report.md'}")


if __name__ == "__main__":
    main()
