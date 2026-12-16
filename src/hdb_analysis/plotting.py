import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes

"""Plot distribution of numerical var"""


def plot_distribution(
    data: pd.DataFrame,
    column: str,
    bins: int = 40,
    kde: bool = False,
    xlabel: str | None = None,
    title: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))

    sns.histplot(data=data, x=column, bins=bins, kde=kde, ax=ax)
    ax.set_xlabel(xlabel or column)
    ax.set_ylabel("Frequency")
    ax.set_title(title or f"Distribution of {column}")
    return ax


"""Plot numerical var and show outliers"""


def plot_boxplot(
    data: pd.DataFrame,
    column: str,
    xlabel: str | None = None,
    title: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3))

    sns.boxplot(data=data, x=column, ax=ax)
    ax.set_xlabel(xlabel or column)
    ax.set_title(title or f"Box plot of {column}")
    return ax


"""Compare distributions across categories"""


def plot_grouped_boxplot(
    data: pd.DataFrame,
    category: str,
    value: str,
    order: list | None = None,
    showfliers: bool = True,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    if ax is None:
        height = max(4, data[category].nunique() * 0.3)
        _, ax = plt.subplots(figsize=(9, height))

    sns.boxplot(
        data=data,
        x=value,
        y=category,
        order=order,
        orient="h",
        showfliers=showfliers,
        ax=ax,
    )
    ax.set_xlabel(xlabel or value)
    ax.set_ylabel(ylabel or category)
    ax.set_title(title or f"{value} by {category}")
    return ax


def plot_relationship(
    data: pd.DataFrame,
    x: str,
    y: str,
    trendline: bool = False,
    binned_median: bool = False,
    bins: int = 20,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plot the relationship between two numerical variables."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    sns.scatterplot(data=data, x=x, y=y, alpha=0.15, s=12, linewidth=0, ax=ax)

    if trendline:
        sns.regplot(
            data=data,
            x=x,
            y=y,
            scatter=False,
            ci=None,
            color="red",
            line_kws={"label": "Linear fit"},
            ax=ax,
        )

    if binned_median:
        binned = data[[x, y]].dropna().copy()
        binned["bin"] = pd.qcut(binned[x], q=bins, duplicates="drop")
        medians = binned.groupby("bin", observed=True)[[x, y]].median().sort_values(x)
        ax.plot(
            medians[x],
            medians[y],
            color="black",
            marker="o",
            markersize=4,
            linewidth=2,
            label="Binned median",
        )

    if trendline or binned_median:
        ax.legend()

    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    ax.set_title(title or f"{y} against {x}")
    return ax


"""Plot a var over time"""


def plot_time_trend(
    data: pd.DataFrame,
    date: str,
    value: str,
    group: str | None = None,
    statistic: str = "median",
    ylabel: str | None = None,
    title: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5))

    group_columns = [date] if group is None else [date, group]
    aggregated = (
        data.groupby(group_columns, observed=True)[value]
        .agg(statistic)
        .reset_index()
        .sort_values(date)
    )

    sns.lineplot(data=aggregated, x=date, y=value, hue=group, ax=ax)
    ax.set_xlabel("Date")
    ax.set_ylabel(ylabel or f"{statistic.capitalize()} {value}")
    ax.set_title(title or f"{statistic.capitalize()} {value} over time")
    return ax


"""Plot frequency of each category"""


def plot_category_counts(
    data: pd.DataFrame,
    column: str,
    top_n: int | None = None,
    title: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    counts = data[column].value_counts()

    if top_n is not None:
        counts = counts.head(top_n)

    if ax is None:
        height = max(4, len(counts) * 0.3)
        _, ax = plt.subplots(figsize=(8, height))

    counts = counts.sort_values()
    ax.barh(counts.index.astype(str), counts.values)
    ax.set_xlabel("Frequency")
    ax.set_ylabel(column)
    ax.set_title(title or f"Frequency of {column}")
    return ax


"""Plot correlations"""


def plot_correlation_matrix(
    data: pd.DataFrame,
    columns: list[str] | None = None,
    method: str = "pearson",
    ax: Axes | None = None,
) -> Axes:
    numerical = (
        data.select_dtypes(include="number") if columns is None else data[columns]
    )
    correlations = numerical.corr(method=method)

    if ax is None:
        _, ax = plt.subplots(figsize=(9, 7))

    sns.heatmap(
        correlations,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        ax=ax,
    )
    ax.set_title(f"{method.capitalize()} correlation matrix")
    return ax
