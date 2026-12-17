"""Plot Task A's four CQL target-weight paths without training or backtesting."""
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[3]
TASK = PROJECT / "artifacts" / "tasks" / "A"
OUT = TASK / "figures"
PRICES = PROJECT / "data" / "SPY.csv"

CELLS = {
    "A0": {
        "label": "A0\nOriginal, α=1.0",
        "color": "#2165bb",
        "path": TASK / "A1" / "test" / "A0_CQL_{seed}.csv",
    },
    "A1": {
        "label": "A1\nOriginal, α=0.1",
        "color": "#c45113",
        "path": TASK / "A1" / "test" / "A1_CQL_{seed}.csv",
    },
    "A2": {
        "label": "A2\nRedesigned, α=1.0",
        "color": "#00816f",
        "path": TASK / "A2" / "test" / "A2_CQL_{seed}.csv",
    },
    "A3": {
        "label": "A3\nRedesigned, α=0.1",
        "color": "#7b4da3",
        "path": TASK / "A3" / "test" / "A3_CQL_{seed}.csv",
    },
}

INK = "#172e46"
MUTED = "#50657b"
SHADE = {"bull": "#d1eee5", "sideways": "#ebeff5", "bear": "#f9d4c9"}
PINK = "#aa2169"
GRID = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
COST = 0.001
EPS = 1e-10

mpl.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#becbd5",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "axes.axisbelow": True,
        "grid.color": "#dfe6eb",
    }
)


def load_prices():
    prices = pd.read_csv(PRICES, parse_dates=["Date"], index_col="Date")
    if not prices.index.is_monotonic_increasing or prices.index.has_duplicates:
        raise ValueError("SPY price dates must be unique and increasing")
    return prices


def checked_path(path, prices):
    """Load one saved ledger and independently check its execution accounting."""
    df = pd.read_csv(path, parse_dates=["decision", "execution"])
    required = {"old", "action", "pre", "turnover", "end", "net", "nav", "regime"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing ledger fields in {path}")
    if len(df) != 751:
        raise ValueError(f"Expected 751 test decisions in {path}, found {len(df)}")
    if not np.isin(df.action, GRID).all():
        raise ValueError(f"Illegal target weight in {path}")

    idx = prices.index.get_indexer(df.decision)
    if (idx < 0).any() or not np.all(np.diff(idx) == 1):
        raise ValueError(f"Decision dates are not consecutive market sessions in {path}")
    np.testing.assert_array_equal(prices.index[idx + 1], pd.DatetimeIndex(df.execution))

    close = prices.Close.to_numpy()[idx]
    open_next = prices.Open.to_numpy()[idx + 1]
    close_next = prices.Close.to_numpy()[idx + 1]
    overnight = open_next / close
    before = 1 - df.old.to_numpy() + df.old.to_numpy() * overnight
    pre = df.old.to_numpy() * overnight / before
    intraday_return = close_next / open_next
    intraday = 1 - df.action.to_numpy() + df.action.to_numpy() * intraday_return
    end = df.action.to_numpy() * intraday_return / intraday
    turnover = np.abs(df.action.to_numpy() - pre)
    net = before * (1 - COST * turnover) * intraday - 1
    nav = np.cumprod(1 + net)

    np.testing.assert_allclose(df.old, np.r_[0.0, end[:-1]], atol=EPS, rtol=0)
    np.testing.assert_allclose(df.pre, pre, atol=EPS, rtol=0)
    np.testing.assert_allclose(df.turnover, turnover, atol=EPS, rtol=0)
    np.testing.assert_allclose(df.end, end, atol=EPS, rtol=0)
    np.testing.assert_allclose(df.net, net, atol=EPS, rtol=0)
    np.testing.assert_allclose(df.nav, nav, atol=EPS, rtol=0)

    r60 = prices.Close / prices.Close.shift(60) - 1
    regime = pd.cut(
        r60.loc[df.decision],
        [-np.inf, -0.05, 0.05, np.inf],
        labels=["bear", "sideways", "bull"],
    ).astype(str)
    np.testing.assert_array_equal(df.regime.to_numpy(), regime.to_numpy())

    df["close"] = close
    df["event"] = np.select(
        [(pre <= EPS) & (df.action > 0), (pre > EPS) & (df.action == 0), turnover > EPS],
        ["entry", "exit", "rebalance"],
        default="none",
    )
    return df


def consecutive_spans(frame):
    """Return disagreement runs joined across consecutive market decisions."""
    groups = frame.decision.ne(frame.execution.shift()).cumsum()
    return [part for _, part in frame.groupby(groups)]


def calendar(ax, dates):
    locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.set_xlim(dates[0], dates[-1])


def plot_seed(seed, prices):
    paths = {}
    for cell, spec in CELLS.items():
        path = Path(str(spec["path"]).format(seed=seed))
        paths[cell] = checked_path(path, prices)

    dates = pd.DatetimeIndex(paths["A0"].decision)
    executions = pd.DatetimeIndex(paths["A0"].execution)
    for cell, df in paths.items():
        np.testing.assert_array_equal(df.decision, dates)
        np.testing.assert_array_equal(df.execution, executions)
        np.testing.assert_array_equal(df.regime, paths["A0"].regime)

    actions = pd.DataFrame({cell: df.action.to_numpy() for cell, df in paths.items()}, index=dates)
    disagree = actions.nunique(axis=1) > 1
    disagreement_dates = dates[disagree]
    disagreement_frame = paths["A0"].loc[disagree.to_numpy()].copy()
    spans = consecutive_spans(disagreement_frame)

    rows = []
    for cell, df in paths.items():
        item = df.copy()
        item.insert(0, "cell", cell)
        item["disagree"] = disagree.to_numpy()
        rows.append(item)
    output = pd.concat(rows, ignore_index=True)
    output.to_csv(OUT / f"task_a_cql_paths_s{seed}.csv", index=False)

    fig, axes = plt.subplots(
        5,
        1,
        figsize=(14, 9.4),
        sharex=True,
        gridspec_kw={"height_ratios": [2.15, 1, 1, 1, 1]},
    )
    fig.subplots_adjust(left=0.155, right=0.965, top=0.835, bottom=0.105, hspace=0.14)
    fig.text(
        0.055,
        0.958,
        f"SPY and CQL target weights   /   Task A   /   5 targets   /   seed {seed}",
        weight="bold",
        size=20,
    )
    fig.text(
        0.056,
        0.920,
        f"Decision close   ·   next-open execution   ·   {disagree.sum()} dates with different targets across A0–A3",
        size=11,
        color=MUTED,
    )
    fig.text(
        0.056,
        0.025,
        "Magenta shading marks any A0–A3 disagreement. Triangles mark entries/exits; diamonds mark other rebalances, including drift corrections.",
        size=9.5,
        color=MUTED,
    )

    legend = [Patch(color=color, label=name.title()) for name, color in SHADE.items()]
    legend += [
        Line2D([], [], marker=marker, ls="", color=INK, label=label)
        for marker, label in zip("^vD", ["Entry", "Exit", "Rebalance"])
    ]
    legend.append(Patch(color=PINK, alpha=0.45, label="Disagreement"))
    fig.legend(
        handles=legend,
        ncol=len(legend),
        loc="upper center",
        bbox_to_anchor=(0.54, 0.895),
        columnspacing=1.5,
        fontsize=10,
    )

    price_ax = axes[0]
    base = paths["A0"]
    for _, group in base.groupby(base.regime.ne(base.regime.shift()).cumsum()):
        price_ax.axvspan(
            group.decision.iloc[0],
            group.execution.iloc[-1],
            color=SHADE[group.regime.iloc[0]],
            lw=0,
        )
    price_ax.plot(dates, base.close, color=INK, lw=1.55)
    price_ax.set_ylabel("Adjusted close ($)")

    edges = pd.DatetimeIndex([*dates, executions[-1]])
    for ax, (cell, spec) in zip(axes[1:], CELLS.items()):
        df = paths[cell]
        for part in spans:
            ax.axvspan(part.decision.iloc[0], part.execution.iloc[-1], color=PINK, alpha=0.14, lw=0)
            ax.axvline(part.decision.iloc[0], color=PINK, lw=0.9, alpha=0.85)
        ax.step(edges, [*df.action, df.action.iloc[-1]], where="post", color=spec["color"], lw=1.7)
        for event, marker in zip(["entry", "exit", "rebalance"], "^vD"):
            points = df[df.event == event]
            ax.scatter(
                points.decision,
                points.action,
                marker=marker,
                s=40,
                c=INK,
                edgecolors="white",
                linewidths=0.65,
                zorder=4,
            )
        ax.set_yticks(GRID)
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_ylim(-0.13, 1.13)
        ax.set_ylabel(
            spec["label"],
            rotation=0,
            ha="right",
            va="center",
            color=spec["color"],
            weight="bold",
            labelpad=13,
        )
        ax.tick_params(labelsize=9, length=0, pad=5)
        ax.grid(axis="y", linewidth=0.65)

    price_ax.tick_params(length=0, pad=5)
    price_ax.grid(axis="y", linewidth=0.65)
    calendar(axes[-1], edges)

    for extension in ("png", "pdf"):
        fig.savefig(
            OUT / f"task_a_cql_paths_s{seed}.{extension}",
            dpi=180 if extension == "png" else None,
            facecolor="white",
        )
    plt.close(fig)
    print(
        f"seed {seed}: verified {len(dates)} decisions; "
        f"{len(disagreement_dates)} disagreement dates"
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prices = load_prices()
    for seed in range(3):
        plot_seed(seed, prices)
    print(f"Saved Task A path figures to {OUT.relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
