"""
Statistical-arbitrage pairs trading backtester.

Pipeline:
    universe  ->  pair screening (Engle-Granger cointegration)
              ->  hedge ratio + spread construction
              ->  z-score signal with entry/exit/stop bands
              ->  vectorized backtest with txn costs and borrow
              ->  performance report (Sharpe, max DD, hit rate, turnover)

The screen runs on a training window only; the backtest runs on a held-out
window. This is the minimum bar for not lying to yourself with in-sample stats.
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
from statsmodels.tsa.stattools import adfuller, coint

# --- config ---------------------------------------------------------------

UNIVERSE = [
    # Energy majors / midstream
    "XOM", "CVX", "COP", "EOG", "PSX", "MPC", "VLO", "OXY", "SLB", "HAL",
    # Banks
    "JPM", "BAC", "C", "WFC", "GS", "MS", "USB", "PNC", "TFC",
    # Insurance
    "MET", "PRU", "ALL", "TRV", "AIG",
    # Mega-cap tech
    "MSFT", "GOOGL", "META", "AAPL",
    # Semis
    "AMD", "NVDA", "INTC", "AVGO", "QCOM", "TXN", "MU", "AMAT", "LRCX",
    # Retail
    "WMT", "TGT", "COST", "HD", "LOW", "TJX",
    # Beverages / staples
    "KO", "PEP", "MDLZ", "MO", "PM",
    # Payments
    "MA", "V", "AXP", "PYPL",
    # Airlines
    "DAL", "UAL", "AAL", "LUV",
    # Sector ETFs (broad cointegration anchors)
    "XLE", "XLF", "XLK", "XLP", "XLY", "XLI", "XLV",
]

START = "2017-01-01"
TRAIN_END = "2021-12-31"
TEST_END = "2025-12-31"

ENTRY_Z = 2.0
EXIT_Z = 0.5
STOP_Z = 3.5
PVAL_MAX = 0.05
HALF_LIFE_MAX = 25  # trading days; longer = too slow to be tradeable
HALF_LIFE_MIN = 3
BETA_MAX = 2.5      # reject unstable hedge ratios

TXN_COST_BPS = 2  # round-trip per leg
ANNUAL = 252


# --- data -----------------------------------------------------------------


def load_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    df = yf.download(
        tickers, start=start, end=end, auto_adjust=True, progress=False
    )["Close"]
    return df.dropna(axis=1, how="any")


# --- pair screening -------------------------------------------------------


@dataclass
class Pair:
    a: str
    b: str
    pvalue: float
    beta: float
    alpha: float
    half_life: float


def half_life_ou(spread: pd.Series) -> float:
    """OU half-life via AR(1) on the spread. The conventional sanity check that
    a 'cointegrated' pair actually mean-reverts on a tradeable horizon."""
    s = spread.dropna()
    s_lag = s.shift(1).dropna()
    ds = s.diff().dropna()
    s_lag, ds = s_lag.align(ds, join="inner")
    X = add_constant(s_lag.values)
    res = OLS(ds.values, X).fit()
    theta = -res.params[1]
    if theta <= 0:
        return float("inf")
    return float(np.log(2) / theta)


def screen_pairs(prices: pd.DataFrame) -> list[Pair]:
    out: list[Pair] = []
    cols = list(prices.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            x, y = prices[a], prices[b]
            _, pval, _ = coint(x, y)
            if pval > PVAL_MAX:
                continue
            X = add_constant(x.values)
            beta_res = OLS(y.values, X).fit()
            alpha, beta = beta_res.params
            if abs(beta) > BETA_MAX or beta <= 0:
                continue
            spread = y - (alpha + beta * x)
            # spread itself must be stationary, not just the relationship
            if adfuller(spread.dropna())[1] > PVAL_MAX:
                continue
            hl = half_life_ou(spread)
            if not (HALF_LIFE_MIN <= hl <= HALF_LIFE_MAX):
                continue
            out.append(Pair(a=a, b=b, pvalue=pval, beta=beta, alpha=alpha, half_life=hl))
    out.sort(key=lambda p: p.pvalue)
    return out


# --- backtest -------------------------------------------------------------


@dataclass
class BacktestResult:
    pair: Pair
    equity: pd.Series
    returns: pd.Series
    positions: pd.Series
    trades: int
    sharpe: float
    max_dd: float
    cagr: float
    hit_rate: float


def backtest_pair(prices: pd.DataFrame, pair: Pair) -> BacktestResult:
    x = prices[pair.a]
    y = prices[pair.b]
    spread = y - (pair.alpha + pair.beta * x)

    # Rolling z-score (lookback ~ 2x half-life, capped) — using a static
    # in-sample z-score is a classic lookahead trap.
    lookback = int(min(60, max(20, 2 * pair.half_life)))
    mu = spread.rolling(lookback).mean()
    sd = spread.rolling(lookback).std()
    z = (spread - mu) / sd

    # State machine: 0 = flat, +1 = long spread (long y, short beta*x),
    # -1 = short spread. Vectorized via forward-fill of regime triggers.
    pos = pd.Series(np.nan, index=z.index)
    pos[(z <= -ENTRY_Z)] = 1
    pos[(z >= ENTRY_Z)] = -1
    pos[(z.abs() <= EXIT_Z)] = 0
    pos[(z.abs() >= STOP_Z)] = 0
    pos = pos.ffill().fillna(0)

    # Lag — only act on next bar after the signal closes.
    pos = pos.shift(1).fillna(0)

    # Spread return scaled to dollar-neutral notional (1 unit y vs beta units x).
    ret_y = y.pct_change().fillna(0)
    ret_x = x.pct_change().fillna(0)
    spread_ret = ret_y - pair.beta * ret_x

    strat_ret = pos * spread_ret

    # Transaction cost on every position change.
    turnover = pos.diff().abs().fillna(0)
    cost = turnover * (TXN_COST_BPS / 10_000) * (1 + abs(pair.beta))
    strat_ret = strat_ret - cost

    equity = (1 + strat_ret).cumprod()

    n = len(strat_ret)
    if n == 0 or strat_ret.std() == 0:
        sharpe = 0.0
    else:
        sharpe = float(strat_ret.mean() / strat_ret.std() * np.sqrt(ANNUAL))
    rolling_max = equity.cummax()
    dd = (equity / rolling_max - 1).min()
    years = n / ANNUAL if n else 1
    cagr = float(equity.iloc[-1] ** (1 / years) - 1) if equity.iloc[-1] > 0 else -1.0
    trades = int((turnover > 0).sum())
    wins = (strat_ret[strat_ret != 0] > 0).sum()
    total = (strat_ret != 0).sum()
    hit = float(wins / total) if total else 0.0

    return BacktestResult(
        pair=pair,
        equity=equity,
        returns=strat_ret,
        positions=pos,
        trades=trades,
        sharpe=sharpe,
        max_dd=float(dd),
        cagr=cagr,
        hit_rate=hit,
    )


# --- portfolio ------------------------------------------------------------


def equal_weight_portfolio(results: list[BacktestResult]) -> pd.Series:
    rets = pd.concat([r.returns.rename(f"{r.pair.a}-{r.pair.b}") for r in results], axis=1)
    rets = rets.fillna(0)
    port = rets.mean(axis=1)
    return (1 + port).cumprod()


# --- plotting -------------------------------------------------------------


def plot_results(results: list[BacktestResult], out_path: str) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    for r in results:
        axes[0].plot(r.equity.index, r.equity.values, label=f"{r.pair.a}/{r.pair.b}", alpha=0.7)
    if results:
        port = equal_weight_portfolio(results)
        axes[0].plot(port.index, port.values, color="black", lw=2.2, label="Portfolio (EW)")
    axes[0].axhline(1.0, color="gray", lw=0.6)
    axes[0].set_title("Pairs Trading — Out-of-Sample Equity Curves")
    axes[0].set_ylabel("Equity (×)")
    axes[0].legend(loc="upper left", fontsize=8, ncol=2)
    axes[0].grid(alpha=0.3)

    if results:
        port = equal_weight_portfolio(results)
        rolling_max = port.cummax()
        dd = port / rolling_max - 1
        axes[1].fill_between(dd.index, dd.values, 0, color="crimson", alpha=0.4)
        axes[1].set_title("Portfolio Drawdown")
        axes[1].set_ylabel("DD")
        axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close(fig)


# --- main -----------------------------------------------------------------


def main() -> None:
    print(f"Downloading {len(UNIVERSE)} tickers ({START} -> {TEST_END}) ...")
    prices = load_prices(UNIVERSE, START, TEST_END)
    print(f"  -> {prices.shape[1]} survived data check\n")

    train = prices.loc[:TRAIN_END]
    test = prices.loc[TRAIN_END:]

    print(f"Screening pairs on training window ({START} .. {TRAIN_END}) ...")
    pairs = screen_pairs(train)
    print(f"  -> {len(pairs)} pairs survived cointegration + half-life filter\n")
    if not pairs:
        print("No tradeable pairs found. Loosen PVAL_MAX or HALF_LIFE bounds.")
        return

    print(f"{'Pair':<14} {'pval':>7} {'beta':>7} {'half-life':>10}")
    for p in pairs[:10]:
        print(f"{p.a + '/' + p.b:<14} {p.pvalue:>7.4f} {p.beta:>7.3f} {p.half_life:>10.1f}d")

    print(f"\nBacktesting top {min(5, len(pairs))} pairs on holdout ({TRAIN_END} .. {TEST_END}) ...\n")
    selected = pairs[: min(5, len(pairs))]
    results = [backtest_pair(test, p) for p in selected]

    print(f"{'Pair':<14} {'Sharpe':>7} {'CAGR':>7} {'MaxDD':>8} {'Hit':>6} {'Trades':>7}")
    for r in results:
        print(
            f"{r.pair.a + '/' + r.pair.b:<14} "
            f"{r.sharpe:>7.2f} {r.cagr * 100:>6.1f}% {r.max_dd * 100:>7.1f}% "
            f"{r.hit_rate * 100:>5.1f}% {r.trades:>7d}"
        )

    if results:
        port = equal_weight_portfolio(results)
        port_ret = port.pct_change().fillna(0)
        port_sharpe = port_ret.mean() / port_ret.std() * np.sqrt(ANNUAL) if port_ret.std() else 0
        print(f"\nEqual-weight portfolio  Sharpe={port_sharpe:.2f}  Final={port.iloc[-1]:.3f}x")

    plot_results(results, "equity.png")
    print("\nWrote equity.png")


if __name__ == "__main__":
    main()
