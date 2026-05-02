# Pairs Trading Backtester

Statistical-arbitrage pairs trading research stack. Screens a US-equity universe
for cointegrated pairs on a training window, backtests a z-score mean-reversion
strategy on a held-out window, and reports Sharpe / max drawdown / hit rate /
turnover for every pair plus the equal-weight portfolio.

## Pipeline

```
universe  ->  Engle-Granger cointegration screen  (p < 0.05)
          ->  ADF check on the spread itself      (rules out spurious p-vals)
          ->  OU half-life filter                  (2-30 trading days)
          ->  rolling z-score signal               (lookback ~ 2 × half-life)
          ->  vectorized backtest with txn costs   (2 bps per leg per side)
          ->  per-pair + portfolio performance report
```

The screen runs **only on the training window**. The backtest runs only on the
held-out window. This is the minimum bar for not lying to yourself with
in-sample statistics — a step most blog-post pairs trading walkthroughs skip.

## Strategy

- **Entry:** z-score crosses ±2σ
- **Exit:** z-score returns inside ±0.5σ
- **Stop:** z-score breaches ±4σ (cointegration broke)
- **Hedge ratio:** OLS slope from the training window; held fixed in test
- **Position sizing:** dollar-neutral 1:β

Costs:
- 2 bps txn cost per leg, charged on every position change
- Cost scales with `1 + |β|` to reflect that the short leg also incurs slippage

## Run

```bash
pip install -r requirements.txt
python pairs.py
```

Sample output (63-ticker universe, train 2017–2021, test 2022–2025):

```
Screening pairs on training window (2017-01-01 .. 2021-12-31) ...
  -> 4 pairs survived cointegration + half-life filter

Pair              pval    beta  half-life
META/TGT        0.0004   0.821       22.7d
MA/V            0.0109   0.536       18.8d
TGT/TXN         0.0307   0.593       20.9d
COST/PEP        0.0352   0.180       23.7d

Pair            Sharpe    CAGR    MaxDD    Hit  Trades
META/TGT         -0.41  -15.5%   -65.5%  46.2%      40
MA/V              0.21    1.3%   -11.8%  46.8%      61
TGT/TXN           1.52   30.8%   -19.2%  51.2%      56
COST/PEP         -0.12   -2.2%   -33.3%  49.3%      42

Equal-weight portfolio  Sharpe=0.42  Final=1.156x
```

These are the actual numbers. Three of the four pairs show the textbook
post-2020 decay; one (TGT/TXN) holds up. The equal-weight portfolio still
finishes positive because the winner is concentrated enough to drag the basket
up — exactly the kind of result that motivates portfolio construction over
single-pair bets.

`equity.png` shows per-pair and portfolio equity curves with drawdown:

![equity](docs/equity.png)

## Knobs

Top of `pairs.py`:

- `UNIVERSE` — tickers to consider (currently 28 across 6 sectors)
- `TRAIN_END / TEST_END` — walk-forward boundaries
- `ENTRY_Z / EXIT_Z / STOP_Z` — band thresholds
- `PVAL_MAX` — cointegration significance gate
- `HALF_LIFE_MIN / HALF_LIFE_MAX` — tradeability window
- `TXN_COST_BPS` — per-leg round-trip cost

## What this is *not*

- Not a live strategy. No execution, no risk management beyond the stop band.
- Hedge ratio is static across the test window — a production system would
  re-estimate β rolling, with regime-change checks.
- No borrow-cost model on the short leg.
- Single-pair backtest assumes no capacity constraints.

Built as a portfolio piece to demonstrate the full quant-research lifecycle:
universe → screen → strategy → walk-forward backtest → diagnostics.
