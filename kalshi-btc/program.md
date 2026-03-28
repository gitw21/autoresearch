# kalshi-btc

Autonomous research loop for optimizing a trading strategy on Kalshi's 15-minute BTC prediction market.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar28`). The branch `kalshi-btc/autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b kalshi-btc/autoresearch/<tag>` from current master.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `program.md` — this file. The rules of the game.
   - `backtest.py` — fixed harness. Loads data, runs your strategy, reports metrics. Do not modify.
   - `strategy.py` — the file you modify. Signal generation, confidence calibration, trade filtering.
   - `fetch_data.py` — data acquisition script. Do not modify.
4. **Verify data exists**: Check that `data/btcusdt_1m.parquet` exists. If not, tell the human to run `python fetch_data.py`.
5. **Run baseline**: `cd kalshi-btc && python backtest.py > run.log 2>&1`. Record the baseline in `results.tsv`.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment is a modification to `strategy.py` followed by a backtest run. The backtest takes ~30 seconds.

**What you CAN do:**
- Modify `strategy.py` — this is the only file you edit. Everything is fair game: signal logic, feature engineering, confidence calibration, trade filters, parameter tuning.

**What you CANNOT do:**
- Modify `backtest.py`. It is read-only. It contains the fixed evaluation harness, data splitting, and P&L calculation.
- Modify `fetch_data.py`. It is read-only.
- Install new packages or add dependencies. Use only `pandas` and `numpy` — no external TA libraries that need `pip install`.
- Change the `predict()` function signature. It takes `history_df` and `current_price`; it returns `direction` and `confidence`.

**The goal is simple: get the highest win_rate.** Since the backtest runtime is fixed (~30 seconds), you don't need to worry about speed. Everything in `strategy.py` is fair game.

**Simplicity criterion**: All else being equal, simpler is better. A strategy that skips more but wins more when it trades is BETTER than one that trades constantly at 51%. If two strategies have equal win_rate, prefer the one with fewer tunable parameters and cleaner logic. If adding complexity doesn't improve win_rate by at least 1%, don't keep it.

## Output format

Once the backtest finishes it prints a summary. You can extract the key metrics from the log file:

```
grep "win_rate\|profit_factor\|total_pnl\|num_trades" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions).

The TSV has a header row and 7 columns:

```
commit	win_rate	profit_factor	total_pnl	num_trades	status	description
```

1. git commit hash (short, 7 chars)
2. win_rate achieved (e.g. 0.5432) — use 0.0000 for crashes
3. profit_factor (e.g. 1.2345) — use 0.0000 for crashes
4. total_pnl in dollars (e.g. 42.50) — use 0.0000 for crashes
5. num_trades (integer) — use 0 for crashes
6. status: `keep`, `discard`, or `crash`
7. short text description of what this experiment tried

Example:

```
commit	win_rate	profit_factor	total_pnl	num_trades	status	description
a1b2c3d	0.5100	1.0400	12.30	200	keep	baseline
b2c3d4e	0.5450	1.1200	28.50	180	keep	add RSI filter
c3d4e5f	0.4900	0.9600	-8.20	210	discard	switch to pure mean reversion
d4e5f6g	0.0000	0.0000	0.0000	0	crash	division by zero in volatility calc
e5f6g7h	0.5800	1.3500	45.00	35	discard	too aggressive filtering (num_trades < 50)
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `kalshi-btc/autoresearch/mar28`).

LOOP FOREVER:

1. Read `strategy.py` and `run.log` from the last experiment.
2. If the last run crashed, read the error and fix it before trying anything new.
3. Analyze `trade_log.csv` to understand WHERE the strategy fails — what market conditions, what times of day, what volatility regimes, what price action preceded losing trades.
4. Form a hypothesis about how to improve win_rate.
5. Modify `strategy.py`.
6. git commit with a descriptive message.
7. Run the experiment: `python backtest.py > run.log 2>&1` (redirect everything — do NOT use tee or let output flood your context).
8. Parse win_rate, profit_factor, total_pnl, num_trades from `run.log`.
9. **DECISION**:
   - If win_rate improved AND num_trades >= 50: **KEEP** (advance the branch).
   - If win_rate is equal or worse: **DISCARD** (`git reset --hard HEAD~1`).
   - If num_trades < 50: **DISCARD** — not enough trades for statistical significance.
   - If crash: **DISCARD**, attempt fix.
10. Record the result in `results.tsv`.
11. GOTO 1. NEVER STOP.

**Timeout**: Each backtest should take ~30 seconds. If a run exceeds 2 minutes, kill it and treat it as a failure (discard and revert).

**Crashes**: If a run crashes, use your judgment: If it's something dumb and easy to fix (e.g. a typo, a missing import, a NaN in a calculation), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the tsv, and move on.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — re-read trade_log.csv for new patterns, try combining previous near-misses, revisit the strategy ideas list below. The loop runs until the human interrupts you, period.

As an example use case, a user might leave you running while they sleep. If each experiment takes ~1 minute (30s backtest + analysis + coding) then you can run approx 60/hour. The user then wakes up to a full results.tsv of experimental findings.

## Strategy ideas to explore

Organized from simple to advanced. Work through these systematically, but don't be afraid to skip ahead if you have a strong hypothesis.

### Signal Generation

- **Momentum** (various lookback windows: 1m, 5m, 15m, 60m, 240m)
- **Mean reversion** (RSI extremes, Bollinger Band touches, z-score of price vs rolling mean)
- **Volume analysis** (volume spikes, volume-weighted momentum, VWAP deviation)
- **Volatility regimes** (high-vol vs low-vol behavior differs — detect and adapt)
- **Order flow imbalance** (if volume data quality allows — buy/sell volume ratio)
- **Multi-timeframe alignment** (only trade when short and long timeframes agree)
- **Price action patterns** (inside bars, engulfing candles, pin bars, dojis)
- **Support/resistance levels** from recent price history (round numbers, recent highs/lows)
- **VWAP deviation** (price relative to volume-weighted average price)
- **Rate of change derivatives** (acceleration/deceleration of momentum)

### Position Management

- **Confidence calibration** (don't over-bet on weak signals — return low confidence to skip marginal trades)
- **Time-of-day filters** (crypto markets have hourly and daily patterns)
- **Volatility-adjusted confidence** (scale confidence by how "readable" the current regime is)
- **Skip trades during low-volume periods** (thin markets are noisy)
- **Correlation with recent win/loss streaks** (if losing, tighten entry criteria)
- **Minimum signal agreement** (require N of M signals to agree before trading)

### Advanced

- **Regime detection** (trending vs ranging — use different strategies for each)
- **Feature engineering**: ratios, derivatives, rolling statistics, normalized indicators
- **Ensemble multiple signals** with weighted voting (weight by recent accuracy)
- **Adaptive parameters** based on recent market conditions (e.g. lookback window expands in low-vol)
- **Relative strength of signal** (how extreme is the current reading vs its own history)

## Key rules

- NEVER modify `backtest.py` or `fetch_data.py`.
- The `predict()` function signature MUST NOT change: it takes `history_df` and `current_price`, returns `direction` and `confidence`.
- Use only `pandas` and `numpy`. No external TA libraries.
- A strategy that SKIPS more but wins more when it trades is BETTER than one that trades constantly at 51%.
- `num_trades` must be >= 50 for a result to be kept (statistical significance).
- All else equal, higher `profit_factor` is a tiebreaker when win_rates are equal.
- NEVER STOP the experiment loop. Keep going until interrupted.
- After every 10 experiments, review `results.tsv` and reconsider your overall approach. Are you stuck in a local optimum? Is there a category of ideas you haven't tried yet?

## Anti-overfitting rules

- The backtest uses the **validation split** (last 30% of data). The strategy must generalize to unseen market conditions.
- Avoid strategies with more than 10 tunable parameters. Every parameter is a degree of freedom that can overfit.
- Be suspicious of win_rates above 70% — this almost certainly means overfitting to the validation set or a bug in the strategy.
- Prefer robust, simple logic over complex fragile logic. A strategy that works "because of three nested if-statements with magic numbers" is not a real strategy.
- If adding complexity doesn't improve win_rate by at least 1%, don't keep it.
- Periodically sanity-check: does the strategy's logic make economic sense? Would you trust it with real money? If not, simplify.
