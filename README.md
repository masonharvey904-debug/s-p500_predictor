# S&P 500 Direction Predictor (Python + Scikit-Learn)

Predicts whether the S&P 500 will close up or down the next day, using a Random 
Forest trained on rolling technical indicators and evaluated with a walk-forward 
backtest to avoid look-ahead bias.

## Why this exists

Predicting daily market direction is close to a coin flip most of the time, and 
it's easy to build a backtest that looks great purely because it's cheating — 
using future data the model wouldn't actually have had at the time. The point of 
this project wasn't to find a magic signal, but to build the pipeline properly: 
strict walk-forward validation, a precision-focused threshold instead of raw 
accuracy, and an honest comparison against a naive baseline.

## How it works

**1. Data**

Pulls full historical daily price and volume data for the S&P 500 (`^GSPC`) via 
`yfinance`, stripping out dividends and splits so the model sees pure price 
action.

**2. Target**

Binary label: did tomorrow's close end up higher than today's?

$$\text{Target}_t = \mathbb{I}(S_{t+1} > S_t)$$

**3. Features**

Rather than using raw prices (which aren't stationary and don't generalize well 
across different market regimes), the model uses ratios and trends computed 
across several lookback horizons ($h \in \{2, 5, 60, 250, 1000\}$) — roughly 
2 days out to 4 years:

- **Close price ratio** — current close vs. rolling average, to capture 
  short- and long-term mean reversion:

$$\text{Ratio}_h(t) = \frac{S_t}{\frac{1}{h}\sum_{i=0}^{h-1} S_{t-i}}$$

- **Rolling trend** — cumulative sum of past directional moves over each 
  window, to capture momentum.

**4. Walk-forward backtesting**

A model trained once on all historical data and tested on the same period is 
close to meaningless for a time series — it's implicitly seeing the future. 
Instead, this trains on a rolling 2,500-day window and steps forward 250 days 
at a time, retraining each step, so every prediction is genuinely out-of-sample.

**5. Model and threshold**

A Random Forest classifier outputs a probability of an upward move:

$$P(\text{Up} \mid X_t) = \mathcal{F}(X_t)$$

Rather than using the default 0.5 cutoff, predictions only trigger at 0.60+ 
confidence:

$$\text{Prediction}_t = \begin{cases} 1 & \text{if } P(\text{Up}\mid X_t) \ge 0.60 \\ 0 & \text{otherwise} \end{cases}$$

This trades away some recall for precision — fewer predictions, but the ones 
made should be more reliable.

**6. Evaluation**

Precision is the main metric, since a "predict up" model is only useful if it 
beats simply guessing "up" every day (which, given the market's long-term 
upward drift, is a surprisingly strong baseline).

$$\text{Precision} = \frac{\text{True Positives}}{\text{True Positives} + \text{False Positives}}$$

## Dependencies

```bash
pip install yfinance pandas numpy scikit-learn
```

## Notes / caveats

- Daily direction is extremely close to random noise; even a well-built pipeline 
  like this should be judged against the naive baseline, not treated as evidence 
  the market is predictable.
- No transaction costs or slippage — precision above baseline doesn't 
  automatically mean a profitable strategy.
- Feature set is purely price/volume-based; no macro, sentiment, or fundamental 
  data included.
