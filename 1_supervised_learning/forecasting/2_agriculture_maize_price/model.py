# %% [markdown]
# # What will maize cost in 3 months?
#
# **Type:** forecasting (regression over time) · **Industry:** agriculture · **Model:** gradient boosted trees on past prices
#
# A farmer with maize in store has to decide: sell now, or wait? A useful forecast must beat the simplest one, which is "the price will stay the same".
#
# **The data is real.** It holds wholesale prices from Tanzanian markets, May 2021 to July 2025.

# %%
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

from ml_tz import charts, data, report

AHEAD = 3  # months
prices = data.crop_prices()
prices["month"] = prices["date"].dt.to_period("M")
# One price per market and month. The median ignores single typing mistakes.
table = prices.pivot_table(index="month", columns="market", values="maize", aggfunc="median") / 100
table = table.reindex(pd.period_range(table.index.min(), table.index.max(), freq="M"))
table = table.loc[:, table.notna().sum() >= 30]
country = table.median(axis=1)
charts.lines({"maize": pd.Series(country.to_numpy(), index=country.index.to_timestamp())},
             "Middle maize price across markets (TZS per kg)", zero=True)

# %% [markdown]
# ## 1. Turn a time series into a table
#
# Tree models don't know about time. So for every market and month we write down what a trader would know **on that day**:
#
# - the price now, and 1, 2, 3 and 6 months ago
# - the middle price in the whole country
# - the month of the target date, because prices fall after the harvest
#
# The answer is the price 3 months later. We predict the **change in percent**, so cheap and expensive markets can be learned together.

# %%
rows = []
for market in table:
    price = table[market]
    rows.append(pd.DataFrame({
        "market": market, "month": table.index, "now": price,
        **{f"change over {k} months": np.log(price / price.shift(k)) for k in (1, 2, 3, 6)},
        "against the country": np.log(price / country),
        "country change over 3 months": np.log(country / country.shift(3)),
        "target month": (table.index + AHEAD).month,
        "future": price.shift(-AHEAD),
    }))
examples = pd.concat(rows, ignore_index=True).dropna(subset=["now", "future"])
clue_names = [c for c in examples if c not in ("market", "month", "now", "future")]

# %% [markdown]
# ## 2. Test by walking forward
#
# Never shuffle time. We stand at one month, train only on what was known by then, forecast, and move one month on. This is called **walk-forward testing**, and it copies real use.
#
# Note the small detail in the code: when we stand in March, the last answer we may learn from is a price that was already **known** in March, so the example must start 3 months earlier.

# %%
results = []
for month in sorted(examples["month"].unique())[24:]:
    known = examples[examples["month"] + AHEAD <= month]
    ask = examples[examples["month"] == month]
    model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=150, learning_rate=0.05,
                                          max_leaf_nodes=8, min_samples_leaf=20, random_state=0)
    model.fit(known[clue_names], np.log(known["future"] / known["now"]))
    # A tiny second model with one clue: is this market cheap or dear compared with the country?
    one_clue = LinearRegression(fit_intercept=False)
    one_clue.fit(known[["against the country"]], np.log(known["future"] / known["now"]))
    results.append(ask.assign(
        forecast=ask["now"] * np.exp(model.predict(ask[clue_names])),
        tiny=ask["now"] * np.exp(one_clue.predict(ask[["against the country"]]))))
results = pd.concat(results)
charts.bars({"trees with 7 clues": mean_absolute_error(results["future"], results["forecast"]),
             "one clue only": mean_absolute_error(results["future"], results["tiny"]),
             "the price stays the same": mean_absolute_error(results["future"], results["now"])},
            "Average mistake 3 months ahead (TZS per kg, lower is better)", highlight="trees with 7 clues")
report("Average mistake 3 months ahead", mean_absolute_error(results["future"], results["forecast"]),
       mean_absolute_error(results["future"], results["now"]), "the price stays the same",
       better="lower", unit="TZS per kg")

# %% [markdown]
# ## 3. See it month by month

# %%
by_month = results.assign(target=(results["month"] + AHEAD)).groupby("target")[["future", "forecast", "now"]].median()
by_month.index = by_month.index.to_timestamp()
charts.lines({"what happened": by_month["future"], "model, 3 months before": by_month["forecast"],
              "same price as 3 months before": by_month["now"]},
             "Middle maize price: forecasts against reality (TZS per kg)", zero=True)

# %% [markdown]
# ## What we learned
#
# **The model lost**, and that is worth knowing. Trees with 7 clues were off by about 173 TZS per kg, while "the price stays the same" was off by 126. Even a tiny model with one clue only drew level.
#
# Why? The data covers four years, with just **one** big rise and fall. The trees learned that one story by heart, and the next one was different. More of the same model won't fix this. More years, rainfall, border closures and stocks might. Until then, the honest forecast is "about the same as today".
#
# ## Try it
# 1. Set `AHEAD = 1`. Is it easier or harder to beat "the price stays the same"?
# 2. Would following the model have earned more? For each market and month, "wait" if the forecast is higher than `now`, otherwise sell. Compare the average price with always selling at once.
# 3. Try `beans` or `rice` instead of `maize`.
