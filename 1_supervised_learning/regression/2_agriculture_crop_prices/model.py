# %% [markdown]
# # What should rice cost in a market with no price data?
#
# **Type:** regression · **Industry:** agriculture · **Model:** random forest
#
# Farmers get better deals when they know a fair price. But only some markets report prices. Can we estimate the price in a market from its **location** and the **date**?
#
# This lesson teaches an important habit: **test the model the way you will use it.**
#
# **The data is real.** It holds wholesale prices from 43 Tanzanian markets, May 2021 to July 2025, first published by the Ministry of Industry and Trade.

# %%
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict

from ml_tz import charts, data, report

prices = data.crop_prices().dropna(subset=["rice"])
monthly = (prices.groupby(["market", "latitude", "longitude", prices["date"].dt.to_period("M")])["rice"]
           .median().reset_index())
monthly["rice"] /= 100  # TZS per kg
monthly["months"] = monthly["date"].dt.year * 12 + monthly["date"].dt.month
monthly["season"] = monthly["date"].dt.month
print(f"{len(monthly):,} monthly prices from {monthly['market'].nunique()} markets")

middle = monthly.groupby("date")["rice"].median()
middle.index = middle.index.to_timestamp()
charts.lines({"rice": middle}, "Middle rice price across markets (TZS per kg)", zero=True)

# %% [markdown]
# ## 1. The wrong way to test
#
# Suppose we hide random rows. The model may see Arusha in March and May, and then be asked about Arusha in April. That is too easy. It isn't what we need, which is a price for a market we know **nothing** about.
#
# ## 2. The right way
#
# Hide **whole markets**. The model never sees any price from the market it is tested on. This is called **grouped cross-validation**.

# %%
clues = monthly[["latitude", "longitude", "months", "season"]]
model = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.75, random_state=0, n_jobs=-1)

random_rows = cross_val_predict(model, clues, monthly["rice"], cv=KFold(10, shuffle=True, random_state=0))
new_markets = cross_val_predict(model, clues, monthly["rice"], cv=GroupKFold(10), groups=monthly["market"])
easy = mean_absolute_error(monthly["rice"], random_rows)
honest = mean_absolute_error(monthly["rice"], new_markets)
charts.bars({"hiding random rows": easy, "hiding whole markets": honest},
            "Same model, two ways to test: average mistake (TZS per kg)", highlight="hiding whole markets")

# %% [markdown]
# ## 3. Compare with a simple guess
#
# The simple guess for a new market is the middle price in all **other** markets that month.

# %%
simple = np.empty(len(monthly))
for market in monthly["market"].unique():
    here = (monthly["market"] == market).to_numpy()
    others = monthly[~here].groupby("months")["rice"].median()
    simple[here] = monthly.loc[here, "months"].map(others)
report("Average mistake in markets never seen", honest, mean_absolute_error(monthly["rice"], simple),
       "that month's middle price", better="lower", unit="TZS per kg")

# %% [markdown]
# ## 4. Where does it struggle?

# %%
by_market = (pd.Series(new_markets, index=monthly.index) - monthly["rice"]).abs().groupby(monthly["market"]).mean()
places = monthly.drop_duplicates("market").set_index("market").loc[by_market.index]
label = [name if name in by_market.nlargest(5).index else "" for name in by_market.index]
charts.dots(places["longitude"], places["latitude"], "The 5 hardest markets are named (a bigger dot is a bigger mistake)",
            "longitude", "latitude", size=(by_market / 2).clip(8, 400), names=label)

# %% [markdown]
# ## What we learned
#
# The same model looks much better when random rows are hidden (about 156 TZS off) than when whole markets are hidden (about 230). **Only the second number is true for a new market.** It still beats the simple guess (about 267), so location does help. If you ever wonder why a model did well in testing and badly in real life, check how it was tested.
#
# ## Try it
# 1. Repeat for `maize` or `beans`. Which crop is easiest to price, and why might that be?
# 2. Add the distance to Dar es Salaam (about -6.8, 39.3) as a clue. Does it help?
# 3. What would you have told a farmer if you had only looked at the "random rows" score?
