# %% [markdown]
# # Can we forecast the price of gold?
#
# **Type:** forecasting · **Industry:** mining · **Model:** autoregression (AR)
#
# Gold is one of Tanzania's biggest exports, so its price matters to the whole country. Many people sell "AI" that predicts it. This lesson tests the idea honestly.
#
# **The data is real:** the average world gold price for each month since 1990, in US dollars per ounce.

# %%
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error

from ml_tz import charts, data, report

gold = data.gold()
print(f"{len(gold)} months, {gold.index[0]:%B %Y} to {gold.index[-1]:%B %Y}")
charts.lines({"gold": gold}, "Gold price (US dollars per ounce)", zero=True)

# %% [markdown]
# ## 1. Predict the change, not the price
#
# Prices drift upwards over the years, so last year's levels tell the model little about this year's. The **monthly change in percent** behaves much more evenly.
#
# An **autoregression** predicts the next change from the last few changes. Here we use the last 12.

# %%
change = np.log(gold).diff().dropna()
LAGS = 12
table = pd.concat({f"{k} months ago": change.shift(k) for k in range(1, LAGS + 1)}, axis=1).dropna()
answer = change[table.index]
links = pd.Series({k: change.autocorr(k) for k in range(1, 13)})
charts.heat(links.to_frame("link").T, "How strongly each month's change is linked to earlier ones (1 = fully)",
            x="months earlier", decimals=2, diverging=True)

# %% [markdown]
# ## 2. Walk forward through 15 years
#
# For each month since 2010 we train only on earlier months, then forecast one month ahead. The opponent is the simplest forecast there is: **next month's price equals this month's price**.

# %%
start = table.index.searchsorted(pd.Timestamp("2010-01-01"))
forecasts = {}
for i in range(start, len(table)):
    model = RidgeCV(alphas=np.logspace(-3, 2, 12)).fit(table.iloc[:i], answer.iloc[:i])
    last_price = gold[table.index[i - 1]]
    forecasts[table.index[i]] = last_price * np.exp(model.predict(table.iloc[[i]])[0])
forecast = pd.Series(forecasts)
real, same = gold[forecast.index], gold.shift(1)[forecast.index]

report("Average mistake one month ahead", mean_absolute_error(real, forecast), mean_absolute_error(real, same),
       "same as this month", better="lower", unit="dollars")

# %% [markdown]
# ## 3. The picture that fools people
#
# This chart looks impressive. The forecast follows the real price closely! But look carefully: it mostly **copies last month**, one step late.

# %%
recent = slice("2023-01-01", None)
charts.lines({"real price": real[recent], "forecast": forecast[recent]},
             "Forecast against reality looks great, but look at the delay (dollars)")

# %% [markdown]
# A better test: does it at least get the **direction** right?

# %%
right = np.sign(forecast - same) == np.sign(real - same)
always_up = (real > same)
charts.bars({"the model": 100 * right.mean(), "always say 'up'": 100 * always_up.mean(), "tossing a coin": 50.0},
            "How often the direction was right", unit="%", highlight="the model")

# %% [markdown]
# ## What we learned
#
# The model and "same as this month" are about equal, and the direction is right 53% of the time against 52% for always saying "up". That is **no useful skill**. If past prices alone showed where gold was going, traders would act on it at once and the pattern would vanish.
#
# So be suspicious of anyone who shows you a chart like the one above to sell a trading robot. This is a lesson about testing, not advice about buying gold.
#
# ## Try it
# 1. Plot the forecast and `same` together. Can you tell them apart?
# 2. Forecast 6 months ahead. Does the model gain or lose against "same as this month"?
# 3. Next time someone shows you a price prediction chart, ask one question: *how does it compare with yesterday's price?*
