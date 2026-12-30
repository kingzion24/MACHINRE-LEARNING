# %% [markdown]
# # Find the typing mistakes in market prices
#
# **Type:** anomaly detection · **Industry:** agriculture · **Model:** robust distance from the neighbours (Hampel filter)
#
# Crop prices are typed in by hand in dozens of markets. One extra zero can ruin an average, and mislead farmers and officials.
#
# **The data is real**, and so are the mistakes we find: wholesale prices from Tanzanian markets, 2021 to 2025. It also shows that a good anomaly detector can be a few lines long.

# %%
import numpy as np
import pandas as pd

from ml_tz import charts, data, report

prices = data.crop_prices()
long = prices.melt(["date", "market"], data.CROPS, "crop", "price").dropna().sort_values(["market", "crop", "date"])
long["price"] /= 100  # TZS per kg
print(f"{len(long):,} prices. Lowest {long['price'].min():,.0f}, highest {long['price'].max():,.0f} TZS per kg")

# %% [markdown]
# ## 1. Why not just flag very high prices?
#
# 900 TZS per kg is normal for maize in one month and strange in another. Beans always cost more than maize. "Strange" only means something **compared with similar prices**: the same crop, in the same market, around the same time.
#
# ## 2. The method
#
# For each price:
# 1. Take the 11 nearest reports in time (5 before, 5 after, and itself), for the same crop and market.
# 2. Find their **median**. Unlike the average, the median isn't moved by one crazy number.
# 3. Measure how far the price is from it, in percent, and compare that with how much prices in this group normally move.

# %%
def strangeness(table):
    log_price = np.log(table["price"])
    groups = log_price.groupby([table["market"], table["crop"]])
    neighbours = groups.transform(lambda s: s.rolling(11, center=True, min_periods=5).median())
    distance = (log_price - neighbours).abs()
    usual = distance.groupby([table["market"], table["crop"]]).transform("mean")
    return distance / (usual + 0.05)  # 0.05: never call a move of a few percent strange


long["strangeness"] = strangeness(long)
worst = long.nlargest(12, "strangeness")
print(worst[["date", "market", "crop", "price", "strangeness"]].to_string(index=False, float_format="{:,.1f}".format))

# %% [markdown]
# ## 3. Look at one of them

# %%
first = worst.iloc[0]
story = long[(long["market"] == first["market"]) & (long["crop"] == first["crop"])]
around = story[(story["date"] - first["date"]).abs() < pd.Timedelta(days=120)].set_index("date")["price"]
charts.lines({"reported price": around}, f"{first['crop'].capitalize()} in {first['market']}: one of these is a mistake (TZS per kg)",
             zero=True)

# %% [markdown]
# ## 4. How good is the detector?
#
# Nobody marked the real mistakes, so we can't score it directly. A neat way out is to **plant** mistakes ourselves, and see if the detector finds them. We take 200 random prices and give them typical slips: a digit too many, a digit too few, or two digits swapped (18 becomes 81).

# %%
rng = np.random.default_rng(0)
test = long.drop(columns="strangeness").reset_index(drop=True)
planted = rng.choice(len(test), 200, replace=False)


def slip(price):
    kind = rng.integers(3)
    if kind == 0:
        return price * 10
    if kind == 1:
        return price / 10
    digits = str(int(price))
    return float(digits[1] + digits[0] + digits[2:]) if len(digits) > 1 else price * 10


test.loc[planted, "price"] = [max(slip(p), 1) for p in test.loc[planted, "price"]]
is_planted = test.index.isin(planted)


def found_in_top(score, checks=400):
    return 100 * is_planted[np.argsort(-np.asarray(score))[:checks]].sum() / is_planted.sum()


by_crop = np.log(test["price"]).groupby(test["crop"])
simple = (np.log(test["price"]) - by_crop.transform("mean")).abs()
report("Planted mistakes found by checking 400 prices", found_in_top(strangeness(test)), found_in_top(simple),
       "furthest from the crop's average", unit="%")

# %% [markdown]
# ## What we learned
#
# Two lines of logic, compare with the neighbours and use the median, found real mistakes in published prices, such as wheat at 13,500 TZS per kg. It also found about 93% of the mistakes we planted, against about 84% for the simple way. **You don't always need machine learning in the fancy sense.** Clean your data like this before you train anything else on it.
#
# ## Try it
# 1. Which slips does it miss? Compare the planted prices that rank low with those that rank high.
# 2. Change the window from 11 to 5 and to 31 reports. What is the trade-off?
# 3. Use the same function on your own records, such as daily sales or stock counts.
