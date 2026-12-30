# %% [markdown]
# # Draw a map of markets using only their prices
#
# **Type:** dimensionality reduction · **Industry:** agriculture · **Model:** multidimensional scaling (MDS)
#
# If two markets have similar prices for every crop, they are probably connected by trade. Can we draw a map of Tanzania's markets from **prices alone**, without knowing where they are? And does it look anything like the real map?
#
# **The data is real:** eight crops in Tanzanian markets, 2021 to 2025.

# %%
import numpy as np
import pandas as pd
from sklearn.manifold import MDS

from ml_tz import charts, data, report

prices = data.crop_prices()
prices["month"] = prices["date"].dt.to_period("M")
monthly = prices.groupby(["market", "month"])[data.CROPS].median()
# Compare each price with the whole country in the same month, so only local differences are left.
relative = np.log(monthly) - np.log(monthly.groupby("month").transform("median"))
usual = relative.groupby("market").median()
enough = monthly.groupby("market").size() >= 12
usual = usual[enough].dropna()
place = prices.groupby("market")[["latitude", "longitude", "region"]].first().loc[usual.index]
print(f"{len(usual)} markets, {usual.shape[1]} numbers for each")

# %%
extremes = usual.loc[usual.abs().sum(axis=1).nlargest(8).index]
charts.heat(100 * extremes, "Markets with the most unusual prices (% above or below the country)", diverging=True)

# %% [markdown]
# ## 1. How MDS works
#
# First measure how **different** every pair of markets is, across all 8 crops. Then place the markets on a flat page so that the distances on the page match those differences as closely as possible.

# %%
difference = np.sqrt(((usual.to_numpy()[:, None] - usual.to_numpy()[None]) ** 2).mean(axis=2))
page = MDS(n_components=2, metric="precomputed", init="random", n_init=20, random_state=0, normalized_stress="auto").fit_transform(difference)
zone = np.select([place["region"].isin(["Dar es Salaam", "Pwani", "Tanga", "Lindi", "Mtwara", "Morogoro"]),
                  place["region"].isin(["Mwanza", "Kagera", "Mara", "Shinyanga", "Simiyu", "Geita", "Kigoma", "Tabora"])],
                 ["coast and east", "lake and west"], "other regions")
charts.dots(page[:, 0], page[:, 1], "A map drawn from prices only", "", "", group=zone, size=60, names=usual.index)

# %% [markdown]
# ## 2. Does it know geography?
#
# For each market, take its nearest neighbour **on the price map** and measure the real distance between the two in kilometres. If prices know nothing about place, this is no closer than a random market.

# %%
def kilometres(a, b):
    lat1, lon1, lat2, lon2 = map(np.radians, [a["latitude"], a["longitude"], b["latitude"], b["longitude"]])
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(h))


real = np.array([[kilometres(a, b) for _, b in place.iterrows()] for _, a in place.iterrows()])
on_page = np.sqrt(((page[:, None] - page[None]) ** 2).sum(axis=2))
np.fill_diagonal(on_page, np.inf)
to_neighbour = real[np.arange(len(page)), on_page.argmin(axis=1)]
others = real.sum(axis=1) / (len(page) - 1)
report("Real distance to the nearest market on the price map", to_neighbour.mean(), others.mean(),
       "a random market", better="lower", unit="km")

# %% [markdown]
# ## What we learned
#
# Prices know some geography. The nearest market on the price map is about 340 km away in reality, against about 530 km for a random one. It is far from perfect, because roads, ports and local taste also shape prices. With only 29 markets, treat this as a hint and not as proof.
#
# ## Try it
# 1. Use only `maize` and `beans`. Does the map still know geography?
# 2. Replace MDS with `PCA(2)` on `usual`. How different is the picture?
# 3. Find a pair of markets that are close on the price map but far apart in reality. What could explain it?
