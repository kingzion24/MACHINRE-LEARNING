# %% [markdown]
# # When maize gets dearer, what else does?
#
# **Type:** association rules · **Industry:** agriculture · **Model:** Apriori
#
# Association rules aren't only for shopping baskets. Any list of "things that happened together" will do. Here each "basket" is **one market in one month**, and the "products" are events such as *maize went up*.
#
# **The data is real:** Tanzanian market prices, 2021 to 2025.

# %%
import numpy as np
import pandas as pd

from ml_tz import charts, data, report
from ml_tz.rules import find_rules

prices = data.crop_prices()
monthly = prices.groupby(["market", prices["date"].dt.to_period("M")])[data.CROPS].median()

# %% [markdown]
# ## 1. Turn prices into events
#
# An event is a change of more than 5% since the month before. We skip a month when the market did not report in the month before.

# %%
parts = []
for market, table in monthly.groupby("market"):
    table = table.droplevel("market")
    table = table.reindex(pd.period_range(table.index.min(), table.index.max(), freq="M"))
    parts.append(table.pct_change(fill_method=None).assign(market=market))
change = pd.concat(parts).rename_axis("month").reset_index().dropna(subset=data.CROPS, thresh=6)
events = pd.concat([(change[data.CROPS] > 0.05).add_suffix(" up"), (change[data.CROPS] < -0.05).add_suffix(" down")], axis=1)
print(f"{len(events):,} market-months")
charts.bars(100 * events.mean(), "How often each event happens (% of market-months)", unit="%")

# %% [markdown]
# ## 2. Find rules in the early years

# %%
early = change["month"] < "2024-01"
rules = find_rules(events[early], min_support=0.03, min_confidence=0.25)
print(rules.head(10).round(2).to_string(index=False))

# %% [markdown]
# ## 3. Do they hold in 2024 and 2025?
#
# This is the important step. Prices in 2022 were pushed up by unusual events, so rules from those years may not last.

# %%
top = rules.head(10).copy()
late_events = events[~early]
top["later lift"] = [late_events.loc[late_events[a], b].mean() / late_events[b].mean() for a, b in zip(top["if"], top["then"])]
charts.heat(top.assign(rule=top["if"] + " → " + top["then"]).set_index("rule")[["lift", "later lift"]],
            "Lift of the 10 strongest rules, before 2024 and after", decimals=1)
hit = np.mean([late_events.loc[late_events[a], b].mean() for a, b in zip(top["if"], top["then"])])
chance = np.mean([late_events[b].mean() for b in top["then"]])
report("B happens, when A happens (2024-25)", 100 * hit, 100 * chance, "any month", unit="%")

# %% [markdown]
# ## What we learned
#
# Unlike many patterns in prices, these rules held in 2024 and 2025. Sorghum and the millets move together, about three times more often than chance. They grow in similar dry areas and can replace each other in the kitchen, which may be the reason. The rules tell you what moves **at the same time**. They don't tell you what will move next month.
#
# ## Try it
# 1. Look for **early warnings**: compare events in one month with events in the *next* month (use `shift`). Is there any rule you could act on?
# 2. Change the 5% limit to 15%. Do big moves go together more strongly?
# 3. A rule says two things happen together. It doesn't say one **causes** the other. What could push two crop prices up at the same time?
