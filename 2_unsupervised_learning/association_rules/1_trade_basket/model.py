# %% [markdown]
# # What do people buy together?
#
# **Type:** association rules · **Industry:** trade · **Model:** Apriori
#
# "People who buy bread also buy milk." If you know such rules, you can place products side by side, sell them as a set, or suggest one with the other.
#
# **The data is real, but not from Tanzania:** a year of orders from a British online gift shop.

# %%
import pandas as pd

from ml_tz import charts, data, report
from ml_tz.rules import find_rules, yes_no_table

orders = data.shop_orders()
baskets = orders.groupby("order")["name"].agg(set)
print(f"{len(baskets):,} baskets, {baskets.map(len).median():.0f} different products in the middle one")

# %% [markdown]
# ## 1. Three numbers for every rule
#
# For a rule "**if A, then B**":
#
# - **support:** in what share of all baskets do A and B appear together? (Is it common enough to matter?)
# - **confidence:** of the baskets with A, how many also have B?
# - **lift:** how many times more often than chance? Lift 1 means no link at all.
#
# Confidence alone can fool you. If 90% of people buy a carrier bag, then "bread → bag" has 90% confidence and means nothing. **Lift** corrects for that.
#
# ## 2. How Apriori saves time
#
# With 3,600 products there are over 6 million pairs. Apriori uses one simple fact: **if A is rare, then every set that contains A is rare too.** So it drops rare products first, and checks only pairs of what is left. The code is in `ml_tz/rules.py`, in about 40 lines.
#
# We look for rules in the first 9 months, and keep the last 3 for a check.

# %%
month = orders.groupby("order")["time"].first().dt.to_period("M")
early, late = baskets[month < "2011-09"], baskets[month >= "2011-09"]
table = yes_no_table(early, min_support=0.01)
rules = find_rules(table, min_support=0.01, min_confidence=0.5)
print(f"{table.shape[1]} products are common enough, giving {len(rules)} rules\n")
print(rules.head(8).round(2).to_string(index=False))

# %% [markdown]
# ## 3. Do the rules still hold later?
#
# If you search through thousands of pairs, some will look linked by pure luck. So we check the rules on the baskets they were **not** made from.

# %%
later = yes_no_table(late, columns=table.columns)
top = rules.head(50).copy()
top["later confidence"] = [later.loc[later[a], b].mean() for a, b in zip(top["if"], top["then"])]
top["chance"] = [later[b].mean() for b in top["then"]]
charts.dots(100 * top["confidence"], 100 * top["later confidence"],
            "The 50 strongest rules: before and after (dashed line = unchanged)",
            "confidence in the first 9 months (%)", "confidence in the last 3 months (%)", size=30, line=True)
report("Basket has B, when it has A (last 3 months)", 100 * top["later confidence"].mean(), 100 * top["chance"].mean(),
       "any basket", unit="%")

# %% [markdown]
# ## What we learned
#
# The rules held up on later baskets: when A was in the basket, B was too about 81% of the time, against less than 1% in any basket. Many of the strongest rules are simply sets, such as herb markers for different herbs. True, but the shop knew that. **The strongest rule isn't always the most useful one.** Look for the ones that surprise you.
#
# ## Try it
# 1. Lower `min_support` to 0.005. You get more rules. Are they as reliable later?
# 2. Sort the rules by `confidence` instead of `lift`. Which list would you give to a shop manager?
# 3. Use your own sales: you only need an order number and a product name on each line.
