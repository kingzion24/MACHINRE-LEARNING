# %% [markdown]
# # Which customers behave alike?
#
# **Type:** clustering · **Industry:** trade · **Model:** hierarchical clustering
#
# A shop shouldn't send the same message to its best customer and to someone who came once a year ago. Shops often sort customers by three numbers, known as **RFM**:
#
# - **Recency:** days since the last order
# - **Frequency:** how many orders
# - **Monetary:** how much money
#
# **The data is real, but not from Tanzania:** a year of orders from a British online gift shop.

# %%
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.preprocessing import StandardScaler

from ml_tz import charts, data, report

orders = data.shop_orders()
today = orders["time"].max().normalize() - pd.Timedelta(days=90)
before, after = orders[orders["time"] < today], orders[orders["time"] >= today]

rfm = before.groupby("customer").agg(last=("time", "max"), frequency=("order", "nunique"), money=("spent", "sum"))
rfm.insert(0, "recency", (today - rfm.pop("last")).dt.days)
print(rfm.describe().loc[["min", "50%", "max"]].round(0).to_string())

# %% [markdown]
# ## 1. How hierarchical clustering works
#
# 1. Start with every customer alone in a group of one.
# 2. Join the two groups that are most alike.
# 3. Repeat until everyone is in one big group.
#
# This builds a family tree. You then cut the tree at the height you like. Unlike k-means, you can decide on the number of groups **after** the work is done.
#
# When a join is expensive, two very different groups were forced together. That is a good place to stop.

# %%
scaled = StandardScaler().fit_transform(np.log1p(rfm))
tree = linkage(scaled, method="ward")
cost = pd.Series(tree[-9:, 2][::-1], index=range(1, 10))
charts.lines({"cost": cost}, "Cost of joining groups further (stop before it climbs steeply)",
             x="groups left after joining", y="cost of the join", zero=True)

# %%
GROUPS = 4
rfm["group"] = fcluster(tree, GROUPS, criterion="maxclust")
order = rfm.groupby("group")["money"].median().sort_values(ascending=False).index
rfm["group"] = rfm["group"].map({old: f"group {new}" for new, old in enumerate(order, 1)})
summary = rfm.groupby("group").agg(customers=("money", "size"), recency=("recency", "median"),
                                   frequency=("frequency", "median"), money=("money", "median"))
summary["share of money %"] = 100 * rfm.groupby("group")["money"].sum() / rfm["money"].sum()
print(summary.round(0).astype(int).to_string())

# %% [markdown]
# ## 2. Do the groups say anything about the future?
#
# Groups are only useful if they behave differently **later**. We made them with orders before a certain date. Now we check who came back in the 90 days after it.

# %%
came_back = rfm.index.isin(after["customer"])
returned = 100 * pd.Series(came_back, index=rfm.index).groupby(rfm["group"]).mean()
charts.bars(returned, "Customers who ordered again in the next 90 days", unit="%")
report("Came back within 90 days", returned.max(), 100 * came_back.mean(), "average customer", unit="%")

# %%
sample = rfm.sample(1500, random_state=0)
biggest = set(rfm["group"].value_counts().index[:3])
charts.dots(sample["frequency"], sample["money"], "Customers by number of orders and money spent",
            "orders", "pounds spent", group=[g if g in biggest else "other" for g in sample["group"]], log=True)

# %% [markdown]
# ## What we learned
#
# The groups say something real about the future: 86% of group 1 came back within 90 days, but only 37% of group 4. Group 1 is about 1 customer in 8, and brought in more than half of the money. That is where a shop should spend its attention first.
#
# ## Try it
# 1. Change `GROUPS` to 3 and to 6. You don't need to build the tree again, only to cut it. Which is easiest to act on?
# 2. Write one message for each group. What would you say to good customers who have gone quiet?
# 3. Do this with your own sales: you only need a customer, a date and an amount per sale.
