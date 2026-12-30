# %% [markdown]
# # "Customers like you also bought..."
#
# **Type:** recommendation · **Industry:** trade · **Model:** item-to-item collaborative filtering
#
# A shop with thousands of products can only show a customer a few. Which ones? Online shops often answer: **products bought by people who bought the same things as you**.
#
# **The data is real, but not from Tanzania:** a year of orders from a British online gift shop.

# %%
import numpy as np
import pandas as pd

from ml_tz import charts, data, report

orders = data.shop_orders()
split = pd.Timestamp("2011-10-01")
before, after = orders[orders["time"] < split], orders[orders["time"] >= split]
names = orders.drop_duplicates("product").set_index("product")["name"]

# Products bought by at least 20 customers, so there is something to compare.
buyers = before.groupby("product")["customer"].nunique()
products = buyers.index[buyers >= 20]
bought = pd.crosstab(before["customer"], before["product"])[products] > 0
print(f"{bought.shape[0]:,} customers and {bought.shape[1]:,} products. "
      f"Only {100 * bought.to_numpy().mean():.1f}% of the table is filled")

# %% [markdown]
# ## 1. How alike are two products?
#
# Picture a table with one row per customer and one column per product. Two products are alike if **the same customers** bought them.
#
# We measure this with **cosine similarity**: the number of shared buyers, divided by what you'd expect from how popular each one is. 1 means exactly the same buyers, 0 means none in common.

# %%
table = bought.to_numpy(np.float32)
size = np.sqrt((table ** 2).sum(axis=0))
alike = (table.T @ table) / np.outer(size, size)
np.fill_diagonal(alike, 0)

example = products[int(table.sum(axis=0).argmax())]
closest = pd.Series(alike[products.get_loc(example)], index=names[products]).nlargest(6)
charts.bars(closest, f"Most like '{names[example]}'", decimals=2)

# %% [markdown]
# ## 2. Recommend
#
# For a customer, add up the similarity of every product to all the products they already bought. Recommend the highest totals they don't have yet.
#
# To stop popular products from winning every time, we only count the 30 closest relatives of each product.

# %%
KEEP = 30
limit = np.sort(alike, axis=0)[-KEEP]
near = np.where(alike >= limit, alike, 0)


def recommend(rows, top=10):
    """The best new products for each customer (a row of the table)."""
    score = table[rows] @ near.T
    score[table[rows] > 0] = -1  # never recommend what they already have
    return np.argsort(-score, axis=1)[:, :top]


# %% [markdown]
# ## 3. Test it on the future
#
# We only used orders before October. Did customers later buy what we would have suggested? The opponent shows everyone the 10 best sellers they don't own yet.
#
# We only count products that are **new** to the customer. Suggesting what someone buys every week is easy and useless.

# %%
later = after[after["product"].isin(products)].groupby("customer")["product"].agg(set)
returning = [c for c in later.index if c in bought.index]
rows = bought.index.get_indexer(returning)
own = [set(products[table[r] > 0]) for r in rows]
new = [later[c] - o for c, o in zip(returning, own)]
use = [i for i, n in enumerate(new) if n]

suggested = recommend(rows)
popularity = np.tile(table.sum(axis=0), (len(rows), 1))
popularity[table[rows] > 0] = -1
best_sellers = np.argsort(-popularity, axis=1)[:, :10]


def hit(lists):
    return 100 * np.mean([bool(set(products[lists[i]]) & new[i]) for i in use])


print(f"{len(use)} customers came back and bought something new")
report("Customers who later bought at least 1 of our 10", hit(suggested), hit(best_sellers), "10 best sellers", unit="%")

# %%
variety = pd.Series({"our recommendations": len(np.unique(suggested)), "best sellers": len(np.unique(best_sellers))})
charts.bars(variety, "Different products shown across all customers", highlight="our recommendations")

person = use[0]
print("Bought before:   ", "; ".join(names[list(own[person])[:4]]))
print("We suggest:      ", "; ".join(names[products[suggested[person][:4]]]))
print("Bought later:    ", "; ".join(names[list(new[person])[:4]]))

# %% [markdown]
# ## What we learned
#
# About 42% of returning customers later bought at least one of our 10 suggestions, against 29% for the best sellers. The shop also shows over 1,000 different products instead of about 70, which gives small products a chance.
#
# One caution: these customers bought the products **without** seeing our suggestions. To know if recommendations really sell more, show them to half of the customers and compare. That is called an A/B test.
#
# ## Try it
# 1. Change `KEEP` to 5 and to 500. What happens to the hits and to the variety?
# 2. A brand-new customer has bought nothing. What does `recommend` return? This is the **cold start** problem. What would you show them?
# 3. Use your own sales: you need a customer, a product and a date.
