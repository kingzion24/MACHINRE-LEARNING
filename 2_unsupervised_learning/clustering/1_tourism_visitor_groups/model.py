# %% [markdown]
# # What kinds of visitors come to Tanzania?
#
# **Type:** clustering (find groups) · **Industry:** tourism · **Model:** k-means
#
# A tour company that knows its types of customers can design a trip for each one. Nobody has labelled the visitors for us, so the computer has to find the groups by itself. That is what makes this **unsupervised** learning: there are no right answers to learn from.
#
# **The data is real:** the tourism survey of 4,809 visiting groups.

# %%
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from ml_tz import charts, data, report

visits = data.tourism()

# %% [markdown]
# ## 1. Describe each visit with a few numbers
#
# Clustering puts things together when their numbers are close. So the numbers must be comparable:
#
# - We take logarithms, because a few groups stay for months or spend a fortune.
# - We **standardise**, so every column has the same spread. Otherwise the column with the biggest numbers would decide everything.

# %%
features = pd.DataFrame({
    "people": np.log1p(visits["people"]),
    "nights on the mainland": np.log1p(visits["night_mainland"]),
    "nights in Zanzibar": np.log1p(visits["night_zanzibar"]),
    "services in the package": visits[data.PACKAGE].sum(axis=1),
    "spent per person": np.log1p(visits["total_cost"] / visits["people"].clip(lower=1)),
})
scaled = StandardScaler().fit_transform(features)

# %% [markdown]
# ## 2. How k-means works
#
# 1. Put down *k* centres.
# 2. Give every visitor to the nearest centre.
# 3. Move each centre to the middle of its visitors.
# 4. Repeat 2 and 3 until nothing moves.
#
# You must choose *k*, the number of groups. The **silhouette** score helps: it is near 1 when groups are tight and far apart, and near 0 when they overlap.

# %%
def group(table, k):
    return KMeans(k, n_init=10, random_state=0).fit_predict(table)


quality = pd.Series({k: silhouette_score(scaled, group(scaled, k), sample_size=3000, random_state=0)
                     for k in range(2, 9)})
charts.lines({"silhouette": quality}, "How clear the groups are, for each number of groups",
             x="number of groups", y="silhouette", zero=True)

# %% [markdown]
# ## 3. Are the groups real?
#
# K-means **always** returns groups, even in pure noise. So we do a check: we shuffle every column separately. That destroys any link between the columns. If the shuffled data gives equally clear groups, ours mean nothing.

# %%
K = 4
rng = np.random.default_rng(0)
shuffled = np.column_stack([rng.permutation(column) for column in scaled.T])
report("Silhouette", quality[K], silhouette_score(shuffled, group(shuffled, K), sample_size=3000, random_state=0),
       "shuffled data")

# %% [markdown]
# ## 4. Get to know the groups
#
# The computer gives numbers, not names. **You** have to look inside and decide what each group is.

# %%
names = group(scaled, K)
profile = visits.assign(group=names, services=visits[data.PACKAGE].sum(axis=1),
                        per_person=visits["total_cost"] / visits["people"].clip(lower=1) / 1e6)
order = profile.groupby("group")["per_person"].median().sort_values().index
profile["group"] = profile["group"].map({old: f"group {new}" for new, old in enumerate(order, 1)})
summary = profile.groupby("group").agg(
    visits=("people", "size"), people=("people", "mean"), mainland=("night_mainland", "median"),
    zanzibar=("night_zanzibar", "median"), services=("services", "mean"), million_tzs=("per_person", "median"))
print(summary.round(1).to_string())
print()
print(profile.groupby("group")["main_activity"].agg(lambda s: ", ".join(s.value_counts().index[:2])).to_string())

# %%
relative = pd.DataFrame(scaled, columns=features.columns).groupby(profile["group"]).mean()
charts.heat(relative, "Each group compared with the average visitor (0 = average)", decimals=1, diverging=True)

# %% [markdown]
# ## What we learned
#
# The groups are clearer than in shuffled data (0.29 against 0.21), so there is something there. But 0.29 is modest: visitors shade into each other, and the lines between groups are partly our choice. Here is one way to name them:
#
# - **group 1:** short, cheap visits, arranged by themselves
# - **group 2:** long stays on the mainland, arranged by themselves
# - **group 3:** Zanzibar holidays
# - **group 4:** full packages on the mainland, the highest spending
#
# ## Try it
# 1. Set `K = 3` and then `K = 6`. Which number of groups would be most useful to a tour company? The best silhouette isn't always the most useful answer.
# 2. Remove the `StandardScaler`. What decides the groups now?
# 3. Give each group a name and one idea for a trip to sell them.
