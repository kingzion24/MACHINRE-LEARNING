# %% [markdown]
# # Which water pumps should the repair team visit first?
#
# **Type:** ranking (put things in the best order) · **Industry:** agriculture and rural water · **Model:** pointwise ranking with boosted trees
#
# The classification lesson asked *is this pump broken?* A repair team asks something different: **"We can visit 20 pumps this week. Which 20?"** Only the top of the list matters. That is a ranking problem.
#
# **The data is real:** 59,400 water points in Tanzania.

# %%
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from ml_tz import charts, data, report

pumps = data.water_pumps()
pumps["broken"] = pumps["status"] == "non functional"
numbers = ["longitude", "latitude", "gps_height", "population", "age", "amount_tsh"]
categories = ["basin", "extraction_type_class", "management", "payment_type", "source_type", "waterpoint_type"]
# As in the classification lesson, we leave out what you only learn by visiting, such as "the source is dry".
clues = pumps[numbers + categories].copy()
clues[categories] = clues[categories].astype("category")

# %% [markdown]
# ## 1. Rank inside each district
#
# A team in Mbeya can't fix a pump in Mtwara. So we make one list **per district** (LGA). We also test on districts that the model has never seen, as if the project arrived somewhere new.

# %%
districts = pumps["lga"].value_counts()
big = districts.index[districts >= 150]
rng = np.random.default_rng(0)
new_places = set(rng.choice(big, 30, replace=False))
test = pumps["lga"].isin(new_places)
model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, min_samples_leaf=50,
                                       categorical_features="from_dtype", random_state=0)
model.fit(clues[~test], pumps.loc[~test, "broken"])
ranked = pumps[test].assign(risk=model.predict_proba(clues[test])[:, 1])
print(f"Learned from {(~test).sum():,} pumps, ranking {test.sum():,} pumps in {len(new_places)} new districts")

# %% [markdown]
# ## 2. Measure only the top of the list
#
# **Precision at 20:** of the first 20 pumps on the list, how many are really broken? What happens at place 300 doesn't matter, because nobody gets there.
#
# The opponent is a sensible rule: visit the **oldest** pumps first.

# %%
def precision_at(table, column, k):
    first = table.sort_values(column, ascending=False, kind="stable").groupby("lga").head(k)
    return 100 * first.groupby("lga")["broken"].mean()


ranked["age_or_middle"] = ranked["age"].fillna(ranked["age"].median())
ours, oldest = precision_at(ranked, "risk", 20), precision_at(ranked, "age_or_middle", 20)
report("Broken pumps among the first 20 visits", ours.mean(), oldest.mean(), "oldest first", unit="%")
print(f"\nVisiting at random would find {100 * ranked.groupby('lga')['broken'].mean().mean():.0f}%")

# %%
lengths = [5, 10, 20, 40, 80]
charts.lines({"our ranking": pd.Series([precision_at(ranked, "risk", k).mean() for k in lengths], index=lengths),
              "oldest first": pd.Series([precision_at(ranked, "age_or_middle", k).mean() for k in lengths], index=lengths)},
             "Broken pumps found, by length of the list", x="pumps visited per district", y="% broken", zero=True)

# %% [markdown]
# ## 3. Add what you care about
#
# Risk isn't everything. A broken pump that serves 500 people matters more than one that serves 5. A ranking can combine both:
#
# > priority = chance that it is broken × people who depend on it

# %%
served = ranked[ranked["population"].notna()].copy()
served["priority"] = served["risk"] * served["population"]


def people_helped(column):
    first = served.sort_values(column, ascending=False).groupby("lga").head(20)
    return first.loc[first["broken"], "population"].sum()


charts.bars({"by risk × people": people_helped("priority"), "by risk only": people_helped("risk"),
             "by people only": people_helped("population")},
            "People at broken pumps reached by 20 visits per district", highlight="by risk × people")

# %%
place = served["lga"].value_counts().index[0]
first = served[served["lga"] == place].nlargest(5, "priority")
print(f"First visits in {place}:")
print(first[["ward", "waterpoint_type", "quantity", "population", "risk", "status"]].round(2).to_string(index=False))

# %% [markdown]
# ## What we learned
#
# In districts it had never seen, about 86% of the first 20 pumps on our list really were broken, against 59% for the oldest first and 43% at random. Teams would waste far fewer trips.
#
# Adding the number of people changes the list completely, and more than triples the people reached compared with risk alone. **The model gives you the risk. What matters is your decision, not the computer's.** Note that the best list can still contain a pump that works: it is a list of good bets.
#
# ## Try it
# 1. The team drives. Add the distance from the district office to the priority. How would you combine it?
# 2. Compare new districts with known ones: split the pumps at random instead. How much better does the ranking look, and which number would you promise a client?
# 3. Which districts have the worst ranking (`ours.nsmallest(5)`)? What is special about them?
