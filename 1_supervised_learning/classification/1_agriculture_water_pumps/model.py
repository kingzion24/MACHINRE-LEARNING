# %% [markdown]
# # Which village water pumps are broken?
#
# **Type:** classification (pick a category) · **Industry:** agriculture and rural water · **Model:** gradient boosted trees
#
# Villages and farms depend on shared water points. Sending someone to check every one is slow and costly. If a model can say which pumps are probably broken, repair teams can go there first.
#
# **The data is real.** It covers 59,400 water points in Tanzania, collected by Taarifa and the Ministry of Water, mostly from 2011 to 2013.

# %%
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

from ml_tz import charts, data, report

pumps = data.water_pumps()
charts.bars(100 * pumps["status"].value_counts(normalize=True), "What the inspectors found", unit="%")

# %% [markdown]
# ## 1. Choose the question and the clues
#
# We ask a yes/no question: **does this pump need attention?** That means it is broken or needs repair.
#
# The clues must be things you know *before* visiting. The inspectors also wrote down whether the water point was dry and what the water tasted like. Those would help the model a lot, but you only learn them **by going there**. Using them would be cheating. This mistake is called **data leakage**, and it is one of the most common in machine learning.

# %%
needs_attention = pumps["status"] != "functional"

numbers = ["longitude", "latitude", "gps_height", "population", "age", "amount_tsh"]
categories = ["basin", "region", "extraction_type_class", "management", "payment_type",
              "source_type", "waterpoint_type", "permit"]
clues = pumps[numbers + categories].copy()
clues[categories] = clues[categories].astype("string").fillna("not recorded").astype("category")

# %% [markdown]
# ## 2. Hide some pumps, then train on the rest
#
# We keep 25% of the pumps aside. The model never sees them during training, so they show how it does on pumps it doesn't know.
#
# **Gradient boosted trees** build hundreds of small decision trees, one after another. Each new tree focuses on what the earlier ones got wrong. It is often the best first choice for tables like this one.

# %%
train_x, test_x, train_y, test_y = train_test_split(
    clues, needs_attention, test_size=0.25, random_state=0, stratify=needs_attention)

model = HistGradientBoostingClassifier(
    max_iter=400, learning_rate=0.1, max_leaf_nodes=63, categorical_features="from_dtype", random_state=0)
model.fit(train_x, train_y)
guess = model.predict(test_x)

most_common = max(test_y.mean(), 1 - test_y.mean())
report("Pumps judged correctly", 100 * accuracy_score(test_y, guess),
       100 * most_common, "always say 'working'", unit="%")

# %% [markdown]
# ## 3. Look at the mistakes
#
# One accuracy number hides which mistakes are made. This table (a **confusion matrix**) shows them. Rows are the truth, columns are what the model said.

# %%
table = pd.DataFrame(confusion_matrix(test_y, guess),
                     index=["really working", "really needs attention"],
                     columns=["said working", "said attention"])
charts.heat(table, "Right and wrong answers on hidden pumps")
found = table.iloc[1, 1] / table.iloc[1].sum()
correct_alarms = table.iloc[1, 1] / table["said attention"].sum()
print(f"Of the pumps that need attention, the model finds {found:.0%}. This is called recall.")
print(f"When it raises an alarm, it is right {correct_alarms:.0%} of the time. This is called precision.")

# %% [markdown]
# ## 4. What does the model look at?
#
# We shuffle one clue at a time and see how much accuracy drops. A big drop means the model relies on that clue.

# %%
sample = test_x.sample(4000, random_state=0)
importance = permutation_importance(model, sample, test_y.loc[sample.index], n_repeats=3, random_state=0)
drop = pd.Series(100 * importance.importances_mean, index=clues.columns).nlargest(8)
charts.bars(drop, "Accuracy lost when a clue is scrambled (percentage points)", decimals=1)

# %% [markdown]
# ## What we learned
#
# The model is right about 78% of the time, against 54% for always saying "working". It finds about 7 in 10 of the pumps that need attention. The type of water point, its age and how people pay for the water tell it the most.
#
# **Be careful with one thing.** We hid random pumps, so many hidden ones have a neighbour in the training data. In a district the model has never seen, expect a lower score. The ranking lesson on pumps tests exactly that.
#
# ## Try it
# 1. A missed broken pump may be worse than a wasted trip. Use `model.predict_proba(test_x)[:, 1] > 0.3` instead of `predict`. What happens to recall and precision?
# 2. Add `"quantity"` to `categories`. The score jumps. Explain to a friend why you can't use it.
# 3. Remove `longitude` and `latitude` from `numbers`. How much accuracy do you lose, and why?
# 4. Predict all three states by using `pumps["status"]` as the answer.
