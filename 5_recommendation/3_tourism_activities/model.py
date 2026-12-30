# %% [markdown]
# # What should we suggest to this visitor?
#
# **Type:** recommendation · **Industry:** tourism · **Model:** learned from similar visitors (naive Bayes)
#
# A visitor fills in a short form: country, age, who they travel with and why. A tour company wants to suggest the activities they are most likely to enjoy, **before** they have done anything.
#
# **The data is real:** the tourism survey of 4,809 groups. We know the *main* activity of each one.

# %%
import numpy as np
import pandas as pd
from sklearn.metrics import top_k_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import OrdinalEncoder

from ml_tz import charts, data, report

visits = data.tourism()
visits["main_activity"] = visits["main_activity"].replace("Business", "Conference tourism")
common = visits["main_activity"].value_counts()
visits = visits[visits["main_activity"].isin(common.index[common >= 100])]
charts.bars(100 * visits["main_activity"].value_counts(normalize=True), "Main activity of the visitors", unit="%")

# %% [markdown]
# ## 1. Use only what you know in advance
#
# It is tempting to use everything in the survey, such as nights spent and money paid. But you don't know those when the visitor fills in the form. Using them would give a great score and a useless product. This mistake is called **data leakage**.

# %%
form = ["country", "age_group", "travel_with", "purpose", "first_trip_tz", "info_source"]
clues = visits[form].copy()
sizes = clues["country"].value_counts()
clues["country"] = clues["country"].where(clues["country"].map(sizes) >= 30, "OTHER")
activity = visits["main_activity"]
train_x, test_x, train_y, test_y = train_test_split(clues, activity, test_size=0.3, random_state=0, stratify=activity)

# %% [markdown]
# ## 2. How naive Bayes works
#
# 1. Start with how popular each activity is.
# 2. For every answer on the form, ask: how much more common is this answer among people who chose activity X?
# 3. Multiply it all together.
#
# It is called "naive" because it treats every answer as independent, which isn't quite true. It still works well with little data, and learns in a moment.

# %%
encoder = OrdinalEncoder().fit(clues)  # only gives every answer a number
model = CategoricalNB(alpha=1.0, min_categories=[len(c) for c in encoder.categories_])
model.fit(encoder.transform(train_x), train_y)
chance = model.predict_proba(encoder.transform(test_x))

popular = train_y.value_counts().index
hits = pd.DataFrame({
    "recommender": [100 * top_k_accuracy_score(test_y, chance, k=k) for k in (1, 2, 3)],
    "most popular": [100 * test_y.isin(popular[:k]).mean() for k in (1, 2, 3)],
}, index=["1 suggestion", "2 suggestions", "3 suggestions"])
charts.heat(hits.T, "Visitors whose real activity was among our suggestions (%)", decimals=1)
report("Real activity among 2 suggestions", hits.iloc[1, 0], hits.iloc[1, 1], "2 most popular activities", unit="%")

# %% [markdown]
# ## 3. The average hides the point
#
# Most visitors come for wildlife, so always saying "safari" is right quite often. A recommender earns its place with the people who want something **else**.

# %%
top_two = pd.Series([set(model.classes_[row]) for row in np.argsort(-chance, axis=1)[:, :2]], index=test_y.index)
found = pd.Series([real in two for real, two in zip(test_y, top_two)], index=test_y.index)
by_activity = pd.DataFrame({"recommender": 100 * found.groupby(test_y).mean(),
                            "most popular": 100 * test_y.isin(popular[:2]).groupby(test_y).mean()})
charts.heat(by_activity.loc[popular], "Found with 2 suggestions, by what the visitor really wanted (%)")

# %%
def suggest(top=3, **answers):
    one = encoder.transform(pd.DataFrame([answers])[form])
    return ", ".join(pd.Series(model.predict_proba(one)[0], index=model.classes_).nlargest(top).index)


base = {"travel_with": "Spouse", "first_trip_tz": "Yes", "info_source": "Friends, relatives"}
print("Italian couple on holiday: ", suggest(country="ITALY", age_group="25-44", purpose="Leisure and Holidays", **base))
print("Kenyan on business:        ", suggest(country="KENYA", age_group="25-44", purpose="Business", **{**base, "travel_with": "Alone"}))

# %% [markdown]
# ## What we learned
#
# With 2 suggestions, the recommender includes the real activity for about 77% of visitors, against 69% for always suggesting wildlife and beach. It gives up a little on the popular activities, and wins a lot for people who want something else.
#
# **Now look again at the Kenyan on business.** Hunting and mountain climbing? In this file, 74% of the "mountain climbing" visitors came for meetings and conferences, so some labels were almost certainly swapped before publication. The model can't know that. It copied the mistake faithfully. Always check whether the results make sense to someone who knows the field.
#
# ## Try it
# 1. Add `nights` and `total_cost` to the form. The score jumps. Why must you not celebrate?
# 2. Which question on the form helps most? Remove them one by one.
# 3. If you always suggest what similar people chose, nobody ever discovers anything new. How could you add a little surprise? (Look at the room price lesson.)
