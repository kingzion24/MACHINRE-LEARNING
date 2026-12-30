# %% [markdown]
# # Which crops suit this soil?
#
# **Type:** recommendation · **Industry:** agriculture · **Model:** nearest neighbours on content
#
# The shop lesson used what *other customers* did. Here we recommend from the **properties** of the thing itself: soil and weather. This is called **content-based** recommendation. It has no cold start problem, because a new field can be measured on day one.
#
# **Read this about the data.** It is a popular practice set made in India: 2,200 rows for 22 crops, partly built by a computer from guideline values. It is unusually clean. Real fields are far messier, so don't give farmers advice with this model. For Tanzania you would need local trials, for example from TARI.

# %%
import numpy as np
import pandas as pd
from sklearn.metrics import top_k_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml_tz import charts, data, report

fields = data.crop_needs()
likes = fields.groupby("crop")[data.SOIL].mean()
relative = (likes - likes.mean()) / likes.std()
charts.heat(relative.loc[["rice", "maize", "coffee", "cotton", "banana", "mango", "grapes", "chickpea"]],
            "What each crop likes, compared with the average crop", decimals=1, diverging=True)

# %% [markdown]
# ## 1. How it works
#
# Take a new field. Find the 25 most similar fields in our records. See which crops did well there, and recommend the most common ones.
#
# "Similar" needs a common scale. Rainfall runs from 20 to 300 and acidity (pH) only from 3.5 to 10, so we standardise first.
#
# We give **three** suggestions instead of one. A farmer knows things that the model doesn't: the price, the seed at hand, what the family eats.

# %%
train_x, test_x, train_y, test_y = train_test_split(fields[data.SOIL], fields["crop"], test_size=0.25, random_state=0,
                                                    stratify=fields["crop"])
model = make_pipeline(StandardScaler(), KNeighborsClassifier(25, weights="distance")).fit(train_x, train_y)
chance = model.predict_proba(test_x)
report("Right crop among 3 suggestions", 100 * top_k_accuracy_score(test_y, chance, k=3), 100 * 3 / 22,
       "3 random crops", unit="%")

# %% [markdown]
# **This score is too good to be true**, and you should be suspicious of any score like it. The rows for each crop were built around fixed ideal values, so they hardly overlap.
#
# ## 2. Make the test harder
#
# A real soil test isn't exact, and a farmer may only have a cheap kit. Let's add measuring errors to the test fields, and see how fast it breaks.

# %%
rng = np.random.default_rng(0)
errors = [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
right = {k: [] for k in (1, 3)}
for error in errors:
    noisy = test_x + rng.normal(0, 1, test_x.shape) * error * train_x.std().to_numpy()
    for k in right:
        right[k].append(100 * top_k_accuracy_score(test_y, model.predict_proba(noisy), k=k))
charts.lines({"right crop among 3": pd.Series(right[3], index=errors), "right crop first": pd.Series(right[1], index=errors)},
             "How measuring errors hurt the advice", x="size of the measuring error (1 = as big as the differences between fields)",
             y="% right", zero=True)

# %% [markdown]
# ## 3. Ask about a field

# %%
def suggest(top=3, **soil):
    field = pd.DataFrame([soil])[data.SOIL]
    chances = pd.Series(model.predict_proba(field)[0], index=model.classes_).nlargest(top)
    return ", ".join(f"{crop} ({share:.0%})" for crop, share in chances.items())


print("Warm, wet field: ", suggest(nitrogen=80, phosphorus=45, potassium=40, temperature=24, humidity=82, ph=6.4, rainfall=220))
print("Warm, dry field: ", suggest(nitrogen=30, phosphorus=55, potassium=22, temperature=28, humidity=50, ph=6.8, rainfall=60))

# %% [markdown]
# ## What we learned
#
# The perfect score came from the clean data, not from a brilliant model. With realistic measuring errors the first suggestion soon goes wrong, while a list of three holds up much longer. **Offering a few good options is often wiser than pretending to know the one right answer.**
#
# ## Try it
# 1. Remove `rainfall` from `data.SOIL`. Which crops get mixed up?
# 2. Rank the three suggestions by money: multiply each chance by a price per kg from the crop price lesson.
# 3. What would you need to collect to build this properly for one region of Tanzania?
