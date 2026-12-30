# %% [markdown]
# # How much will a visitor spend in Tanzania?
#
# **Type:** regression (predict a number) · **Industry:** tourism · **Model:** gradient boosted trees
#
# Tour companies and hotels plan better if they can estimate a group's budget from a few facts about the trip.
#
# **The data is real.** It is a survey of 4,809 visiting groups by the National Bureau of Statistics. Spending is in Tanzanian shillings (TZS).

# %%
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from ml_tz import charts, data, report

visits = data.tourism()
spent = visits["total_cost"]
middle = spent.groupby(visits["main_activity"]).median() / 1e6
charts.bars(middle, "Middle (median) spending by main activity, in million TZS", decimals=1)

# %% [markdown]
# ## 1. Watch out for a few big spenders
#
# Half of the groups spend less than about 3.4 million TZS, but a few spend close to 100 million. The average is pulled up by those few. That affects two choices:
#
# - Our simple guess is the **median** (the middle group), not the average.
# - We train the model on **absolute error**, so a few huge bills don't dominate.

# %%
print(f"median {spent.median() / 1e6:.1f} million TZS, average {spent.mean() / 1e6:.1f} million TZS")
clues = visits.drop(columns=["total_cost", "most_impressing", "payment_mode"]).copy()  # known only after the trip
clues["country"] = clues["country"].where(clues["country"].map(clues["country"].value_counts()) >= 20, "OTHER")
words = clues.select_dtypes(exclude=["number", "bool"]).columns
clues[words] = clues[words].astype("category")

# %% [markdown]
# ## 2. Train and test
#
# This is the same tree method as in the water pump lesson. The only change is that each tree ends in a **number** instead of a category.

# %%
train_x, test_x, train_y, test_y = train_test_split(clues, spent, test_size=0.25, random_state=0)
model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=0.05,
                                      min_samples_leaf=20, categorical_features="from_dtype", random_state=0)
model.fit(train_x, train_y)
guess = model.predict(test_x).clip(0)

report("Average mistake", mean_absolute_error(test_y, guess) / 1e6,
       mean_absolute_error(test_y, np.full(len(test_y), train_y.median())) / 1e6,
       "always guess the median", better="lower", unit="million TZS")

# %% [markdown]
# ## 3. Guess against truth
#
# Each dot is one hidden group. Dots on the dashed line are perfect guesses. The axes jump by 10 times at each step (a **log scale**), so small and large budgets both fit.

# %%
charts.dots(test_y, guess, "Predicted against real spending (TZS)", "really spent", "model's guess", log=True, line=True)

# %% [markdown]
# ## 4. Where is it wrong?

# %%
size = pd.qcut(test_y, 4, labels=["lowest quarter", "second", "third", "highest quarter"])
mistake = (pd.Series(guess, index=test_y.index) - test_y) / 1e6
charts.heat(pd.DataFrame({"average mistake": mistake.abs().groupby(size, observed=True).mean(),
                          "too high (+) or too low (-)": mistake.groupby(size, observed=True).mean()}),
            "Mistakes in million TZS, by real spending", decimals=1, diverging=True)

# %% [markdown]
# ## What we learned
#
# The model cuts the average mistake by about 30% compared with the best single guess. Look at the table, though: it guesses too high for the lowest spenders and far too low for the highest. That is normal. Models pull extreme cases towards the middle, because extremes are hard to see coming.
#
# **A warning about the labels:** some activities look swapped in the published file. "Mountain climbing" visitors mostly came for conferences, and "hunting" visitors spent the least, although hunting is normally expensive. Don't read much into the first chart.
#
# ## Try it
# 1. Change `loss="absolute_error"` to `"squared_error"`. Which groups does it now guess better, and which worse?
# 2. Which clue matters most? Copy the `permutation_importance` step from the water pump lesson.
# 3. Predict spending per person per night instead. Is that easier or harder?
