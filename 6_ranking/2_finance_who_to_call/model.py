# %% [markdown]
# # Which customers should the bank call first?
#
# **Type:** ranking · **Industry:** finance · **Model:** gradient boosted trees, judged by gain
#
# A bank offers a savings product by phone. Most people say no, and every call costs time and annoys someone. With staff for only a limited number of calls, **who should be at the top of the list?**
#
# **The data is real, but not from Tanzania:** 41,188 calls by a Portuguese bank, 2008 to 2010.

# %%
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

from ml_tz import charts, data, report

calls = data.bank_calls()
print(f"{len(calls):,} calls, and {calls['said_yes'].mean():.1%} of the people said yes")

# %% [markdown]
# ## 1. Remove the clue that cheats
#
# The original data has a column with the **length of the call**. Long calls often end in a yes, so models that use it get wonderful scores. But you only know the length **after** the call. It can't help you choose whom to call. Our loader has already removed it.
#
# We also leave out the numbers about the whole economy (interest rates and so on). They tell you *when* to call, not *whom*.

# %%
economy = ["emp_var_rate", "cons_price_idx", "cons_conf_idx", "euribor3m", "nr_employed"]
when = ["month", "day_of_week"]
clues = calls.drop(columns=["said_yes", *economy, *when])
clues["called before"] = calls["pdays"] < 999
words = clues.select_dtypes(exclude=["number", "bool"]).columns
clues[words] = clues[words].astype("category")
train_x, test_x, train_y, test_y = train_test_split(clues, calls["said_yes"], test_size=0.3, random_state=0,
                                                    stratify=calls["said_yes"])
model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.04, min_samples_leaf=50, categorical_features="from_dtype",
                                       random_state=0).fit(train_x, train_y)
score = pd.Series(model.predict_proba(test_x)[:, 1], index=test_x.index)

# %% [markdown]
# ## 2. The gain chart
#
# Sort everyone by score and call from the top. After calling 20% of the list, how many of all the yeses do you already have?
#
# The opponent is a rule that a good sales manager might use: first the people who said yes to an earlier offer, then everyone else at random.

# %%
rng = np.random.default_rng(0)
manager = (calls.loc[test_x.index, "poutcome"] == "success") + rng.random(len(test_x)) * 0.01


def gain(order_by):
    order = np.argsort(-order_by.to_numpy())
    share = 100 * np.arange(1, len(order) + 1) / len(order)
    found = 100 * test_y.to_numpy()[order].cumsum() / test_y.sum()
    return pd.Series(np.interp(range(101), share, found), index=range(101))


ours, theirs = gain(score), gain(manager)
charts.lines({"our ranking": ours, "earlier buyers first": theirs, "random order": pd.Series(range(101), index=range(101))},
             "Yeses found, by share of the list called", x="% of the list called", y="% of all yeses", zero=True)
report("Yeses found by calling the top 20%", ours[20], theirs[20], "earlier buyers first", unit="%")

# %% [markdown]
# ## 3. Where should you stop calling?
#
# A ranking becomes a decision when you add money. Suppose a call costs 2,000 TZS and a yes is worth 15,000 TZS. These two numbers are only examples, so **put in your own**.

# %%
COST, VALUE = 2_000, 15_000
order = np.argsort(-score.to_numpy())
yes = test_y.to_numpy()[order].cumsum()
called = np.arange(1, len(order) + 1)
profit = (yes * VALUE - called * COST) / 1e6
share = 100 * called / len(called)
charts.lines({"profit": pd.Series(np.interp(range(101), share, profit), index=range(101))},
             "Profit in million TZS, by share of the list called", x="% of the list called", y="million TZS")
print(f"Best: call the top {share[profit.argmax()]:.0f}% and earn {profit.max():.1f} million TZS. "
      f"Calling everyone gives {profit[-1]:.1f} million")

# %% [markdown]
# ## What we learned
#
# Calling the top 20% of our list finds about 48% of all the people who would say yes. The manager's rule finds about 33%. With our example costs it pays to call roughly the top quarter, while calling everyone would **lose** money.
#
# The same recipe works for anything with limited capacity: visits, inspections, discounts, reminders.
#
# ## Try it
# 1. Change `COST` and `VALUE`. When does it pay to call everyone?
# 2. Put the economy columns back. The ranking looks better. Would it help you choose between two people **today**?
# 3. Calling only the "best" customers means others never hear about the product. When would that be unfair?
