# %% [markdown]
# # Spot strange mobile money transfers
#
# **Type:** anomaly detection (find the odd ones out) · **Industry:** finance · **Model:** isolation forest
#
# Fraud is rare and keeps changing, so there is often no good list of past fraud to learn from. Instead we can ask: **which transfers don't look like the others?**
#
# **This data is SIMULATED.** Real fraud records are private. We made up 20,000 transfers, and 1% of them follow a known pattern: late at night, to a new contact, taking most of the balance. Honest customers sometimes do these things too. The lesson is the method. The scores say nothing about real fraud.

# %%
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

from ml_tz import charts, data, report

transfers = data.mobile_money()
print(transfers.head().round(2).to_string())
print(f"\n{transfers['fraud'].sum()} of {len(transfers):,} transfers are fraud. The model is NOT told which.")

# %% [markdown]
# ## 1. Hours go in a circle
#
# 23:00 and 01:00 are close, but the numbers 23 and 1 are far apart. So we place the hour on a clock face, with two numbers.

# %%
clock = 2 * np.pi * transfers["hour"] / 24
clues = pd.DataFrame({
    "amount": np.log1p(transfers["amount"]),
    "share of balance": transfers["share_of_balance"],
    "clock x": np.sin(clock), "clock y": np.cos(clock),
    "new contact": transfers["new_contact"].astype(int),
    "already sent today": transfers["already_sent_today"],
})

# %% [markdown]
# ## 2. How an isolation forest works
#
# Imagine cutting the data at random places, again and again, until one transfer stands alone. A normal transfer sits in a crowd, so it takes many cuts. A strange one is alone after just a few.
#
# The forest does this with hundreds of random trees. **Few cuts means strange.**

# %%
forest = IsolationForest(n_estimators=300, random_state=0).fit(clues)
strangeness = -forest.score_samples(clues)
fraud = transfers["fraud"]
report("Average precision", average_precision_score(fraud, strangeness),
       average_precision_score(fraud, transfers["amount"]), "flag the biggest amounts")

# %% [markdown]
# ## 3. What would the fraud team see?
#
# A team can only check so many transfers a day. If they check the strangest ones first, how many frauds do they find?

# %%
def found_when_checking(score):
    order = np.argsort(-np.asarray(score))
    return pd.Series(100 * fraud.to_numpy()[order].cumsum()[:2000] / fraud.sum(), index=range(1, 2001))


charts.lines({"strangest first": found_when_checking(strangeness),
              "biggest amount first": found_when_checking(transfers["amount"])},
             "Fraud found, by number of transfers checked", x="transfers checked", y="% of fraud found", zero=True)

# %%
top = transfers.assign(strangeness=strangeness).nlargest(200, "strangeness")
print(f"Of the 200 strangest transfers, {top['fraud'].sum()} are fraud and {(~top['fraud']).sum()} are false alarms")
compare = pd.DataFrame({"fraud found": top[top["fraud"]].mean(), "false alarms": top[~top["fraud"]].mean(),
                        "everyone": transfers.mean()}).loc[["share_of_balance", "new_contact", "already_sent_today"]]
charts.heat(compare, "Why were they flagged? Averages in each group", decimals=2)

# %% [markdown]
# ## What we learned
#
# Without being told what fraud is, the forest put most of it at the top of the list. Flagging the biggest amounts was almost useless, because honest people also send large sums. What gives fraud away is a **combination** of things that are each quite normal.
#
# Remember that we invented this data, and the fraud in it stands out. Real fraudsters try to look normal, so real scores will be lower.
#
# ## Try it
# 1. Remove the two clock columns. How many frauds are lost?
# 2. If you **do** have labelled fraud, use classification instead. Train a `HistGradientBoostingClassifier` on half the data and compare.
# 3. A false alarm blocks an honest customer's money. How would you check a flagged transfer without blocking it?
