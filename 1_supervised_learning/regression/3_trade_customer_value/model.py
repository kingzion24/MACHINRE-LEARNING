# %% [markdown]
# # How much will each customer spend in the next 3 months?
#
# **Type:** regression · **Industry:** trade · **Model:** linear regression
#
# If a shop knows which customers will bring in the most money soon, it can look after them first. This is called **customer lifetime value**.
#
# **The data is real, but not from Tanzania.** It is one year of orders from a British online gift shop, many of whose customers are small shops that buy in bulk. Any business that keeps sales records per customer can do the same.

# %%
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, QuantileRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml_tz import charts, data, report

orders = data.shop_orders()
print(f"{orders['order'].nunique():,} orders by {orders['customer'].nunique():,} customers, "
      f"{orders['time'].min():%d %b %Y} to {orders['time'].max():%d %b %Y}")

# %% [markdown]
# ## 1. Make a question with an answer
#
# The data doesn't contain a column called "future spending". We make one by standing at a date in the past:
#
# - **clues:** everything the customer did *before* that date
# - **answer:** what the customer spent in the 90 days *after* it
#
# Turning raw records into useful columns is called **feature engineering**. It often helps more than a cleverer model.

# %%
today = orders["time"].max().normalize() - pd.Timedelta(days=90)
before, after = orders[orders["time"] < today], orders[orders["time"] >= today]


def spent_in_last(days):
    recent = before[before["time"] >= today - pd.Timedelta(days=days)]
    return recent.groupby("customer")["spent"].sum()


by_customer = before.groupby("customer")
clues = pd.DataFrame({
    "days since last order": (today - by_customer["time"].max()).dt.days,
    "days since first order": (today - by_customer["time"].min()).dt.days,
    "orders": by_customer["order"].nunique(),
    "different products": by_customer["product"].nunique(),
    "spent in total": by_customer["spent"].sum(),
})
clues["spent in last 30 days"] = spent_in_last(30)
clues["spent in last 90 days"] = spent_in_last(90)
clues = clues.fillna(0)
answer = after.groupby("customer")["spent"].sum().reindex(clues.index).fillna(0)
print(f"{len(clues):,} customers, and {(answer > 0).mean():.0%} bought again in the next 90 days")

# %% [markdown]
# ## 2. A straight-line model, trained on the right mistake
#
# **Linear regression** gives each clue a weight and adds them up. The usual version is trained on *squared* mistakes, so one giant customer counts more than hundreds of small ones.
#
# We want a small mistake for the **typical** customer. So we train on *absolute* mistakes instead. This is called **median regression**. Compare the two:
#
# We use 5-fold cross-validation, so every customer is predicted by a model that never saw them.

# %%
folds = KFold(5, shuffle=True, random_state=0)
usual = make_pipeline(StandardScaler(), LinearRegression())
model = make_pipeline(StandardScaler(), QuantileRegressor(quantile=0.5, alpha=0, solver="highs"))
usual_guess = cross_val_predict(usual, clues, answer, cv=folds).clip(0)
guess = cross_val_predict(model, clues, answer, cv=folds).clip(0)
real, last_90 = answer, clues["spent in last 90 days"]

print(f"trained on squared mistakes:  off by {mean_absolute_error(real, usual_guess):.0f} pounds")
print(f"trained on absolute mistakes: off by {mean_absolute_error(real, guess):.0f} pounds")
report("Average mistake per customer", mean_absolute_error(real, guess), mean_absolute_error(real, last_90),
       "same as the last 90 days", better="lower", unit="pounds")

# %% [markdown]
# ## 3. Is it useful for choosing customers?
#
# A shop rarely needs the exact amount. It needs to know **who to look after**. So we pick the top 20% of customers by predicted spending, and check how much of the real money they brought in.

# %%
def share_of_money(score, top=0.2):
    chosen = pd.Series(np.asarray(score), index=real.index).nlargest(int(len(real) * top)).index
    return 100 * real[chosen].sum() / real.sum()


charts.bars({"best possible choice": share_of_money(real), "the model": share_of_money(guess),
             "top spenders of the last 90 days": share_of_money(last_90), "20% chosen at random": 20.0},
            "Money brought in by the 20% of customers we choose", unit="%", highlight="the model")

# %%
model.fit(clues, answer)
weights = pd.Series(model[-1].coef_, index=clues.columns).sort_values()
charts.weights(weights, "What pushes the prediction up or down (pounds)")

# %% [markdown]
# ## What we learned
#
# Two lessons here. First, training on the kind of mistake you care about helped more than a fancier model would: 603 pounds off instead of 701. Second, the win over "same as the last 90 days" is small, and for picking the top 20% the two are almost equal. A shop without a data team could start with the simple rule today.
#
# Don't read the weights one by one. Clues such as "orders", "spent in total" and "spent in last 90 days" overlap, so the model splits the credit between them in odd ways.
#
# ## Try it
# 1. Change `quantile=0.5` to `0.8`. The model now guesses high on purpose. When would a shop want that?
# 2. Add a clue: the average number of days between a customer's orders.
# 3. Move `today` back another 60 days. Does the model still win? A good model should work at more than one date.
