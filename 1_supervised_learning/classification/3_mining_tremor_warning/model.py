# %% [markdown]
# # Will the next shift underground be dangerous?
#
# **Type:** classification · **Industry:** mining · **Model:** random forest
#
# Digging deep puts rock under stress, and it can suddenly break. Mines listen for small tremors to warn of large ones. Here we use one shift's readings to predict whether the **next** 8-hour shift will have a strong tremor.
#
# **The data is real, but not from Tanzania.** It comes from a coal mine in Poland. Tanzanian mines don't publish readings like these. A real system would have to be trained on the mine's own data.

# %%
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from ml_tz import charts, data, report

shifts = data.seismic()
print(f"{len(shifts):,} shifts, and {shifts['danger'].sum()} were followed by a strong tremor "
      f"({shifts['danger'].mean():.1%})")

# %% [markdown]
# ## 1. The clues
#
# - `genergy`, `gpuls`: how much noise and how many pulses the rock made
# - `gdenergy`, `gdpuls`: how that differs from the shifts before
# - `nbumps`, `energy`, `maxenergy`: tremors already recorded in this shift
# - `seismic`, `ghazard`, `seismoacoustic`: the mine's own danger ratings, from a (low) upwards
#
# Energy readings range from hundreds to millions, so we use their logarithm.

# %%
clues = shifts.drop(columns="danger").copy()
for rating in ["seismic", "seismoacoustic", "ghazard"]:
    clues[rating] = clues[rating].map({"a": 0, "b": 1, "c": 2, "d": 3})
clues["shift"] = (clues["shift"] == "W").astype(int)  # 1 = a coal-cutting shift
for reading in ["genergy", "gpuls", "energy", "maxenergy"]:
    clues[reading] = np.log1p(clues[reading])
danger = shifts["danger"]

# %% [markdown]
# ## 2. Test on every shift with cross-validation
#
# There are only 170 dangerous shifts. If we hide 25% once, the score depends too much on luck. **Cross-validation** cuts the data into 5 parts and takes turns: train on 4 parts, test on the fifth. Every shift gets tested exactly once, by a model that never saw it.
#
# A **random forest** asks many different decision trees and averages their votes.
#
# We score with **AUC**: take one dangerous and one safe shift at random. How often does the model give the dangerous one the higher risk? 0.5 is guessing and 1.0 is perfect.

# %%
model = RandomForestClassifier(n_estimators=500, min_samples_leaf=10, class_weight="balanced_subsample",
                               random_state=0, n_jobs=-1)
folds = StratifiedKFold(5, shuffle=True, random_state=0)
risk = cross_val_predict(model, clues, danger, cv=folds, method="predict_proba")[:, 1]

mine_rating = clues[["seismic", "seismoacoustic", "ghazard"]].sum(axis=1)
report("AUC", roc_auc_score(danger, risk), roc_auc_score(danger, mine_rating), "the mine's own ratings")

# %% [markdown]
# ## 3. What would this mean for the mine?
#
# A warning costs time, because work stops or slows. So ask: **if we are willing to warn on a certain share of shifts, how many dangerous ones do we catch?**

# %%
order = np.argsort(-risk)
caught = 100 * danger.to_numpy()[order].cumsum() / danger.sum()
warned = 100 * np.arange(1, len(danger) + 1) / len(danger)
charts.lines({"with the model": pd.Series(caught, index=warned),
              "warning at random": pd.Series(warned, index=warned)},
             "Dangerous shifts caught, by share of shifts warned",
             x="% of shifts with a warning", y="% caught", zero=True)
for share in (10, 20, 30):
    print(f"Warn on {share}% of shifts: catch {caught[int(len(danger) * share / 100) - 1]:.0f}% of the dangerous ones")

# %% [markdown]
# ## What we learned
#
# The model ranks danger much better than the mine's own ratings (AUC about 0.77 against 0.56). Warning on 20% of shifts would catch more than half of the dangerous ones. But it also **misses** many. A model like this can support safety staff. It must never replace them, and a quiet reading is not proof that it is safe.
#
# ## Try it
# 1. Change `min_samples_leaf` to 1. The trees now memorise more. Does the score go up or down?
# 2. Train with only `nbumps`, `genergy` and `gpuls`. How much do the other clues add?
# 3. The rows may be in time order. Train on the first 70% and test on the last 30%. Is the score still as good? That is closer to real use.
