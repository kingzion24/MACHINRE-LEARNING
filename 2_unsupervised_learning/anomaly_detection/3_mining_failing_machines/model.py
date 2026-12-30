# %% [markdown]
# # Notice when a machine stops behaving normally
#
# **Type:** anomaly detection · **Industry:** mining · **Model:** distance to the nearest neighbours
#
# When a crusher or pump breaks at a mine, everything behind it stops. A new machine has no history of failures to learn from. But we can learn what **normal** looks like, and raise a hand when something is different.
#
# **This data is published but synthetic.** It is a well-known practice set modelled on a real milling machine (AI4I 2020), not on mining equipment.

# %%
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from ml_tz import charts, data, report

machines = data.machines()
print(f"{len(machines):,} readings, {machines['failed'].sum()} during a failure")
print(machines[data.MACHINE_SENSORS].describe().loc[["mean", "min", "max"]].round(1).to_string())

# %% [markdown]
# ## 1. Add what an engineer would add
#
# Three numbers that engineers care about aren't in the table, but we can work them out:
# - **power** = turning force × speed
# - **heat gap** = how much hotter the process is than the air. A small gap means the machine can't cool down.
# - **strain** = turning force × how worn the tool is

# %%
sensors = machines[data.MACHINE_SENSORS].copy()
sensors["power_kw"] = sensors["torque_nm"] * sensors["speed_rpm"] * 2 * np.pi / 60 / 1000
sensors["heat_gap"] = sensors["process_temp"] - sensors["air_temp"]
sensors["strain"] = sensors["torque_nm"] * sensors["tool_wear_min"]

healthy = machines.index[~machines["failed"]]
learn = pd.Index(np.random.default_rng(0).choice(healthy, 6000, replace=False))
check = machines.index.difference(learn)
middle, spread = sensors.loc[learn].mean(), sensors.loc[learn].std()
scaled = (sensors - middle) / spread  # 0 = usual, 3 = very far from usual

# %% [markdown]
# ## 2. How it works
#
# We keep 6,000 healthy readings as our memory of "normal". For every new reading we find the **10 most similar healthy readings** and measure how far away they are.
#
# - Close: we have seen this many times before. Fine.
# - Far: we have never seen anything like it. **Raise the alarm.**
#
# The model is never shown a failure.

# %%
memory = NearestNeighbors(n_neighbors=10).fit(scaled.loc[learn])
distance, _ = memory.kneighbors(scaled.loc[check])
alarm = pd.Series(distance.mean(axis=1), index=check)
failed = machines.loc[check, "failed"]

# %% [markdown]
# ## 3. Test on readings it has never seen
#
# The opponent is the best **single** sensor: raise the alarm when that one is far from its usual value.

# %%
one_sensor = {name: roc_auc_score(failed, scaled.loc[check, name].abs()) for name in sensors}
best = max(one_sensor, key=one_sensor.get)
report("AUC", roc_auc_score(failed, alarm), one_sensor[best], f"best single sensor ({best})")

# %%
levels = np.linspace(0, 100, 101)
order = np.argsort(-alarm.to_numpy())
caught = 100 * failed.to_numpy()[order].cumsum() / failed.sum()
share = 100 * np.arange(1, len(order) + 1) / len(order)
charts.lines({"most unusual first": pd.Series(np.interp(levels, share, caught), index=levels),
              "checking at random": pd.Series(levels, index=levels)},
             "Failures caught, by share of readings inspected", x="% of readings inspected", y="% of failures caught",
             zero=True)

# %% [markdown]
# ## 4. Explain an alarm
#
# An engineer won't trust an alarm without a reason. So we show which sensors are far from normal in the most alarming readings.

# %%
strangest = alarm.nlargest(6).index
view = scaled.loc[strangest].set_axis([f"reading {i}" + (" (failed)" if machines.loc[i, "failed"] else "") for i in strangest])
charts.heat(view, "How far each sensor is from normal (0 = usual)", decimals=1, diverging=True)

# %% [markdown]
# ## What we learned
#
# Without ever seeing a failure, the method catches most of them early in the list (AUC about 0.88), and beats the best single sensor. The table shows why the top ones were flagged: very high speed with almost no turning force.
#
# We also tried a small neural network (an autoencoder) for this lesson. It did **worse**, at about 0.64. A more complicated model isn't automatically a better one.
#
# ## Try it
# 1. Drop the three worked-out columns (`power_kw`, `heat_gap`, `strain`). How much did the engineering knowledge help?
# 2. Change `n_neighbors` to 1 and to 200. What changes?
# 3. Use an `IsolationForest` instead, as in the mobile money lesson. Which one is better here?
