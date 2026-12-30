# %% [markdown]
# # Which machines should the engineer inspect first?
#
# **Type:** ranking · **Industry:** mining · **Model:** pairwise ranking (RankNet)
#
# Every shift, an engineer gets a list of 50 machines and has time for only 5. In the other two ranking lessons we predicted a chance for each item and sorted by it. Here the network learns the **order itself**, by comparing machines two at a time.
#
# **This data is published but synthetic:** a practice set modelled on a real milling machine (AI4I 2020). The "shifts" are our own random groups of 50.

# %%
import numpy as np
import pandas as pd
import torch
from torch import nn

from ml_tz import charts, data, report

torch.manual_seed(0)
rng = np.random.default_rng(0)
machines = data.machines()
sensors = machines[data.MACHINE_SENSORS].copy()
sensors["grade"] = machines["grade"].map({"L": 0, "M": 1, "H": 2})
order = rng.permutation(len(machines))
learn, test = order[:6000], order[6000:]
middle, spread = sensors.iloc[learn].mean(), sensors.iloc[learn].std()
x = torch.tensor(((sensors - middle) / spread).to_numpy(), dtype=torch.float32)
failed = torch.tensor(machines["failed"].to_numpy())
print(f"{int(failed.sum())} of {len(machines):,} machines failed ({float(failed.float().mean()):.1%})")

# %% [markdown]
# ## 1. How pairwise ranking works
#
# Take one machine that failed and one that didn't. The network gives each a score. If the failed one doesn't score clearly higher, we adjust the network.
#
# That is all. We never say what the score **should** be, only which of two should be higher. Search engines were trained this way for years.
#
# It also solves a problem: failures are rare (3 in 100), but every **pair** contains exactly one failure, so the learning is balanced.

# %%
network = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
optimiser = torch.optim.Adam(network.parameters(), lr=0.003, weight_decay=1e-4)
learn = torch.tensor(learn)
bad, good = learn[failed[learn]], learn[~failed[learn]]
history = []
for step in range(1500):
    a, b = bad[torch.randint(len(bad), (256,))], good[torch.randint(len(good), (256,))]
    difference = network(x[a]) - network(x[b])
    loss = nn.functional.softplus(-difference).mean()  # small when a scores well above b
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()
    history.append((difference > 0).float().mean().item() * 100)
charts.lines({"right": pd.Series(history).rolling(50).mean().dropna()}, "Pairs in the right order while learning", x="step", y="%")

# %% [markdown]
# ## 2. Score whole lists with NDCG
#
# **NDCG** is the usual measure for rankings, from search engines to video apps. A failed machine at place 1 earns full points, at place 2 fewer, at place 5 fewer still. The total is divided by the best possible total, so a perfect list scores 1.
#
# The opponent sorts by tool wear: the most worn first.

# %%
with torch.no_grad():
    score = network(x).squeeze(1).numpy()
failed = failed.numpy()
shifts = [rng.choice(test, 50, replace=False) for _ in range(600)]
shifts = [s for s in shifts if failed[s].any()]  # a shift with no failures can't be scored
discount = 1 / np.log2(np.arange(2, 7))


def ndcg(values, k=5):
    results = []
    for shift in shifts:
        top = shift[np.argsort(-values[shift], kind="stable")[:k]]
        best = discount[: min(k, failed[shift].sum())].sum()
        results.append((failed[top] * discount).sum() / best)
    return float(np.mean(results))


wear = sensors["tool_wear_min"].to_numpy()
report("NDCG for the first 5 places", ndcg(score), ndcg(wear), "most worn first")

# %%
def place_of_first_failure(values):
    return [1 + np.flatnonzero(failed[s[np.argsort(-values[s], kind="stable")]])[0] for s in shifts]


ours, worn = place_of_first_failure(score), place_of_first_failure(wear)
places = range(1, 11)
charts.lines({"our ranking": pd.Series([100 * np.mean(np.array(ours) <= p) for p in places], index=places),
              "most worn first": pd.Series([100 * np.mean(np.array(worn) <= p) for p in places], index=places)},
             "Shifts where a failing machine was already found", x="machines inspected", y="% of shifts", zero=True)

# %% [markdown]
# ## What we learned
#
# The network's lists are far better than sorting by wear (NDCG about 0.81 against 0.33). In about three quarters of the shifts, the **first** machine on the list is one that is failing.
#
# This data was generated with fixed rules for failure, so it is easier than a real mine. Expect the method to carry over, but not the score.
#
# ## Try it
# 1. Compare with the classification way: train a `HistGradientBoostingClassifier` and sort by its probability. Which list is better?
# 2. Add the engineer's columns from the anomaly lesson (`power_kw`, `heat_gap`, `strain`). Does the ranking improve?
# 3. Some machines cost more when they stop. How would you put that into the order?
