# %% [markdown]
# # Which travel services are bought together?
#
# **Type:** association rules · **Industry:** tourism · **Model:** Apriori
#
# A tour package can include transport, food, a guide, insurance and more. Which services go together, and which are missing where you would expect them? That is where there may be something to sell.
#
# **The data is real:** the tourism survey of 4,809 groups visiting Tanzania.
#
# If support, confidence and lift are new to you, start with the lesson in `1_trade_basket`.

# %%
import numpy as np
import pandas as pd

from ml_tz import charts, data, report
from ml_tz.rules import find_rules

visits = data.tourism()
packaged = visits[visits["tour_arrangement"] == "Package Tour"]
services = packaged[data.PACKAGE]
print(f"{len(packaged):,} of {len(visits):,} groups came on a package")
charts.bars(100 * services.mean(), "Share of packages that include each service", unit="%")

# %% [markdown]
# ## 1. Only look inside packages
#
# This choice matters. Groups who travelled independently have **no** packaged services at all. If we left them in, every service would seem linked to every other, only because packages exist. Always ask who should be in the table.
#
# ## 2. Find the rules

# %%
rules = find_rules(services, min_support=0.1, min_confidence=0.3)
print(rules.head(10).round(2).to_string(index=False))

# %%
lift = pd.DataFrame(index=data.PACKAGE, columns=data.PACKAGE, dtype=float)
for a in data.PACKAGE:
    for b in data.PACKAGE:
        if a != b:
            lift.loc[a, b] = services.loc[services[a], b].mean() / services[b].mean()
charts.heat(lift, "Lift for every pair of services (1.0 = no link)", decimals=2)

# %% [markdown]
# ## 3. Check the strongest rule on groups it wasn't made from

# %%
rng = np.random.default_rng(0)
half = rng.random(len(services)) < 0.5
first, second = services[half], services[~half]
best = find_rules(first, min_support=0.1, min_confidence=0.3).iloc[0]
a, b = best["if"], best["then"]
print(f"Strongest rule in the first half: if {a}, then {b}")
report("Has B, when it has A (other half)", 100 * second.loc[second[a], b].mean(), 100 * second[b].mean(),
       "any package", unit="%")

# %% [markdown]
# ## 4. Turn a rule into an offer
#
# People who have most of a typical bundle but lack one piece are natural customers for that piece.

# %%
missing = {}
for service in data.PACKAGE:
    others = [s for s in data.PACKAGE if s != service]
    nearly = services[others].sum(axis=1) >= 5
    missing[service] = 100 * (~services.loc[nearly, service]).mean()
charts.bars(missing, "Packages with at least 5 other services that lack this one", unit="%")

# %% [markdown]
# ## What we learned
#
# Lifts here are small (at most about 1.3), because most packages contain nearly everything. Still, two pairs stand out: a guide with sightseeing, and insurance with international transport. And the last chart shows a possible opening: 6 in 10 of the nearly complete packages have **no insurance**.
#
# ## Try it
# 1. Use all visits instead of only packages. What happens to the lifts, and why is that misleading?
# 2. Do the rules differ between wildlife and beach visitors? Filter on `main_activity`.
# 3. Add `visits["night_zanzibar"] > 0` as an extra column. What goes with a stay in Zanzibar?
