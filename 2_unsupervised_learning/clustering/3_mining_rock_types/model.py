# %% [markdown]
# # Can chemistry alone sort rocks into types?
#
# **Type:** clustering · **Industry:** mining · **Model:** Gaussian mixture
#
# Gold explorers drill deep holes and a geologist names the rock every half metre. It is slow, and two geologists may disagree. A handheld X-ray scanner measures the chemistry in seconds. Do groups in the chemistry match what the geologist saw?
#
# **The data is real, but not from Tanzania.** It comes from five gold exploration holes in Yamarna, Western Australia. Those rocks are similar in kind and age to the gold belts around Lake Victoria, so the method carries over, but the model itself would need local samples.

# %%
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from ml_tz import charts, data, report

elements = ["Fe", "Ca", "K", "Ti", "Rb", "Sr", "Zr", "Mn", "Zn"]
core = data.drill_core()
scans = core[[f"pXRF_{e}_ppm" for e in elements]].set_axis(elements, axis=1)
usable = scans.notna().all(axis=1) & (scans > 0).all(axis=1) & core["Lith1_Code"].ne("Xobs")
scans, rock = scans[usable], core.loc[usable, "Lith1_Code"]
print(f"{len(scans):,} scanned samples, {rock.nunique()} rock names given by the geologists")

# %% [markdown]
# ## 1. Prepare the chemistry
#
# Iron is measured in tens of thousands of parts per million and rubidium in tens. Logarithms and standardising put all elements on the same footing.
#
# The geologists used many detailed names. We join them into three broad families, by the start of the code:
# - **dark rocks** (basalt, dolerite and similar, rich in iron)
# - **pale rocks** (granite and similar)
# - **other**

# %%
scaled = StandardScaler().fit_transform(np.log(scans))
family = pd.Series("other", index=rock.index)
family[rock.str.match(r"^A(b|d)")] = "dark rocks"
family[rock.str.match(r"^Ag")] = "pale rocks"
print(family.value_counts().to_string())

# %% [markdown]
# ## 2. How a Gaussian mixture works
#
# K-means draws round groups of similar size. Nature isn't that tidy. A **Gaussian mixture** allows stretched, overlapping clouds, and it gives every sample a **probability** of belonging to each one.
#
# To choose the number of clouds we use **BIC**. It rewards a good fit but charges for every extra cloud. Lower is better.

# %%
bic = pd.Series({k: GaussianMixture(k, n_init=3, random_state=0).fit(scaled).bic(scaled) for k in range(1, 9)})
charts.lines({"BIC": bic}, "Cost of each number of groups (lower is better)", x="number of groups", y="BIC")

# %% [markdown]
# The curve drops fast, then flattens. More groups keep fitting slightly better, as rocks change gradually. We take 3, to compare with the three families.

# %%
mixture = GaussianMixture(3, n_init=10, random_state=0).fit(scaled)
found = pd.Series(mixture.predict(scaled), index=rock.index).map(lambda g: f"cloud {g + 1}")
matches = pd.crosstab(family, found)
charts.heat(matches, "Geologist's family (rows) against the computer's groups (columns)")

# %% [markdown]
# ## 3. Score the match
#
# The computer never saw the geologists' names, so we can use them as a fair check. The **adjusted Rand index** is 1 for identical groupings and 0 for a random match.

# %%
rng = np.random.default_rng(0)
report("Match with the geologists", adjusted_rand_score(family, found),
       adjusted_rand_score(family, rng.permutation(found)), "random groups")
sure = mixture.predict_proba(scaled).max(axis=1)
print(f"{(sure < 0.8).mean():.0%} of the samples are uncertain. A geologist could look at just those.")

# %%
flat = PCA(2).fit_transform(scaled)
charts.dots(flat[:, 0], flat[:, 1], "The same samples, coloured by the geologist's family",
            "main direction of change", "second direction", group=family.replace("other", "mixed / other"), size=8)

# %% [markdown]
# ## What we learned
#
# With no names given, the chemistry alone found groups that match the geologists' families quite well (0.53, where random is 0). Pale rocks almost all landed in one cloud, and most dark rocks in another. The "other" family is mixed in with the pale rocks, so chemistry alone doesn't settle everything.
#
# The mixture says it is sure about nearly every sample. Don't believe that too easily: it is sure about its **clouds**, not about the geology.
#
# ## Try it
# 1. Use 5 clouds and compare with the detailed `rock` names instead of the families.
# 2. Replace the mixture with `KMeans(3)`. Does the match get better or worse?
# 3. Print the average `scans` of each cloud. Which one is richest in iron (Fe)?
