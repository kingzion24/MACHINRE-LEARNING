# %% [markdown]
# # See 30 chemical elements in one picture
#
# **Type:** dimensionality reduction (many columns into a few) · **Industry:** mining · **Model:** PCA
#
# A laboratory measures dozens of elements in each rock sample. Nobody can look at 30 columns at once. **Principal component analysis (PCA)** squeezes them into a few new columns that keep as much of the story as possible.
#
# **The data is real, but not from Tanzania:** laboratory results from five gold exploration holes in Western Australia.

# %%
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from ml_tz import charts, data, report

core = data.drill_core()
assays = core.dropna(subset=["K_ppm", "Mg_ppm"])
columns = [c for c in assays if (c.endswith("_ppm") and not c.startswith("pXRF")) or c == "Fe_%"]
columns = [c for c in columns if assays[c].notna().mean() > 0.95]
assays = assays.dropna(subset=columns)
chemistry = np.log(assays[columns].clip(lower=1e-3))
chemistry.columns = [c.split("_")[0] for c in columns]
print(f"{chemistry.shape[0]} samples, {chemistry.shape[1]} elements: {', '.join(chemistry.columns)}")

# %% [markdown]
# ## 1. The idea
#
# Many elements rise and fall **together**. Where there is more iron there is usually more titanium and vanadium too. So 30 columns don't hold 30 separate facts.
#
# PCA finds the direction in which the samples differ most, then the next one, and so on. Each direction is a mix of the original elements.

# %%
scaled = StandardScaler().fit_transform(chemistry)
pca = PCA().fit(scaled)
kept = pd.Series(100 * pca.explained_variance_ratio_.cumsum(), index=range(1, len(columns) + 1))
charts.lines({"kept": kept}, "How much of the differences you keep", x="number of new columns", y="%", zero=True)

# %% [markdown]
# ## 2. Is that better than just picking two elements?
#
# A fair opponent: search for the two **original** elements that best explain all the others.

# %%
def explained_by(pair):
    known = scaled[:, list(pair)]
    rebuilt = LinearRegression().fit(known, scaled).predict(known)
    return 100 * (1 - ((scaled - rebuilt) ** 2).sum() / (scaled ** 2).sum())


n = scaled.shape[1]
best_pair = max(((i, j) for i in range(n) for j in range(i + 1, n)), key=explained_by)
names = " and ".join(chemistry.columns[list(best_pair)])
report("Differences kept with 2 columns", kept[2], explained_by(best_pair), f"best 2 elements ({names})", unit="%")

# %% [markdown]
# ## 3. What do the new columns mean?
#
# Look at which elements weigh most in each one. This is how you turn mathematics back into geology.

# %%
loadings = pd.DataFrame(pca.components_[:2].T, index=chemistry.columns, columns=["column 1", "column 2"])
strongest = loadings.abs().max(axis=1).nlargest(14).index
charts.heat(loadings.loc[strongest].sort_values("column 1").T, "How much each element counts", decimals=2, diverging=True)

# %% [markdown]
# ## 4. The picture
#
# PCA never saw the rock names. We only use them to colour the dots.

# %%
points = pca.transform(scaled)
rock = assays["Lith1_Code"]
family = np.select([rock.str.match(r"^Ag"), rock.str.match(r"^A(b|d)")], ["pale rocks (granite-like)", "dark rocks (basalt-like)"],
                   "all other rocks")
charts.dots(points[:, 0], points[:, 1], "Every sample, placed by its chemistry", "column 1", "column 2", group=family, size=22)

# %% [markdown]
# ## What we learned
#
# Two new columns keep about two thirds of what 31 elements say, and the picture separates pale from dark rocks although PCA was never told about them. Column 1 has a clear meaning: on one side cobalt, calcium, magnesium and vanadium, typical of dark rocks, and on the other hafnium and tantalum. When a computed column makes sense to an expert, you can trust it more.
#
# ## Try it
# 1. Remove the logarithm. What takes over the first column?
# 2. How many columns do you need to keep 90%?
# 3. Colour the dots by drill hole (`assays["Hole"]`). Do the holes differ?
