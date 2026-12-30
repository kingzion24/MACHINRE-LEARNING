# %% [markdown]
# # Shrink a household survey without losing its message
#
# **Type:** dimensionality reduction · **Industry:** finance · **Model:** truncated SVD on yes/no columns
#
# Surveys are full of words: job, education, family role. Turning them into numbers creates dozens of yes/no columns, many of them saying the same thing. We squeeze them into a handful, and check that nothing important is lost.
#
# **The data is real:** 6,620 people in Tanzania, asked in 2017.
#
# **A warning about this file:** the marital status labels look mixed up for Tanzania. For example, 750 people under 25 are listed as divorced. The other columns look normal, but don't draw conclusions from marital status.

# %%
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml_tz import charts, data, report

people = data.bank_accounts()
has_account = people.pop("bank_account")
people["age"] = pd.cut(people.pop("age_of_respondent"), [0, 24, 34, 49, 64, 120],
                       labels=["age under 25", "age 25-34", "age 35-49", "age 50-64", "age 65+"])
people["household"] = pd.cut(people.pop("household_size"), [0, 1, 3, 6, 100],
                             labels=["lives alone", "2-3 at home", "4-6 at home", "7+ at home"])
people["cellphone_access"] = people["cellphone_access"].map({"Yes": "has a phone", "No": "no phone"})
yes_no = pd.get_dummies(people, prefix="", prefix_sep="").astype(float)
print(f"{people.shape[1]} questions became {yes_no.shape[1]} yes/no columns")

# %% [markdown]
# ## 1. Give rare answers more weight
#
# Two people who both answer "has a phone" have little in common, because most people do. Two people who share a **rare** answer have more in common. So we divide each column by the square root of how common it is. This recipe is called **multiple correspondence analysis**.

# %%
common = yes_no.mean()
weighted = (yes_no - common) / np.sqrt(common)
svd = TruncatedSVD(12, random_state=0)
short = svd.fit_transform(weighted)
charts.lines({"kept": pd.Series(100 * svd.explained_variance_ratio_.cumsum(), index=range(1, 13))},
             "Differences between people that are kept", x="number of new columns", y="%", zero=True)

# %% [markdown]
# Only part of the differences survive. That isn't always bad. The real question is whether what we **need** is still there.
#
# ## 2. A test with a purpose
#
# We never told the method about bank accounts. If 5 new columns can still tell who has one almost as well as all the original columns, we have kept what matters.

# %%
def usefulness(table):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return roc_auc_score(has_account, cross_val_predict(model, table, has_account, cv=5, method="predict_proba")[:, 1])


five = usefulness(short[:, :5])
everything = usefulness(yes_no)
rng = np.random.default_rng(0)
random_five = np.mean([usefulness(yes_no.iloc[:, rng.choice(yes_no.shape[1], 5, replace=False)]) for _ in range(20)])
charts.bars({f"all {yes_no.shape[1]} columns": 100 * everything, "5 new columns": 100 * five,
             "5 original columns at random": 100 * random_five},
            "How well can we tell who has an account? (AUC × 100, 50 = guessing)", highlight="5 new columns", decimals=1)
report("AUC with 5 columns", five, random_five, "5 original columns at random")

# %% [markdown]
# ## 3. Read the first two columns

# %%
meaning = pd.DataFrame(svd.components_[:2].T * np.sqrt(common.to_numpy())[:, None], index=yes_no.columns,
                       columns=["new column 1", "new column 2"])
strongest = meaning.abs().max(axis=1).nlargest(14).index
charts.heat(100 * meaning.loc[strongest].sort_values("new column 1"), "Which answers make up the new columns", diverging=True)

# %%
show = np.random.default_rng(1).choice(len(short), 3000, replace=False)
charts.dots(short[show, 0], short[show, 1], "People placed by their answers", "new column 1", "new column 2",
            group=np.where(has_account.iloc[show], "has a bank account", "no account"), size=14)

# %% [markdown]
# ## What we learned
#
# Five new columns tell who has an account almost as well as all 38 (about 89 against 91), although they were built without knowing about accounts. Fewer columns mean faster models and simpler pictures. The price is that a new column is a blend of many answers, and so harder to explain.
#
# ## Try it
# 1. How many new columns do you need to match all the original ones?
# 2. Skip the weighting (use `yes_no - common`). Does the picture change?
# 3. When would you **not** want to shrink your data? Think about explaining a decision to a customer.
