# %% [markdown]
# # Who is likely to have a bank account?
#
# **Type:** classification · **Industry:** finance · **Model:** logistic regression
#
# Banks want to know which groups they are not reaching. This lesson also shows the most common trap in classification: a model that looks accurate but is useless.
#
# **The data is real.** It is the Tanzanian part of an East African survey: 6,620 people, asked in 2017.
#
# **A warning about this file:** the marital status labels look mixed up for Tanzania. For example, 750 people under 25 are listed as divorced. The other columns look normal, but don't draw conclusions from marital status.

# %%
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_tz import charts, data, report

people = data.bank_accounts()
answer = people["bank_account"]
clues = people.drop(columns="bank_account")
print(f"{answer.mean():.1%} of these people had a bank account in 2017")
charts.bars(100 * people.groupby("education_level")["bank_account"].mean(),
            "Share with a bank account, by education", unit="%")

# %% [markdown]
# ## 1. The accuracy trap
#
# Only about 9 in 100 people had an account. So a "model" that always answers **no** is right about 91% of the time, and it never finds a single account holder.
#
# When one answer is rare, don't trust accuracy. Use:
# - **recall:** of the real account holders, how many did we find?
# - **precision:** of the people we picked, how many were right?
# - **average precision:** one number that sums up both, across every possible cut-off.

# %%
train_x, test_x, train_y, test_y = train_test_split(
    clues, answer, test_size=0.3, random_state=0, stratify=answer)
print(f"Always answering 'no' is {1 - test_y.mean():.1%} accurate, and finds 0 account holders")

# %% [markdown]
# ## 2. Train a logistic regression
#
# **Logistic regression** gives every clue a weight, adds them up, and turns the total into a probability between 0 and 1. It is simple, fast and easy to explain, which matters in finance.
#
# It needs numbers, so words such as "Rural" become 0/1 columns. This is called **one-hot encoding**.

# %%
numbers = ["household_size", "age_of_respondent"]
words = [c for c in clues if c not in numbers]
prepare = make_column_transformer((StandardScaler(), numbers),
                                  (OneHotEncoder(handle_unknown="ignore"), words))
model = make_pipeline(prepare, LogisticRegression(class_weight="balanced", C=0.3, max_iter=2000))
model.fit(train_x, train_y)
chance = model.predict_proba(test_x)[:, 1]

report("Average precision", average_precision_score(test_y, chance), test_y.mean(), "random picking")

# %% [markdown]
# ## 3. Choose the cut-off
#
# The model gives a probability. **You** decide how high it must be before you act. A low cut-off finds more people but makes more mistakes.

# %%
cutoffs = np.arange(0.1, 0.95, 0.05)
trade_off = pd.DataFrame({
    "recall (holders found)": [100 * recall_score(test_y, chance > c) for c in cutoffs],
    "precision (picks that are right)": [100 * precision_score(test_y, chance > c, zero_division=0) for c in cutoffs],
}, index=cutoffs)
charts.lines(trade_off.to_dict("series"), "Moving the cut-off trades recall for precision",
             x="cut-off", y="%", zero=True)

# %% [markdown]
# ## 4. Read the weights
#
# Positive weights push towards "has an account", negative ones push away.

# %%
weights = pd.Series(model[-1].coef_[0], index=[n.split("__")[1] for n in prepare.get_feature_names_out()])
strongest = weights.loc[weights.abs().nlargest(10).index]
charts.weights(strongest, "The 10 strongest weights", decimals=2)

# %% [markdown]
# ## What we learned
#
# The model is far better than random picking (average precision about 0.61 against 0.09), even though its plain accuracy would look no better than always saying "no". Education, job type and owning a phone carry the most weight. **When one answer is rare, choose your measure before you choose your model.**
#
# **Use this kind of model with care.** It learns who *had* accounts, including any unfairness of the past. It is reasonable for finding groups that banks don't reach. It would be wrong to use it to refuse someone a service because of their gender, age or marital status.
#
# ## Try it
# 1. Remove `class_weight="balanced"` and look at the recall with a 0.5 cut-off. What happened?
# 2. Drop `gender_of_respondent` and `marital_status`. How much does average precision change?
# 3. Compare average precision for men and women separately. Is the model equally good for both?
