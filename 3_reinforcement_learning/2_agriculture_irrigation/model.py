# %% [markdown]
# # Learn when to water a field
#
# **Type:** reinforcement learning · **Industry:** agriculture · **Model:** Q-learning
#
# Water too little and the maize dries out. Water too much and you waste money and drown the roots. The right choice today depends on how wet the soil is **and** on how thirsty the crop will be later. Decisions that affect the future are where reinforcement learning shines.
#
# **The farm is SIMULATED**, with simple made-up rules for rain, soil and crop. It teaches the method. Don't water a real field with it.

# %%
import numpy as np
import pandas as pd

from ml_tz import charts, report

DAYS = 100
LEVELS = 11  # soil wetness, from 0 (bone dry) to 10 (flooded)
WATER = [0, 2, 4]  # how much a choice raises the soil wetness
COST = [0, 3, 5]  # what the choice costs: pump fuel, labour


def crop_stage(day):
    return 0 if day < 25 else 1 if day < 70 else 2  # young, flowering, ripening


def step(wetness, day, action, rng):
    """One day on the farm: returns tomorrow's wetness and today's reward."""
    stage = crop_stage(day)
    thirst = [1, 2, 1][stage]
    rain = rng.choice([0, 2, 5], p=[0.8, 0.13, 0.07])
    wetness = int(np.clip(wetness + WATER[action] + rain - thirst, 0, LEVELS - 1))
    good = 3 <= wetness <= 7
    growth = [3, 8, 3][stage] * (1 if good else 0.3 if wetness in (2, 8) else -0.5)
    return wetness, growth - COST[action]


# %% [markdown]
# ## 1. The words you need
#
# - **State:** what the learner can see. Here: how wet the soil is, and the stage of the crop.
# - **Action:** what it can do. Here: no water, some water, a lot of water.
# - **Reward:** a number that says how good the day was. Here: growth minus the cost of watering.
# - **Policy:** the rule it learns: *in this state, do this*.
#
# ## 2. How Q-learning works
#
# We keep a table called **Q**. For each state and action it holds a guess of the **total reward from now on**. After each day we correct the guess a little:
#
# > new guess = old guess + step size × (today's reward + best guess for tomorrow − old guess)
#
# The words "best guess for tomorrow" are the clever part. That is how a good harvest in week 14 teaches the learner to water in week 5.
#
# Most of the time it takes the action it believes is best. Sometimes it tries a random one, to discover something better, and less and less so as it learns.

# %%
def train(seasons=6000, gamma=0.98, seed=0):
    rng = np.random.default_rng(seed)
    q = np.zeros((LEVELS, 3, len(WATER)))
    history = []
    for season in range(seasons):
        explore = max(0.02, 1 - season / (0.6 * seasons))
        step_size = max(0.02, 0.3 * (1 - season / seasons))
        wetness, total = int(rng.integers(3, 8)), 0.0
        for day in range(DAYS):
            stage = crop_stage(day)
            action = int(rng.integers(3)) if rng.random() < explore else int(np.argmax(q[wetness, stage]))
            after, reward = step(wetness, day, action, rng)
            future = 0.0 if day == DAYS - 1 else q[after, crop_stage(day + 1)].max()
            q[wetness, stage, action] += step_size * (reward + gamma * future - q[wetness, stage, action])
            wetness, total = after, total + reward
        history.append(total)
    return q, history


q, history = train()
smooth = pd.Series(history).rolling(100).mean().dropna()
charts.lines({"reward": smooth}, "Reward per season while learning (average of the last 100 seasons)",
             x="seasons practised", y="reward")

# %% [markdown]
# ## 3. Compare with simple rules
#
# A fair test uses **new** seasons, no random tries, and the same weather for everyone. We also search for the best rule of the form "water when the soil is drier than X", because that is what a sensible farmer would do.

# %%
def play(policy, seasons=500):
    totals = []
    for season in range(seasons):
        rng = np.random.default_rng(10_000 + season)
        wetness, total = 5, 0.0
        for day in range(DAYS):
            wetness, reward = step(wetness, day, policy(wetness, day), rng)
            total += reward
        totals.append(total)
    return float(np.mean(totals))


learned = play(lambda wetness, day: int(np.argmax(q[wetness, crop_stage(day)])))
rules = {(limit, a): play(lambda w, d, limit=limit, a=a: a if w < limit else 0, 200) for limit in range(2, 8) for a in (1, 2)}
limit, amount = max(rules, key=rules.get)
best_rule = play(lambda w, d: amount if w < limit else 0)
every_third_day = play(lambda w, d: 1 if d % 3 == 0 else 0)
charts.bars({"learner (Q-learning)": learned, f"best simple rule (water below {limit})": best_rule,
             "water every third day": every_third_day, "never water": play(lambda w, d: 0)},
            "Reward per season on 500 new seasons", highlight="learner (Q-learning)")
report("Reward per season", learned, best_rule, "best simple rule")

# %% [markdown]
# ## 4. Read what it learned

# %%
policy = pd.DataFrame(np.array(WATER)[q.argmax(axis=2)].T, index=["young", "flowering", "ripening"], columns=range(LEVELS))
charts.heat(policy, "Water given in each state (0, 2 or 4)", x="soil wetness (0 = dry, 10 = flooded)")

# %% [markdown]
# ## What we learned
#
# After thousands of practice seasons the learner beat the best simple rule, by about 5%. It learned to start watering earlier while the crop is flowering, when it is thirsty and earns most. The simple rule can't do that, because it only looks at the soil.
#
# Some cells look odd, such as the driest ones for a young crop. The learner almost never got there, so it never learned what to do. **Don't trust a policy in situations it hasn't practised.**
#
# ## Try it
# 1. Make water three times as expensive (`COST`). How does the policy change?
# 2. Set `gamma=0`, so that the learner only cares about today. What goes wrong?
# 3. Add tomorrow's weather forecast to the state. How much is a good forecast worth?
