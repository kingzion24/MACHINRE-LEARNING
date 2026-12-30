# %% [markdown]
# # Learn the best room price by trying
#
# **Type:** reinforcement learning (learn from rewards) · **Industry:** tourism · **Model:** Thompson sampling (a "bandit")
#
# A lodge in Zanzibar can charge any of six prices. Too low and it loses money. Too high and rooms stay empty. Nobody knows the best price, and it is different in high and low season. The only way to find out is to **try prices and watch what happens**.
#
# **The guests are SIMULATED.** Reinforcement learning needs a world to act in, so we built a small one with made-up demand. To use it for real, you would replace the simulated guest with real ones.

# %%
import numpy as np
import pandas as pd

from ml_tz import charts, report

PRICES = np.array([150, 200, 250, 300, 350, 400])  # thousand TZS per night
SEASONS = ["low season", "high season"]


def chance_of_booking(price, season):
    """The hidden truth. The learner never sees this function."""
    middle, spread = [(210, 35), (330, 40)][season]
    return 0.8 / (1 + np.exp((price - middle) / spread))


truth = pd.DataFrame({name: PRICES * chance_of_booking(PRICES, s) for s, name in enumerate(SEASONS)}, index=PRICES)
charts.lines(truth.to_dict("series"), "Hidden from the learner: average income per enquiry (thousand TZS)",
             x="price per night (thousand TZS)", y="income", zero=True)

# %% [markdown]
# ## 1. The big dilemma: explore or exploit?
#
# - **Exploit:** charge the price that has worked best so far.
# - **Explore:** try another price, because it might be better.
#
# Only exploiting can leave you stuck with a poor price for ever. Only exploring wastes money. This is called the *multi-armed bandit* problem, after the slot machines in a casino.
#
# ## 2. How Thompson sampling solves it
#
# For every price we keep two counts: how many guests booked and how many said no. From those counts we know roughly what the booking chance is, **and how unsure we are**.
#
# For each new guest:
# 1. Draw one possible booking chance for each price, at random from what we believe.
# 2. Charge the price that would earn most if those draws were true.
# 3. See if the guest books, and update the counts.
#
# Prices we know little about have wide beliefs, so they sometimes win the draw and get tried. As we learn, the bad ones stop winning. Exploring fades away by itself.

# %%
def run(choose, guests=4000, seed=0):
    rng = np.random.default_rng(seed)
    booked, refused = np.ones((2, 6)), np.ones((2, 6))  # start by knowing nothing
    income, picks = np.zeros(guests), np.zeros((guests, 2), dtype=int)
    for g in range(guests):
        season = (g // 500) % 2  # the season changes every 500 guests
        action = choose(booked[season], refused[season], rng)
        yes = rng.random() < chance_of_booking(PRICES[action], season)
        booked[season, action] += yes
        refused[season, action] += not yes
        income[g] = PRICES[action] * yes
        picks[g] = season, action
    return income, picks


def thompson(booked, refused, rng):
    return int(np.argmax(PRICES * rng.beta(booked, refused)))


def always(price):
    return lambda booked, refused, rng: int(np.flatnonzero(PRICES == price)[0])


def first_try_all(booked, refused, rng):
    """Try each price 5 times, then always use the best so far."""
    tries = booked + refused - 2
    return int(np.argmin(tries)) if tries.min() < 5 else int(np.argmax(PRICES * booked / (booked + refused)))


SEEDS = range(30)
average = {"learner (Thompson sampling)": np.mean([run(thompson, seed=s)[0].mean() for s in SEEDS]),
           "try each price 5 times, then stop exploring": np.mean([run(first_try_all, seed=s)[0].mean() for s in SEEDS]),
           "always 250": np.mean([run(always(250), seed=s)[0].mean() for s in SEEDS]),
           "perfect knowledge": truth.max().mean()}
charts.bars(average, "Income per enquiry over 4,000 guests (thousand TZS, average of 30 runs)",
            highlight="learner (Thompson sampling)", decimals=1)
report("Income per enquiry", average["learner (Thompson sampling)"], average["always 250"],
       "one fixed price (250)", unit="thousand TZS")

# %% [markdown]
# ## 3. Watch it learn

# %%
income, picks = run(thompson)
table = pd.DataFrame({"season": [SEASONS[s] for s in picks[:, 0]], "price": PRICES[picks[:, 1]],
                      "part": np.where(np.arange(len(picks)) < 1000, "first 1,000 guests", "last 1,000 guests")})
table = table[(np.arange(len(picks)) < 1000) | (np.arange(len(picks)) >= 3000)]
used = 100 * pd.crosstab([table["season"], table["part"]], table["price"], normalize="index")
used.index = [f"{season}, {part}" for season, part in used.index]
charts.heat(used, "How often each price was charged (%)", x="price (thousand TZS)")

# %% [markdown]
# ## What we learned
#
# The learner found the best price for each season by itself and earned close to what perfect knowledge would earn. It clearly beat one fixed price.
#
# Notice that "try each price 5 times, then stop" did just as well on average. That is because our made-up demand never changes and one price is clearly best. The strength of Thompson sampling is that it never stops learning completely, which pays off when the world changes. Exercise 2 lets you test that.
#
# ## Try it
# 1. Remove the seasons from the learner's memory (use one set of counts for both). How much income is lost?
# 2. Demand can change. Change the hidden demand after 2,000 guests. How fast does it adapt?
# 3. Is it fair to charge two guests different prices on the same day? How would you run this test politely?
