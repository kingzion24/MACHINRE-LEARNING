# %% [markdown]
# # Learn when to restock a shop
#
# **Type:** reinforcement learning · **Industry:** trade · **Model:** policy gradient (a small neural network)
#
# A shop in Kariakoo sells one product. Every evening the owner decides how many to order. Goods arrive **two days later**, each delivery costs money, unsold stock ties up cash, and an empty shelf sends customers away. What is the best habit?
#
# **The shop is SIMULATED**, with made-up costs and customers.

# %%
import numpy as np
import pandas as pd
import torch
from torch import nn

from ml_tz import charts, report

ORDERS = torch.tensor([0, 20, 40, 60, 80])
DAYS = 60
PROFIT, DELIVERY, STORAGE, LOST = 1.0, 15.0, 0.05, 0.5  # per item sold, per delivery, per item per day, per missed sale
DEMAND = torch.tensor([8, 8, 9, 10, 14, 20, 12]).float()  # Monday to Sunday


class Shops:
    """Many copies of the same shop, run side by side to learn faster."""

    def __init__(self, count, seed):
        self.dice = torch.Generator().manual_seed(seed)
        self.count, self.day = count, 0
        self.stock = torch.full((count,), 40.0)
        self.on_the_way = torch.zeros(count, 2)

    def look(self):
        """What the owner can see: stock, goods on the way, and the day of the week."""
        weekday = torch.zeros(self.count, 7)
        weekday[:, self.day % 7] = 1
        return torch.cat([self.stock[:, None] / 50, self.on_the_way / 50, weekday], dim=1)

    def order(self, amount):
        wanted = torch.poisson(DEMAND[self.day % 7].expand(self.count), generator=self.dice)
        sold = torch.minimum(wanted, self.stock)
        self.stock = self.stock - sold + self.on_the_way[:, 0]
        self.on_the_way = torch.stack([self.on_the_way[:, 1], amount.float()], dim=1)
        self.day += 1
        return PROFIT * sold - DELIVERY * (amount > 0) - STORAGE * self.stock - LOST * (wanted - sold)


# %% [markdown]
# ## 1. Why not a table, as in the watering lesson?
#
# There, the learner had 33 states. Here it sees the stock, two deliveries on the way and the weekday: thousands of combinations. A table would be mostly empty. So a **neural network** takes the state and returns the chance of choosing each order size. This is the step from classic to **deep** reinforcement learning.
#
# ## 2. How policy gradient works
#
# 1. Run many shops for 60 days, picking orders at random using the network's chances.
# 2. For every order, add up the money earned **after** it.
# 3. If that was better than usual, make that choice more likely. If worse, less likely.
# 4. Repeat.
#
# "Better than usual" needs a yardstick. We use the average of all the shops on the same day.

# %%
torch.manual_seed(0)
network = nn.Sequential(nn.Linear(10, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, len(ORDERS)))
optimiser = torch.optim.Adam(network.parameters(), lr=0.004)
ROUNDS, GAMMA = 700, 0.93
history = []
for round_ in range(ROUNDS):
    shops, chances, spread, rewards = Shops(256, seed=round_), [], [], []
    for _ in range(DAYS):
        choice = torch.distributions.Categorical(logits=network(shops.look()))
        action = choice.sample()
        chances.append(choice.log_prob(action))
        spread.append(choice.entropy())
        rewards.append(shops.order(ORDERS[action]))
    rewards = torch.stack(rewards)
    after = torch.zeros_like(rewards)
    total = torch.zeros(256)
    for day in reversed(range(DAYS)):
        total = rewards[day] + GAMMA * total
        after[day] = total
    better = after - after.mean(dim=1, keepdim=True)
    better = better / (better.std() + 1e-6)
    curiosity = 0.02 * (1 - round_ / ROUNDS)  # a small bonus for trying things, which fades
    loss = -(torch.stack(chances) * better).mean() - curiosity * torch.stack(spread).mean()
    optimiser.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(network.parameters(), 1.0)
    optimiser.step()
    history.append(rewards.mean().item())
charts.lines({"profit per day": pd.Series(history).rolling(10).mean().dropna()}, "Profit per day while learning",
             x="practice rounds", y="profit")

# %% [markdown]
# ## 3. Compare with the rules shops use
#
# The classic rule is "when stock plus deliveries on the way falls below X, order Y". We try every sensible X and Y and keep the best. That is a **strong** opponent, because it was tuned for exactly this shop.

# %%
@torch.no_grad()
def profit(policy, seed=99_999):
    shops = Shops(2000, seed)
    return torch.stack([shops.order(policy(shops)) for _ in range(DAYS)]).mean().item()


def rule(limit, amount):
    return lambda shops: torch.where(shops.stock + shops.on_the_way.sum(dim=1) < limit, amount, 0)


learned = profit(lambda shops: ORDERS[network(shops.look()).argmax(dim=1)])
tested = {(x, int(y)): profit(rule(x, int(y)), seed=12_345) for x in range(10, 90, 5) for y in ORDERS[1:]}
limit, amount = max(tested, key=tested.get)
tuned = profit(rule(limit, amount))
habit = profit(rule(20, 40))
charts.bars({"learner (policy gradient)": learned, f"tuned rule (below {limit}, order {amount})": tuned,
             "common habit (below 20, order 40)": habit}, "Profit per day in 2,000 new shops",
            highlight="learner (policy gradient)", decimals=2)
report("Profit per day", learned, tuned, "best tuned rule")

# %% [markdown]
# ## 4. Read what it learned

# %%
@torch.no_grad()
def what_it_orders(stock, weekday):
    state = torch.zeros(1, 10)
    state[0, 0], state[0, 3 + weekday] = stock / 50, 1
    return int(ORDERS[network(state).argmax()])


habits = pd.DataFrame({day: [what_it_orders(stock, i) for stock in range(0, 101, 10)]
                       for i, day in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])}, index=range(0, 101, 10))
charts.heat(habits, "How many it orders when nothing is on the way", x="day", y="stock")

# %% [markdown]
# ## What we learned
#
# The learner discovered the idea of a reorder point by itself: do nothing while there is enough, then order a lot at once to save on deliveries. It also orders a little earlier on some days, to be ready for the busy weekend.
#
# It beat the best tuned rule by only about 3%. So a good simple rule gets you most of the way, and the real loss is in using a **bad** rule: the common habit earned about a quarter as much.
#
# ## Try it
# 1. Make each delivery cost 40 instead of 15. What happens to the order sizes?
# 2. Train with `curiosity = 0`. Does it still find a good habit?
# 3. Replace `DEMAND` with your own average sales for each weekday.
