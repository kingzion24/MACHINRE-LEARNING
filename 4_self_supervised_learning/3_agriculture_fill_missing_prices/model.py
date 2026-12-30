# %% [markdown]
# # Fill in missing crop prices
#
# **Type:** self-supervised learning · **Industry:** agriculture · **Model:** masked network (the idea behind BERT)
#
# Market reports are full of holes. One week nobody writes down the price of wheat, the next week sorghum is missing. Can a network learn to fill the gaps from the prices that **are** there?
#
# The trick: take complete reports, **hide some prices ourselves**, and ask the network to guess them. The hidden prices are the answers, so nobody has to label anything.
#
# **The data is real:** eight crops in Tanzanian markets, 2021 to 2025.

# %%
import numpy as np
import pandas as pd
import torch
from torch import nn

from ml_tz import charts, data, report

torch.manual_seed(0)
prices = data.crop_prices()
missing = 100 * prices[data.CROPS].isna().mean()
charts.bars(missing, "How often each price is missing", unit="%", decimals=1)

# %% [markdown]
# ## 1. Prepare
#
# We learn from the years up to the end of 2023, and test on 2024 and 2025. Prices go in as logarithms, compared with each crop's average.

# %%
log_price = np.log(prices[data.CROPS])
past = prices["date"] < "2024-01-01"
middle, spread = log_price[past].mean(), log_price[past].std()
values = torch.tensor(((log_price - middle) / spread).fillna(0).clip(-4, 4).to_numpy(), dtype=torch.float32)
known = torch.tensor(prices[data.CROPS].notna().to_numpy(), dtype=torch.float32)
learn, test = torch.tensor(past.to_numpy()), torch.tensor((~past).to_numpy())

# %% [markdown]
# ## 2. The hiding game
#
# The network gets 16 numbers: 8 prices, with 0 where hidden, and 8 flags that say "this one is real" or "this one is hidden". It must return all 8 prices. We only mark it on the ones **we** hid.
#
# Each time we hide different prices, so it learns to work with any mix of gaps.

# %%
def hide(known, share, seed=None):
    """Return which known prices stay visible, and which we have hidden."""
    dice = torch.Generator()
    dice.manual_seed(seed) if seed is not None else dice.seed()
    hidden = (torch.rand(known.shape, generator=dice) < share) & known.bool()
    return known * ~hidden, hidden


network = nn.Sequential(nn.Linear(16, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 8))
optimiser = torch.optim.Adam(network.parameters(), lr=0.001, weight_decay=1e-4)
x, k = values[learn], known[learn]
history = []
for epoch in range(60):
    total, count = 0.0, 0
    for batch in torch.randperm(len(x)).split(128):
        visible, hidden = hide(k[batch], share=0.3)
        guess = network(torch.cat([x[batch] * visible, visible], dim=1))
        loss = (guess - x[batch])[hidden].abs().mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        total, count = total + loss.item(), count + 1
    history.append(total / count)
charts.lines({"error": pd.Series(history, index=range(1, 61))}, "Learning to guess the hidden prices", x="pass over the data",
             y="error", zero=True)

# %% [markdown]
# ## 3. Test on 2024 and 2025
#
# We hide some prices in reports from later years, and compare the guesses with the truth. The opponent guesses the crop's usual price, **moved up or down by how expensive the visible crops are** in that report. That is a sensible thing to do by hand.

# %%
x, k = values[test], known[test]
visible, hidden = hide(k, share=0.3, seed=0)
with torch.no_grad():
    guess = network(torch.cat([x * visible, visible], dim=1))
general = (x * visible).sum(1, keepdim=True) / visible.sum(1, keepdim=True).clamp(min=1)


def shillings(scaled):
    return np.exp(scaled.numpy() * spread.to_numpy() + middle.to_numpy()) / 100


truth, hidden = shillings(x), hidden.numpy()


def mistake(scaled):
    off = np.where(hidden, np.abs(shillings(scaled) / truth - 1), np.nan)
    return 100 * np.nanmedian(off, axis=0), 100 * np.nanmedian(off)


by_crop, overall = mistake(guess)
simple_by_crop, simple_overall = mistake(general.expand_as(x))
report("Typical mistake on hidden prices", overall, simple_overall, "usual price, adjusted by hand", better="lower", unit="%")
charts.heat(pd.DataFrame({"network": by_crop, "adjusted by hand": simple_by_crop}, index=data.CROPS),
            "Typical mistake for each crop (%)", decimals=1)

# %% [markdown]
# ## 4. Use it: fill a real gap

# %%
row = prices[(prices["date"] >= "2025-01-01") & (prices[data.CROPS].isna().sum(axis=1) == 1)].iloc[0]
i = row.name
with torch.no_grad():
    filled = shillings(network(torch.cat([values[i : i + 1] * known[i : i + 1], known[i : i + 1]], dim=1)))[0]
print(f"{row['market']}, {row['date']:%d %b %Y} (TZS per kg)")
for crop, estimate in zip(data.CROPS, filled):
    print(f"  {crop:15}", f"{row[crop] / 100:8,.0f}" if pd.notna(row[crop]) else f"{estimate:8,.0f}  <- filled in by the network")

# %% [markdown]
# ## What we learned
#
# The network wins, but only just: a typical mistake of about 18% against 19% by hand. It is clearly better for rice, sorghum and bulrush millet, and worse for maize. A gap of 18% is large for a farmer. So this is good enough to complete a chart, and **not** good enough to publish as a price.
#
# ## Try it
# 1. Hide 60% of the prices in the test instead of 30%. How fast does it get worse?
# 2. Add the month and the location as extra inputs. Do the guesses improve?
# 3. Should filled-in prices be shown to farmers? How would you mark them, so nobody takes a guess for a real report?
