# %% [markdown]
# # Teach a small network to write Swahili
#
# **Type:** self-supervised learning, generative AI · **Industry:** finance · **Model:** LSTM (a recurrent network)
#
# Chat assistants learn mainly by one simple game: **guess what comes next**. Nobody has to label anything, because the text itself holds the answers. That is why it is called *self-supervised*.
#
# Here we play the same game on a tiny scale. A small network reads Swahili business news one letter at a time. A bank could use the same idea, much larger, for customer messages in Swahili.
#
# **The data is real:** business stories from the MasakhaNEWS collection (BBC Swahili).

# %%
import numpy as np
import pandas as pd
import torch
from torch import nn

from ml_tz import charts, data, report

torch.manual_seed(0)
train_news, test_news = data.swahili_news()


def clean(news):
    text = "\n".join(news.loc[news["category"] == "business", "text"]).lower()
    return "".join(c for c in text if c in "abcdefghijklmnopqrstuvwxyz0123456789 .,?!'-\n")


train_text, test_text = clean(train_news), clean(test_news)
letters = sorted(set(train_text))
number = {c: i for i, c in enumerate(letters)}
train_ids = torch.tensor([number[c] for c in train_text])
test_ids = torch.tensor([number[c] for c in test_text if c in number])
print(f"{len(train_text):,} letters to learn from, {len(letters)} different ones")

# %% [markdown]
# ## 1. The score to beat
#
# A simple writer looks only at the **last letter** and picks the one that most often follows it. After "q" comes "u" in English, and in Swahili "k" is often followed by "a" or "w".

# %%
follows = np.zeros((len(letters), len(letters)))
np.add.at(follows, (train_ids[:-1].numpy(), train_ids[1:].numpy()), 1)
simple = 100 * (follows.argmax(axis=1)[test_ids[:-1].numpy()] == test_ids[1:].numpy()).mean()
print(f"The simple writer guesses the next letter right {simple:.1f}% of the time")

# %% [markdown]
# ## 2. The network
#
# You met recurrent networks in the shop sales lesson. There, the memory was updated every **day**. Here, it is updated with every **letter**. It returns a chance for every possible next letter.

# %%
class Writer(nn.Module):
    def __init__(self, size=192):
        super().__init__()
        self.letters = nn.Embedding(len(letters), 32)
        self.memory = nn.LSTM(32, size, batch_first=True)
        self.next = nn.Linear(size, len(letters))

    def forward(self, ids, memory=None):
        out, memory = self.memory(self.letters(ids), memory)
        return self.next(out), memory


writer = Writer()
optimiser = torch.optim.Adam(writer.parameters(), lr=0.004)
STEPS, LENGTH, BATCH = 1800, 100, 48
history = {}
for step in range(1, STEPS + 1):
    for group in optimiser.param_groups:
        group["lr"] = 0.004 * (1 - 0.9 * step / STEPS)  # smaller and smaller steps
    start = torch.randint(len(train_ids) - LENGTH - 1, (BATCH,))
    pieces = torch.stack([train_ids[s : s + LENGTH + 1] for s in start])
    guess, _ = writer(pieces[:, :-1])
    loss = nn.functional.cross_entropy(guess.reshape(-1, len(letters)), pieces[:, 1:].reshape(-1))
    optimiser.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(writer.parameters(), 1.0)
    optimiser.step()
    if step % 100 == 0:
        history[step] = loss.item()
charts.lines({"surprise": pd.Series(history)}, "How surprised the network is by the next letter",
             x="training steps", y="surprise (loss)", zero=True)

# %% [markdown]
# ## 3. Test it on stories it has never read

# %%
with torch.no_grad():
    cut = test_ids[: len(test_ids) // 200 * 200].reshape(-1, 200)
    guess, _ = writer(cut[:, :-1])
    right = 100 * (guess.argmax(dim=2) == cut[:, 1:]).float().mean().item()
report("Next letter guessed right", right, simple, "most common after the last letter", unit="%")

# %% [markdown]
# ## 4. Let it write
#
# We give it a beginning. It picks a next letter, adds it to the text, and carries on from there. The **temperature** controls how daring it is: low is safe and repetitive, high is wild.

# %%
@torch.no_grad()
def write(beginning, length=220, temperature=0.6, seed=0):
    torch.manual_seed(seed)
    ids, memory, text = torch.tensor([[number[c] for c in beginning]]), None, beginning
    for _ in range(length):
        guess, memory = writer(ids, memory)
        ids = torch.multinomial(torch.softmax(guess[:, -1] / temperature, dim=1), 1)
        text += letters[ids.item()]
    return text.replace("\n", " ")


for temperature in (0.3, 0.6, 1.0):
    print(f"[temperature {temperature}] {write('biashara ', temperature=temperature)}\n")

# %% [markdown]
# ## What we learned
#
# The network guesses about 61% of the next letters right, against 35% for the simple writer. At low temperature it writes real Swahili words in a believable order. But read it closely: **it means nothing**. It learned how Swahili looks, not what is true.
#
# Large language models play the same game with far more text and far bigger networks. They also have no built-in sense of truth, which is why you should always check facts they give you.
#
# ## Try it
# 1. Start with your own words, in small letters: `write("benki ")`.
# 2. Train on the `sports` stories instead of `business`. How does the writing change?
# 3. In Colab, choose *Runtime → Change runtime type → GPU*, then raise `size` and `STEPS`. Does it start to make sense?
