# %% [markdown]
# # Learn what Swahili words mean, without a dictionary
#
# **Type:** self-supervised learning · **Industry:** trade · **Model:** word vectors (word2vec)
#
# An online shop wants its search to understand that *bei* (price) and *gharama* (cost) are related. We could write a dictionary by hand. Or we let the computer read a lot of text, using one idea: **words that appear in the same company have related meanings**.
#
# **The data is real:** about 1,650 Swahili news stories from the MasakhaNEWS collection. News stands in here for shop messages and product texts, which we don't have.

# %%
import re

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from torch import nn

from ml_tz import charts, data, report

torch.manual_seed(0)
rng = np.random.default_rng(0)
train_news, test_news = data.swahili_news()


def words_of(text):
    return re.findall(r"[a-z']+", text.lower())


stories = (train_news["headline"] + " " + train_news["text"]).map(words_of)
counts = stories.explode().value_counts()
vocabulary = counts.index[counts >= 5]
number = {word: i for i, word in enumerate(vocabulary)}
print(f"{int(counts.sum()):,} words read, {len(vocabulary):,} different ones appear 5 times or more")

# %% [markdown]
# ## 1. Make a puzzle from plain text
#
# We take a word and one of its neighbours, up to 4 places away, and ask: **do these two belong together?** For real pairs the answer is yes. For the same word with random words, the answer is no. We made millions of questions and answers without any human help.
#
# Very common words such as *ya* and *na* sit next to everything and teach us little, so most of them are skipped.

# %%
share = counts[vocabulary].to_numpy() / counts.sum()
keep = np.minimum(1, np.sqrt(1e-4 / share))
centres, neighbours = [], []
for story in stories:
    ids = np.array([number[w] for w in story if w in number])
    ids = ids[rng.random(len(ids)) < keep[ids]]
    for gap in range(1, 5):
        centres += [ids[gap:], ids[:-gap]]
        neighbours += [ids[:-gap], ids[gap:]]
centres, neighbours = torch.tensor(np.concatenate(centres)), torch.tensor(np.concatenate(neighbours))
print(f"{len(centres):,} word pairs")

# %% [markdown]
# ## 2. Train the vectors
#
# Every word gets a list of 64 numbers, its **vector**. At first they are random. Then we nudge them, so that words that belong together point the same way.

# %%
SIZE, EPOCHS = 64, 6
word_vectors = nn.Embedding(len(vocabulary), SIZE)
context_vectors = nn.Embedding(len(vocabulary), SIZE)
nn.init.uniform_(word_vectors.weight, -0.5 / SIZE, 0.5 / SIZE)
nn.init.zeros_(context_vectors.weight)
optimiser = torch.optim.Adam([*word_vectors.parameters(), *context_vectors.parameters()], lr=0.003)
random_words = torch.tensor(share ** 0.75, dtype=torch.float32)
history = []
for epoch in range(EPOCHS):
    for batch in torch.randperm(len(centres)).split(8192):
        centre = word_vectors(centres[batch])
        real = (centre * context_vectors(neighbours[batch])).sum(1)
        wrong = context_vectors(torch.multinomial(random_words, len(batch) * 5, replacement=True).view(-1, 5))
        fake = torch.bmm(wrong, centre[:, :, None]).squeeze(2)
        loss = -(nn.functional.logsigmoid(real) + nn.functional.logsigmoid(-fake).sum(1)).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        history.append(loss.item())
charts.lines({"loss": pd.Series(history).rolling(25).mean().dropna()}, "Getting better at the word puzzle", x="step", y="loss")

# %% [markdown]
# ## 3. Ask for related words

# %%
vectors = nn.functional.normalize(word_vectors.weight.detach(), dim=1).numpy()


def related(word, top=6):
    closeness = vectors @ vectors[number[word]]
    return [vocabulary[i] for i in np.argsort(-closeness)[1 : top + 1]]


for word, english in [("bei", "price"), ("fedha", "money"), ("mpira", "football"), ("hospitali", "hospital"), ("simu", "phone")]:
    print(f"{word:10} ({english}): {', '.join(related(word))}")

# %% [markdown]
# ## 4. Are the vectors useful?
#
# Here is the real benefit of self-supervised learning. Labels are expensive, but plain text is free. Suppose we have only **5 labelled stories per topic**. We compare two ways to sort stories by topic:
#
# - **word counts:** learn only from those few labelled stories (TF-IDF)
# - **word vectors:** the average vector of the words in the story, learned beforehand from all the text **without labels**

# %%
def story_vector(text):
    ids = [number[w] for w in words_of(text) if w in number]
    weight = 1e-3 / (1e-3 + share[ids])  # common words count for less
    return (vectors[ids] * weight[:, None]).sum(0) / weight.sum()


test_vectors = np.stack(test_news["text"].map(story_vector))
train_vectors = np.stack(train_news["text"].map(story_vector))
LABELS = [2, 5, 10, 25, 50]
scores = {"word vectors": {}, "word counts": {}}
for labels in LABELS:
    runs = {"word vectors": [], "word counts": []}
    for seed in range(10):
        chosen = train_news.groupby("category").sample(labels, random_state=seed).index
        topic = train_news.loc[chosen, "category"]
        middle, spread = train_vectors.mean(0), train_vectors.std(0)
        model = LogisticRegression(C=0.1, max_iter=2000).fit((train_vectors[chosen] - middle) / spread, topic)
        runs["word vectors"].append(model.score((test_vectors - middle) / spread, test_news["category"]))
        count = TfidfVectorizer(sublinear_tf=True).fit(train_news.loc[chosen, "text"])
        model = LogisticRegression(C=10, max_iter=2000).fit(count.transform(train_news.loc[chosen, "text"]), topic)
        runs["word counts"].append(model.score(count.transform(test_news["text"]), test_news["category"]))
    for name in runs:
        scores[name][labels] = 100 * np.mean(runs[name])
charts.lines({name: pd.Series(score) for name, score in scores.items()},
             "Stories sorted correctly, by number of labelled examples per topic", x="labelled stories per topic", y="%", zero=True)
report("Stories sorted correctly with 5 labels per topic", scores["word vectors"][5], scores["word counts"][5],
       "word counts only", unit="%")

# %% [markdown]
# ## What we learned
#
# Nobody told the network what any word means. Still, *bei* (price) ends up near *mfumuko* (inflation) and *kupanda* (rising), and *fedha* (money) near *benki* and *mikopo* (loans).
#
# The vectors help most when labels are scarce: with 5 labelled stories per topic they sort about 70% correctly, against 64% for word counts. With 50 per topic the two are nearly equal. **Learn first from free, unlabelled data, then use your few labels well.** That is the recipe behind most of modern AI.
#
# ## Try it
# 1. Look up your own words with `related("...")`. Which results are good, and which are strange?
# 2. Change the neighbour distance from 4 to 1, and then to 10. Do the related words change in kind?
# 3. These vectors learn from what people write, including their prejudices. Try words for men and women. What do you notice?
