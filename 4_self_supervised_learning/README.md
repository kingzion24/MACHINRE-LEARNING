# 4. Self-supervised learning and generative AI

Labels are expensive, but raw data is everywhere. So we let the data **ask its own questions**: hide the next letter, a neighbouring word or a price, and learn to guess it.

This is how large language models get most of their knowledge. Once a model can guess what comes next, it can also **write**, and that is generative AI.

<!-- table:4_self_supervised_learning -->
| Lesson (opens in Colab) | Industry | Model | Score, and the simple way | Result |
|---|---|---|---|---|
| [Teach a small network to write Swahili](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/4_self_supervised_learning/1_finance_swahili_text_writer/lesson.ipynb) ([files](1_finance_swahili_text_writer)) | finance | LSTM (a recurrent network) | Next letter guessed right ↑: **61%** or 35.2% (most common after the last letter) | ✅ wins |
| [Learn what Swahili words mean, without a dictionary](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/4_self_supervised_learning/2_trade_swahili_word_meanings/lesson.ipynb) ([files](2_trade_swahili_word_meanings)) | trade | word vectors (word2vec) | Stories sorted correctly with 5 labels per topic ↑: **69.7%** or 64.2% (word counts only) | ✅ wins |
| [Fill in missing crop prices](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/4_self_supervised_learning/3_agriculture_fill_missing_prices/lesson.ipynb) ([files](3_agriculture_fill_missing_prices)) | agriculture | masked network (the idea behind BERT) | Typical mistake on hidden prices ↓: **18.2%** or 19.3% (usual price, adjusted by hand) | ✅ wins |
<!-- end -->
