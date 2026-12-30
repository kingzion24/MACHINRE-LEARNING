# 3. Reinforcement learning

Nobody tells the learner what to do. It **acts**, gets a **reward**, and slowly learns which actions pay off.

Use it when you make the same kind of decision again and again, and you can see how each one turned out.

It needs a world to practise in, so all three examples use **simulated** ones. They get harder in order:

1. **Room prices:** each choice stands alone. The question is how much to explore.
2. **Watering:** today's choice changes tomorrow. The learner keeps a table.
3. **Restocking:** too many situations for a table, so a neural network takes over.

<!-- table:3_reinforcement_learning -->
| Lesson (opens in Colab) | Industry | Model | Score, and the simple way | Result |
|---|---|---|---|---|
| [Learn the best room price by trying](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/3_reinforcement_learning/1_tourism_room_pricing/lesson.ipynb) ([files](1_tourism_room_pricing)) | tourism | Thompson sampling (a "bandit") | Income per enquiry ↑: **133 thousand TZS** or 112 thousand TZS (one fixed price (250)) | ✅ wins |
| [Learn when to water a field](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/3_reinforcement_learning/2_agriculture_irrigation/lesson.ipynb) ([files](2_agriculture_irrigation)) | agriculture | Q-learning | Reward per season ↑: **324** or 308 (best simple rule) | ✅ wins |
| [Learn when to restock a shop](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/3_reinforcement_learning/3_trade_restocking/lesson.ipynb) ([files](3_trade_restocking)) | trade | policy gradient (a small neural network) | Profit per day ↑: **6.51** or 6.31 (best tuned rule) | ✅ wins |
<!-- end -->
