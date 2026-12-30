# 3. Reinforcement learning

Nobody tells the learner what to do. It **acts**, gets a **reward**, and slowly learns which actions pay off.

Use it when you make the same kind of decision again and again, and you can see how each one turned out.

It needs a world to practise in, so all three examples use **simulated** ones. They get harder in order:

1. **Room prices:** each choice stands alone. The question is how much to explore.
2. **Watering:** today's choice changes tomorrow. The learner keeps a table.
3. **Restocking:** too many situations for a table, so a neural network takes over.

<!-- table:3_reinforcement_learning -->
| Example | Industry | Model | Measure | Score | Simple way | Verdict | Colab |
|---|---|---|---|---|---|---|---|
| [Learn the best room price by trying](1_tourism_room_pricing) | tourism | Thompson sampling (a "bandit") | Income per enquiry ↑ | **133 thousand TZS** | 112 thousand TZS (one fixed price (250)) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/3_reinforcement_learning/1_tourism_room_pricing/lesson.ipynb) |
| [Learn when to water a field](2_agriculture_irrigation) | agriculture | Q-learning | Reward per season ↑ | **324** | 308 (best simple rule) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/3_reinforcement_learning/2_agriculture_irrigation/lesson.ipynb) |
| [Learn when to restock a shop](3_trade_restocking) | trade | policy gradient (a small neural network) | Profit per day ↑ | **6.51** | 6.31 (best tuned rule) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/3_reinforcement_learning/3_trade_restocking/lesson.ipynb) |
<!-- end -->
