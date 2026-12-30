# 5. Recommendation

*You may also like...* A recommender picks a few things for **one person** out of many. It isn't a separate way of learning. It uses the other types for a special job.

The three examples show three ways to do it:

1. **Shop products:** from what other customers bought (collaborative filtering)
2. **Crops for a field:** from the properties of the field (content-based)
3. **Visitor activities:** from a short form filled in by a new visitor

<!-- table:5_recommendation -->
| Lesson (opens in Colab) | Industry | Model | Score, and the simple way | Result |
|---|---|---|---|---|
| ["Customers like you also bought..."](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/5_recommendation/1_trade_products/lesson.ipynb) ([files](1_trade_products)) | trade | item-to-item collaborative filtering | Customers who later bought at least 1 of our 10 ↑: **41.8%** or 28.9% (10 best sellers) | ✅ wins |
| [Which crops suit this soil?](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/5_recommendation/2_agriculture_crops_for_soil/lesson.ipynb) ([files](2_agriculture_crops_for_soil)) | agriculture | nearest neighbours on content | Right crop among 3 suggestions ↑: **100%** or 13.6% (3 random crops) | ✅ wins |
| [What should we suggest to this visitor?](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/5_recommendation/3_tourism_activities/lesson.ipynb) ([files](3_tourism_activities)) | tourism | learned from similar visitors (naive Bayes) | Real activity among 2 suggestions ↑: **77.4%** or 69% (2 most popular activities) | ✅ wins |
<!-- end -->
