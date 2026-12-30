# 6. Ranking

You can't do everything, so **what comes first?** Ranking puts a list in the best order. Only the top of the list matters, and so it has its own ways of scoring.

The three examples each teach one of them:

1. **Pumps to visit:** precision at 20 (how many of the first 20 are right)
2. **Customers to call:** the gain chart, and where to stop
3. **Machines to inspect:** NDCG, and learning from pairs

<!-- table:6_ranking -->
| Lesson (opens in Colab) | Industry | Model | Score, and the simple way | Result |
|---|---|---|---|---|
| [Which water pumps should the repair team visit first?](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/6_ranking/1_agriculture_pumps_to_visit/lesson.ipynb) ([files](1_agriculture_pumps_to_visit)) | agriculture | pointwise ranking with boosted trees | Broken pumps among the first 20 visits ↑: **85.7%** or 59% (oldest first) | ✅ wins |
| [Which customers should the bank call first?](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/6_ranking/2_finance_who_to_call/lesson.ipynb) ([files](2_finance_who_to_call)) | finance | gradient boosted trees, judged by gain | Yeses found by calling the top 20% ↑: **47.8%** or 32.7% (earlier buyers first) | ✅ wins |
| [Which machines should the engineer inspect first?](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/6_ranking/3_mining_machines_to_inspect/lesson.ipynb) ([files](3_mining_machines_to_inspect)) | mining | pairwise ranking (RankNet) | NDCG for the first 5 places ↑: **0.811** or 0.328 (most worn first) | ✅ wins |
<!-- end -->
