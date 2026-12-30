# 6. Ranking

You can't do everything, so **what comes first?** Ranking puts a list in the best order. Only the top of the list matters, and so it has its own ways of scoring.

The three examples each teach one of them:

1. **Pumps to visit:** precision at 20 (how many of the first 20 are right)
2. **Customers to call:** the gain chart, and where to stop
3. **Machines to inspect:** NDCG, and learning from pairs

<!-- table:6_ranking -->
| Example | Industry | Model | Measure | Score | Simple way | Verdict | Colab |
|---|---|---|---|---|---|---|---|
| [Which water pumps should the repair team visit first?](1_agriculture_pumps_to_visit) | agriculture and rural water | pointwise ranking with boosted trees | Broken pumps among the first 20 visits ↑ | **85.7%** | 59% (oldest first) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/6_ranking/1_agriculture_pumps_to_visit/lesson.ipynb) |
| [Which customers should the bank call first?](2_finance_who_to_call) | finance | gradient boosted trees, judged by gain | Yeses found by calling the top 20% ↑ | **47.8%** | 32.7% (earlier buyers first) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/6_ranking/2_finance_who_to_call/lesson.ipynb) |
| [Which machines should the engineer inspect first?](3_mining_machines_to_inspect) | mining | pairwise ranking (RankNet) | NDCG for the first 5 places ↑ | **0.811** | 0.328 (most worn first) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/6_ranking/3_mining_machines_to_inspect/lesson.ipynb) |
<!-- end -->
