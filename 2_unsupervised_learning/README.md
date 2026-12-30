# 2. Unsupervised learning

There are **no right answers** in the data. The computer looks for structure by itself, and you decide whether what it found means anything.

Because nothing tells you that you are right, every lesson here includes a check: against shuffled data, a later period, planted mistakes or an expert's labels.

## Clustering: find groups

<!-- table:2_unsupervised_learning/clustering -->
| Lesson (opens in Colab) | Industry | Model | Score, and the simple way | Result |
|---|---|---|---|---|
| [What kinds of visitors come to Tanzania?](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/clustering/1_tourism_visitor_groups/lesson.ipynb) ([files](clustering/1_tourism_visitor_groups)) | tourism | k-means | Silhouette ↑: **0.294** or 0.211 (shuffled data) | ✅ wins |
| [Which customers behave alike?](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/clustering/2_trade_customer_groups/lesson.ipynb) ([files](clustering/2_trade_customer_groups)) | trade | hierarchical clustering | Came back within 90 days ↑: **85.9%** or 57% (average customer) | ✅ wins |
| [Can chemistry alone sort rocks into types?](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/clustering/3_mining_rock_types/lesson.ipynb) ([files](clustering/3_mining_rock_types)) | mining | Gaussian mixture | Match with the geologists ↑: **0.529** or -0.00464 (random groups) | ✅ wins |
<!-- end -->

## Anomaly detection: find the odd ones out

<!-- table:2_unsupervised_learning/anomaly_detection -->
| Lesson (opens in Colab) | Industry | Model | Score, and the simple way | Result |
|---|---|---|---|---|
| [Spot strange mobile money transfers](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/anomaly_detection/1_finance_mobile_money_fraud/lesson.ipynb) ([files](anomaly_detection/1_finance_mobile_money_fraud)) | finance | isolation forest | Average precision ↑: **0.869** or 0.039 (flag the biggest amounts) | ✅ wins |
| [Find the typing mistakes in market prices](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/anomaly_detection/2_agriculture_strange_prices/lesson.ipynb) ([files](anomaly_detection/2_agriculture_strange_prices)) | agriculture | robust distance from the neighbours (Hampel filter) | Planted mistakes found by checking 400 prices ↑: **93%** or 83.5% (furthest from the crop's average) | ✅ wins |
| [Notice when a machine stops behaving normally](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/anomaly_detection/3_mining_failing_machines/lesson.ipynb) ([files](anomaly_detection/3_mining_failing_machines)) | mining | distance to the nearest neighbours | AUC ↑: **0.882** or 0.816 (best single sensor (torque_nm)) | ✅ wins |
<!-- end -->

## Dimensionality reduction: many columns into a few

<!-- table:2_unsupervised_learning/dimensionality_reduction -->
| Lesson (opens in Colab) | Industry | Model | Score, and the simple way | Result |
|---|---|---|---|---|
| [See 30 chemical elements in one picture](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/dimensionality_reduction/1_mining_rock_chemistry/lesson.ipynb) ([files](dimensionality_reduction/1_mining_rock_chemistry)) | mining | PCA | Differences kept with 2 columns ↑: **65.5%** or 60.2% (best 2 elements (Co and Rb)) | ✅ wins |
| [Draw a map of markets using only their prices](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/dimensionality_reduction/2_agriculture_market_map/lesson.ipynb) ([files](dimensionality_reduction/2_agriculture_market_map)) | agriculture | multidimensional scaling (MDS) | Real distance to the nearest market on the price map ↓: **338 km** or 534 km (a random market) | ✅ wins |
| [Shrink a household survey without losing its message](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/dimensionality_reduction/3_finance_household_survey/lesson.ipynb) ([files](dimensionality_reduction/3_finance_household_survey)) | finance | truncated SVD on yes/no columns | AUC with 5 columns ↑: **0.89** or 0.69 (5 original columns at random) | ✅ wins |
<!-- end -->

## Association rules: find what goes together

<!-- table:2_unsupervised_learning/association_rules -->
| Lesson (opens in Colab) | Industry | Model | Score, and the simple way | Result |
|---|---|---|---|---|
| [What do people buy together?](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/association_rules/1_trade_basket/lesson.ipynb) ([files](association_rules/1_trade_basket)) | trade | Apriori | Basket has B, when it has A (last 3 months) ↑: **81.4%** or 0.811% (any basket) | ✅ wins |
| [Which travel services are bought together?](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/association_rules/2_tourism_packages/lesson.ipynb) ([files](association_rules/2_tourism_packages)) | tourism | Apriori | Has B, when it has A (other half) ↑: **81.7%** or 64.8% (any package) | ✅ wins |
| [When maize gets dearer, what else does?](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/association_rules/3_agriculture_prices_that_move_together/lesson.ipynb) ([files](association_rules/3_agriculture_prices_that_move_together)) | agriculture | Apriori | B happens, when A happens (2024-25) ↑: **41.8%** or 13.6% (any month) | ✅ wins |
<!-- end -->
