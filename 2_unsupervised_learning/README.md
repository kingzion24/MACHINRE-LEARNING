# 2. Unsupervised learning

There are **no right answers** in the data. The computer looks for structure by itself, and you decide whether what it found means anything.

Because nothing tells you that you are right, every lesson here includes a check: against shuffled data, a later period, planted mistakes or an expert's labels.

## Clustering: find groups

<!-- table:2_unsupervised_learning/clustering -->
| Example | Industry | Model | Measure | Score | Simple way | Verdict | Colab |
|---|---|---|---|---|---|---|---|
| [What kinds of visitors come to Tanzania?](clustering/1_tourism_visitor_groups) | tourism | k-means | Silhouette ↑ | **0.294** | 0.211 (shuffled data) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/clustering/1_tourism_visitor_groups/lesson.ipynb) |
| [Which customers behave alike?](clustering/2_trade_customer_groups) | trade | hierarchical clustering | Came back within 90 days ↑ | **85.9%** | 57% (average customer) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/clustering/2_trade_customer_groups/lesson.ipynb) |
| [Can chemistry alone sort rocks into types?](clustering/3_mining_rock_types) | mining | Gaussian mixture | Match with the geologists ↑ | **0.529** | -0.00464 (random groups) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/clustering/3_mining_rock_types/lesson.ipynb) |
<!-- end -->

## Anomaly detection: find the odd ones out

<!-- table:2_unsupervised_learning/anomaly_detection -->
| Example | Industry | Model | Measure | Score | Simple way | Verdict | Colab |
|---|---|---|---|---|---|---|---|
| [Spot strange mobile money transfers](anomaly_detection/1_finance_mobile_money_fraud) | finance | isolation forest | Average precision ↑ | **0.869** | 0.039 (flag the biggest amounts) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/anomaly_detection/1_finance_mobile_money_fraud/lesson.ipynb) |
| [Find the typing mistakes in market prices](anomaly_detection/2_agriculture_strange_prices) | agriculture | robust distance from the neighbours (Hampel filter) | Planted mistakes found by checking 400 prices ↑ | **93%** | 83.5% (furthest from the crop's average) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/anomaly_detection/2_agriculture_strange_prices/lesson.ipynb) |
| [Notice when a machine stops behaving normally](anomaly_detection/3_mining_failing_machines) | mining | distance to the nearest neighbours | AUC ↑ | **0.882** | 0.816 (best single sensor (torque_nm)) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/anomaly_detection/3_mining_failing_machines/lesson.ipynb) |
<!-- end -->

## Dimensionality reduction: many columns into a few

<!-- table:2_unsupervised_learning/dimensionality_reduction -->
| Example | Industry | Model | Measure | Score | Simple way | Verdict | Colab |
|---|---|---|---|---|---|---|---|
| [See 30 chemical elements in one picture](dimensionality_reduction/1_mining_rock_chemistry) | mining | PCA | Differences kept with 2 columns ↑ | **65.5%** | 60.2% (best 2 elements (Co and Rb)) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/dimensionality_reduction/1_mining_rock_chemistry/lesson.ipynb) |
| [Draw a map of markets using only their prices](dimensionality_reduction/2_agriculture_market_map) | agriculture | multidimensional scaling (MDS) | Real distance to the nearest market on the price map ↓ | **338 km** | 534 km (a random market) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/dimensionality_reduction/2_agriculture_market_map/lesson.ipynb) |
| [Shrink a household survey without losing its message](dimensionality_reduction/3_finance_household_survey) | finance | truncated SVD on yes/no columns | AUC with 5 columns ↑ | **0.89** | 0.69 (5 original columns at random) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/dimensionality_reduction/3_finance_household_survey/lesson.ipynb) |
<!-- end -->

## Association rules: find what goes together

<!-- table:2_unsupervised_learning/association_rules -->
| Example | Industry | Model | Measure | Score | Simple way | Verdict | Colab |
|---|---|---|---|---|---|---|---|
| [What do people buy together?](association_rules/1_trade_basket) | trade | Apriori | Basket has B, when it has A (last 3 months) ↑ | **81.4%** | 0.811% (any basket) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/association_rules/1_trade_basket/lesson.ipynb) |
| [Which travel services are bought together?](association_rules/2_tourism_packages) | tourism | Apriori | Has B, when it has A (other half) ↑ | **81.7%** | 64.8% (any package) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/association_rules/2_tourism_packages/lesson.ipynb) |
| [When maize gets dearer, what else does?](association_rules/3_agriculture_prices_that_move_together) | agriculture | Apriori | B happens, when A happens (2024-25) ↑ | **41.8%** | 13.6% (any month) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/association_rules/3_agriculture_prices_that_move_together/lesson.ipynb) |
<!-- end -->
