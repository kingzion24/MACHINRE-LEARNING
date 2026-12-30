# Machine learning, by example, from Tanzania

This repo teaches the main types of machine learning with **33 small, working models**. Every example comes from one of five industries that matter in Tanzania, and every one is a lesson you can run in Google Colab with nothing to install.

**New here?** Start with [Which village water pumps are broken?](1_supervised_learning/classification/1_agriculture_water_pumps) and press the Colab button at the top of its `lesson.ipynb`.

## Find the right type

Ask what you want to get out of it:

| You want... | Type | Folder |
|---|---|---|
| a category: yes/no, which kind | classification | [1_supervised_learning/classification](1_supervised_learning/classification) |
| a number | regression | [1_supervised_learning/regression](1_supervised_learning/regression) |
| a number in the future | forecasting | [1_supervised_learning/forecasting](1_supervised_learning/forecasting) |
| groups nobody has defined yet | clustering | [2_unsupervised_learning/clustering](2_unsupervised_learning/clustering) |
| the odd ones out | anomaly detection | [2_unsupervised_learning/anomaly_detection](2_unsupervised_learning/anomaly_detection) |
| many columns turned into a few | dimensionality reduction | [2_unsupervised_learning/dimensionality_reduction](2_unsupervised_learning/dimensionality_reduction) |
| things that go together | association rules | [2_unsupervised_learning/association_rules](2_unsupervised_learning/association_rules) |
| the best action, learned by trying | reinforcement learning | [3_reinforcement_learning](3_reinforcement_learning) |
| knowledge from data without labels, or new text | self-supervised and generative | [4_self_supervised_learning](4_self_supervised_learning) |
| suggestions for one person | recommendation | [5_recommendation](5_recommendation) |
| the best order for a list | ranking | [6_ranking](6_ranking) |

## Why these five industries?

| Industry | Why it needs machine learning |
|---|---|
| **Agriculture** | The largest part of the economy: 24.3% of GDP in 2025. Prices, water and weather are hard to plan for. |
| **Finance** | The fastest-growing large sector, up 15.7% in 2025, and rich in data from mobile money. |
| **Mining** | 10.3% of GDP. Gold alone earned about USD 5.5 billion in exports in the year to June 2026. |
| **Tourism** | About USD 4.4 billion in travel earnings and 2.3 million international arrivals in the same year. |
| **Trade** | 8.6% of GDP, and thousands of shops that already keep sales records. |

The figures come from the [2025 economy report to Parliament](https://allafrica.com/stories/202606110515.html) and the [Bank of Tanzania review for June 2026](https://tanzaniainvest.com/economy/trade/bot-economic-review-exports-june-2026). The choice of five is our own judgement. Construction is larger than some of these, but there is little public data on it. Health is also a national AI priority, but it needs medical experts and private data.

## All 33 examples and how they did

Every model is compared with a **simple way** of doing the same job. ↑ means higher is better, ↓ means lower is better. A few models lose or draw. We kept them, because knowing when not to use machine learning is part of the skill.

<!-- table: -->
| Example | Industry | Model | Measure | Score | Simple way | Verdict | Colab |
|---|---|---|---|---|---|---|---|
| [Which village water pumps are broken?](1_supervised_learning/classification/1_agriculture_water_pumps) | agriculture and rural water | gradient boosted trees | Pumps judged correctly ↑ | **78.1%** | 54.3% (always say 'working') | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/classification/1_agriculture_water_pumps/lesson.ipynb) |
| [Who is likely to have a bank account?](1_supervised_learning/classification/2_finance_bank_accounts) | finance | logistic regression | Average precision ↑ | **0.608** | 0.0916 (random picking) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/classification/2_finance_bank_accounts/lesson.ipynb) |
| [Will the next shift underground be dangerous?](1_supervised_learning/classification/3_mining_tremor_warning) | mining | random forest | AUC ↑ | **0.77** | 0.564 (the mine's own ratings) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/classification/3_mining_tremor_warning/lesson.ipynb) |
| [How much will the shop sell in the next 14 days?](1_supervised_learning/forecasting/1_trade_shop_sales) | trade | LSTM (a recurrent network) | Average error ↓ | **2.0%** | 4.9% (same as last week) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/forecasting/1_trade_shop_sales/lesson.ipynb) |
| [What will maize cost in 3 months?](1_supervised_learning/forecasting/2_agriculture_maize_price) | agriculture | gradient boosted trees on past prices | Average mistake 3 months ahead ↓ | **173 TZS per kg** | 126 TZS per kg (the price stays the same) | simple way wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/forecasting/2_agriculture_maize_price/lesson.ipynb) |
| [Can we forecast the price of gold?](1_supervised_learning/forecasting/3_mining_gold_price) | mining | autoregression (AR) | Average mistake one month ahead ↓ | **56.3 dollars** | 57.1 dollars (same as this month) | about the same | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/forecasting/3_mining_gold_price/lesson.ipynb) |
| [How much will a visitor spend in Tanzania?](1_supervised_learning/regression/1_tourism_visitor_spending) | tourism | gradient boosted trees | Average mistake ↓ | **4.83 million TZS** | 7 million TZS (always guess the median) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/regression/1_tourism_visitor_spending/lesson.ipynb) |
| [What should rice cost in a market with no price data?](1_supervised_learning/regression/2_agriculture_crop_prices) | agriculture | random forest | Average mistake in markets never seen ↓ | **230 TZS per kg** | 267 TZS per kg (that month's middle price) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/regression/2_agriculture_crop_prices/lesson.ipynb) |
| [How much will each customer spend in the next 3 months?](1_supervised_learning/regression/3_trade_customer_value) | trade | linear regression | Average mistake per customer ↓ | **603 pounds** | 646 pounds (same as the last 90 days) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/regression/3_trade_customer_value/lesson.ipynb) |
| [Spot strange mobile money transfers](2_unsupervised_learning/anomaly_detection/1_finance_mobile_money_fraud) | finance | isolation forest | Average precision ↑ | **0.869** | 0.039 (flag the biggest amounts) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/anomaly_detection/1_finance_mobile_money_fraud/lesson.ipynb) |
| [Find the typing mistakes in market prices](2_unsupervised_learning/anomaly_detection/2_agriculture_strange_prices) | agriculture | robust distance from the neighbours (Hampel filter) | Planted mistakes found by checking 400 prices ↑ | **93%** | 83.5% (furthest from the crop's average) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/anomaly_detection/2_agriculture_strange_prices/lesson.ipynb) |
| [Notice when a machine stops behaving normally](2_unsupervised_learning/anomaly_detection/3_mining_failing_machines) | mining | distance to the nearest neighbours | AUC ↑ | **0.882** | 0.816 (best single sensor (torque_nm)) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/anomaly_detection/3_mining_failing_machines/lesson.ipynb) |
| [What do people buy together?](2_unsupervised_learning/association_rules/1_trade_basket) | trade | Apriori | Basket has B, when it has A (last 3 months) ↑ | **81.4%** | 0.811% (any basket) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/association_rules/1_trade_basket/lesson.ipynb) |
| [Which travel services are bought together?](2_unsupervised_learning/association_rules/2_tourism_packages) | tourism | Apriori | Has B, when it has A (other half) ↑ | **81.7%** | 64.8% (any package) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/association_rules/2_tourism_packages/lesson.ipynb) |
| [When maize gets dearer, what else does?](2_unsupervised_learning/association_rules/3_agriculture_prices_that_move_together) | agriculture | Apriori | B happens, when A happens (2024-25) ↑ | **41.8%** | 13.6% (any month) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/association_rules/3_agriculture_prices_that_move_together/lesson.ipynb) |
| [What kinds of visitors come to Tanzania?](2_unsupervised_learning/clustering/1_tourism_visitor_groups) | tourism | k-means | Silhouette ↑ | **0.294** | 0.211 (shuffled data) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/clustering/1_tourism_visitor_groups/lesson.ipynb) |
| [Which customers behave alike?](2_unsupervised_learning/clustering/2_trade_customer_groups) | trade | hierarchical clustering | Came back within 90 days ↑ | **85.9%** | 57% (average customer) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/clustering/2_trade_customer_groups/lesson.ipynb) |
| [Can chemistry alone sort rocks into types?](2_unsupervised_learning/clustering/3_mining_rock_types) | mining | Gaussian mixture | Match with the geologists ↑ | **0.529** | -0.00464 (random groups) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/clustering/3_mining_rock_types/lesson.ipynb) |
| [See 30 chemical elements in one picture](2_unsupervised_learning/dimensionality_reduction/1_mining_rock_chemistry) | mining | PCA | Differences kept with 2 columns ↑ | **65.5%** | 60.2% (best 2 elements (Co and Rb)) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/dimensionality_reduction/1_mining_rock_chemistry/lesson.ipynb) |
| [Draw a map of markets using only their prices](2_unsupervised_learning/dimensionality_reduction/2_agriculture_market_map) | agriculture | multidimensional scaling (MDS) | Real distance to the nearest market on the price map ↓ | **338 km** | 534 km (a random market) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/dimensionality_reduction/2_agriculture_market_map/lesson.ipynb) |
| [Shrink a household survey without losing its message](2_unsupervised_learning/dimensionality_reduction/3_finance_household_survey) | finance | truncated SVD on yes/no columns | AUC with 5 columns ↑ | **0.89** | 0.69 (5 original columns at random) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/2_unsupervised_learning/dimensionality_reduction/3_finance_household_survey/lesson.ipynb) |
| [Learn the best room price by trying](3_reinforcement_learning/1_tourism_room_pricing) | tourism | Thompson sampling (a "bandit") | Income per enquiry ↑ | **133 thousand TZS** | 112 thousand TZS (one fixed price (250)) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/3_reinforcement_learning/1_tourism_room_pricing/lesson.ipynb) |
| [Learn when to water a field](3_reinforcement_learning/2_agriculture_irrigation) | agriculture | Q-learning | Reward per season ↑ | **324** | 308 (best simple rule) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/3_reinforcement_learning/2_agriculture_irrigation/lesson.ipynb) |
| [Learn when to restock a shop](3_reinforcement_learning/3_trade_restocking) | trade | policy gradient (a small neural network) | Profit per day ↑ | **6.51** | 6.31 (best tuned rule) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/3_reinforcement_learning/3_trade_restocking/lesson.ipynb) |
| [Teach a small network to write Swahili](4_self_supervised_learning/1_finance_swahili_text_writer) | finance | LSTM (a recurrent network) | Next letter guessed right ↑ | **61%** | 35.2% (most common after the last letter) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/4_self_supervised_learning/1_finance_swahili_text_writer/lesson.ipynb) |
| [Learn what Swahili words mean, without a dictionary](4_self_supervised_learning/2_trade_swahili_word_meanings) | trade | word vectors (word2vec) | Stories sorted correctly with 5 labels per topic ↑ | **69.7%** | 64.2% (word counts only) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/4_self_supervised_learning/2_trade_swahili_word_meanings/lesson.ipynb) |
| [Fill in missing crop prices](4_self_supervised_learning/3_agriculture_fill_missing_prices) | agriculture | masked network (the idea behind BERT) | Typical mistake on hidden prices ↓ | **18.2%** | 19.3% (usual price, adjusted by hand) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/4_self_supervised_learning/3_agriculture_fill_missing_prices/lesson.ipynb) |
| ["Customers like you also bought..."](5_recommendation/1_trade_products) | trade | item-to-item collaborative filtering | Customers who later bought at least 1 of our 10 ↑ | **41.8%** | 28.9% (10 best sellers) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/5_recommendation/1_trade_products/lesson.ipynb) |
| [Which crops suit this soil?](5_recommendation/2_agriculture_crops_for_soil) | agriculture | nearest neighbours on content | Right crop among 3 suggestions ↑ | **100%** | 13.6% (3 random crops) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/5_recommendation/2_agriculture_crops_for_soil/lesson.ipynb) |
| [What should we suggest to this visitor?](5_recommendation/3_tourism_activities) | tourism | learned from similar visitors (naive Bayes) | Real activity among 2 suggestions ↑ | **77.4%** | 69% (2 most popular activities) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/5_recommendation/3_tourism_activities/lesson.ipynb) |
| [Which water pumps should the repair team visit first?](6_ranking/1_agriculture_pumps_to_visit) | agriculture and rural water | pointwise ranking with boosted trees | Broken pumps among the first 20 visits ↑ | **85.7%** | 59% (oldest first) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/6_ranking/1_agriculture_pumps_to_visit/lesson.ipynb) |
| [Which customers should the bank call first?](6_ranking/2_finance_who_to_call) | finance | gradient boosted trees, judged by gain | Yeses found by calling the top 20% ↑ | **47.8%** | 32.7% (earlier buyers first) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/6_ranking/2_finance_who_to_call/lesson.ipynb) |
| [Which machines should the engineer inspect first?](6_ranking/3_mining_machines_to_inspect) | mining | pairwise ranking (RankNet) | NDCG for the first 5 places ↑ | **0.811** | 0.328 (most worn first) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/6_ranking/3_mining_machines_to_inspect/lesson.ipynb) |
<!-- end -->

Scores come from one run each and may shift a little on your computer.

## How each example is organised

```
1_supervised_learning/
  classification/
    1_agriculture_water_pumps/
      lesson.ipynb    the lesson with charts, for Colab
      model.py        the same thing as a plain Python program
```

The name says it all: number, industry, topic. The shared code is in `ml_tz/`: `data.py` downloads and tidies the data, `charts.py` draws, `scoring.py` compares with the simple way.

## Run it on your computer

You need Python 3.10 or newer.

```bash
git clone https://github.com/kingzion24/MACHINRE-LEARNING.git
cd MACHINRE-LEARNING
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

cd 1_supervised_learning/classification/1_agriculture_water_pumps
python model.py                    # prints the scores, saves the charts in output/
```

To change a lesson, edit its `model.py` and run `python tools/build_lessons.py water_pumps` from the main folder. This rebuilds the notebook and the tables. Run `python -m pytest` to check everything.

## Where the data comes from

Files are downloaded on first use from a fixed version and checked. Most are not stored in this repo.

| Data | Real? | From | Original source |
|---|---|---|---|
| Crop prices, 43 markets, 2021-2025 | real | **Tanzania** | Ministry of Industry and Trade, via [EiA2030](https://github.com/EiA2030-ex-ante/Tanzania-Price-Data) |
| 59,400 water points | real | **Tanzania** | Taarifa and the Ministry of Water, via [DrivenData](https://www.drivendata.org/competitions/7) |
| Tourism survey | real | **Tanzania** | National Bureau of Statistics, via [Zindi](https://zindi.africa/competitions/tanzania-tourism-prediction) |
| Financial inclusion survey | real | **Tanzania** | [Zindi](https://zindi.africa/competitions/financial-inclusion-in-africa) |
| Swahili news | real | East Africa | BBC Swahili, via [MasakhaNEWS](https://github.com/masakhane-io/masakhane-news) |
| Gold price | real | world | [World Bank and others](https://github.com/datasets/gold-prices) |
| Shop orders | real | UK | Chen, Sain and Guo (2012), [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail), CC BY 4.0. A trimmed copy is in `datasets/` |
| Bank phone calls | real | Portugal | [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) |
| Mine tremors | real | Poland | [UCI Seismic Bumps](https://archive.ics.uci.edu/dataset/266/seismic+bumps) |
| Gold exploration rock samples | real | Australia | [Five Yamarna Holes](https://github.com/markdlindsay/drilling), Mark Lindsay |
| Shop sales in the RNN lesson | practice set, looks simulated | - | [Kaggle](https://www.kaggle.com/competitions/demand-forecasting-kernels-only) |
| Machine sensors | published, synthetic | - | [AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), S. Matzka |
| Soil and crops | practice set, partly synthetic | India | [Harvestify](https://github.com/Gladiator07/Harvestify) |
| Mobile money, room prices, watering, restocking | **simulated by us** | - | no public data exists, and each lesson says so |

These are lessons, not finished products. Check the terms of each source before you use its data in a business, and always retrain on your own data.
