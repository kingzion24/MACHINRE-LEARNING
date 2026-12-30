# 1. Supervised learning

You show the computer examples **with the right answers**. It learns the link between the clues and the answer, and then it can answer for new cases.

Use it when you have past cases where you know what happened.

## Classification: pick a category

*Is this pump broken? Will this customer pay?* Watch out when one answer is rare: a model can be 91% "accurate" and still useless. The bank account lesson shows how.

<!-- table:1_supervised_learning/classification -->
| Lesson (opens in Colab) | Industry | Model | Score, and the simple way | Result |
|---|---|---|---|---|
| [Which village water pumps are broken?](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/classification/1_agriculture_water_pumps/lesson.ipynb) ([files](classification/1_agriculture_water_pumps)) | agriculture | gradient boosted trees | Pumps judged correctly ↑: **78.1%** or 54.3% (always say 'working') | ✅ wins |
| [Who is likely to have a bank account?](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/classification/2_finance_bank_accounts/lesson.ipynb) ([files](classification/2_finance_bank_accounts)) | finance | logistic regression | Average precision ↑: **0.608** or 0.0916 (random picking) | ✅ wins |
| [Will the next shift underground be dangerous?](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/classification/3_mining_tremor_warning/lesson.ipynb) ([files](classification/3_mining_tremor_warning)) | mining | random forest | AUC ↑: **0.77** or 0.564 (the mine's own ratings) | ✅ wins |
<!-- end -->

## Regression: predict a number

*How much will this visitor spend?* The big question is how you test. The crop price lesson shows how the same model can look good or honest.

<!-- table:1_supervised_learning/regression -->
| Lesson (opens in Colab) | Industry | Model | Score, and the simple way | Result |
|---|---|---|---|---|
| [How much will a visitor spend in Tanzania?](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/regression/1_tourism_visitor_spending/lesson.ipynb) ([files](regression/1_tourism_visitor_spending)) | tourism | gradient boosted trees | Average mistake ↓: **4.83 million TZS** or 7 million TZS (always guess the median) | ✅ wins |
| [What should rice cost in a market with no price data?](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/regression/2_agriculture_crop_prices/lesson.ipynb) ([files](regression/2_agriculture_crop_prices)) | agriculture | random forest | Average mistake in markets never seen ↓: **230 TZS per kg** or 267 TZS per kg (that month's middle price) | ✅ wins |
| [How much will each customer spend in the next 3 months?](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/regression/3_trade_customer_value/lesson.ipynb) ([files](regression/3_trade_customer_value)) | trade | linear regression | Average mistake per customer ↓: **603 pounds** or 646 pounds (same as the last 90 days) | ✅ wins |
<!-- end -->

## Forecasting: predict a number in the future

Regression over time. Never mix past and future when you test, and always compare with "it stays the same". Two of these three models fail to beat that, and their lessons explain why.

<!-- table:1_supervised_learning/forecasting -->
| Lesson (opens in Colab) | Industry | Model | Score, and the simple way | Result |
|---|---|---|---|---|
| [How much will the shop sell in the next 14 days?](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/forecasting/1_trade_shop_sales/lesson.ipynb) ([files](forecasting/1_trade_shop_sales)) | trade | LSTM (a recurrent network) | Average error ↓: **2.0%** or 4.9% (same as last week) | ✅ wins |
| [What will maize cost in 3 months?](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/forecasting/2_agriculture_maize_price/lesson.ipynb) ([files](forecasting/2_agriculture_maize_price)) | agriculture | gradient boosted trees on past prices | Average mistake 3 months ahead ↓: **173 TZS per kg** or 126 TZS per kg (the price stays the same) | ❌ loses |
| [Can we forecast the price of gold?](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/forecasting/3_mining_gold_price/lesson.ipynb) ([files](forecasting/3_mining_gold_price)) | mining | autoregression (AR) | Average mistake one month ahead ↓: **56.3 dollars** or 57.1 dollars (same as this month) | ➖ draws |
<!-- end -->
