# 1. Supervised learning

You show the computer examples **with the right answers**. It learns the link between the clues and the answer, and then it can answer for new cases.

Use it when you have past cases where you know what happened.

## Classification: pick a category

*Is this pump broken? Will this customer pay?* Watch out when one answer is rare: a model can be 91% "accurate" and still useless. The bank account lesson shows how.

<!-- table:1_supervised_learning/classification -->
| Example | Industry | Model | Measure | Score | Simple way | Verdict | Colab |
|---|---|---|---|---|---|---|---|
| [Which village water pumps are broken?](classification/1_agriculture_water_pumps) | agriculture and rural water | gradient boosted trees | Pumps judged correctly ↑ | **78.1%** | 54.3% (always say 'working') | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/classification/1_agriculture_water_pumps/lesson.ipynb) |
| [Who is likely to have a bank account?](classification/2_finance_bank_accounts) | finance | logistic regression | Average precision ↑ | **0.608** | 0.0916 (random picking) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/classification/2_finance_bank_accounts/lesson.ipynb) |
| [Will the next shift underground be dangerous?](classification/3_mining_tremor_warning) | mining | random forest | AUC ↑ | **0.77** | 0.564 (the mine's own ratings) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/classification/3_mining_tremor_warning/lesson.ipynb) |
<!-- end -->

## Regression: predict a number

*How much will this visitor spend?* The big question is how you test. The crop price lesson shows how the same model can look good or honest.

<!-- table:1_supervised_learning/regression -->
| Example | Industry | Model | Measure | Score | Simple way | Verdict | Colab |
|---|---|---|---|---|---|---|---|
| [How much will a visitor spend in Tanzania?](regression/1_tourism_visitor_spending) | tourism | gradient boosted trees | Average mistake ↓ | **4.83 million TZS** | 7 million TZS (always guess the median) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/regression/1_tourism_visitor_spending/lesson.ipynb) |
| [What should rice cost in a market with no price data?](regression/2_agriculture_crop_prices) | agriculture | random forest | Average mistake in markets never seen ↓ | **230 TZS per kg** | 267 TZS per kg (that month's middle price) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/regression/2_agriculture_crop_prices/lesson.ipynb) |
| [How much will each customer spend in the next 3 months?](regression/3_trade_customer_value) | trade | linear regression | Average mistake per customer ↓ | **603 pounds** | 646 pounds (same as the last 90 days) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/regression/3_trade_customer_value/lesson.ipynb) |
<!-- end -->

## Forecasting: predict a number in the future

Regression over time. Never mix past and future when you test, and always compare with "it stays the same". Two of these three models fail to beat that, and their lessons explain why.

<!-- table:1_supervised_learning/forecasting -->
| Example | Industry | Model | Measure | Score | Simple way | Verdict | Colab |
|---|---|---|---|---|---|---|---|
| [How much will the shop sell in the next 14 days?](forecasting/1_trade_shop_sales) | trade | LSTM (a recurrent network) | Average error ↓ | **2.0%** | 4.9% (same as last week) | model wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/forecasting/1_trade_shop_sales/lesson.ipynb) |
| [What will maize cost in 3 months?](forecasting/2_agriculture_maize_price) | agriculture | gradient boosted trees on past prices | Average mistake 3 months ahead ↓ | **173 TZS per kg** | 126 TZS per kg (the price stays the same) | simple way wins | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/forecasting/2_agriculture_maize_price/lesson.ipynb) |
| [Can we forecast the price of gold?](forecasting/3_mining_gold_price) | mining | autoregression (AR) | Average mistake one month ahead ↓ | **56.3 dollars** | 57.1 dollars (same as this month) | about the same | [open](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/forecasting/3_mining_gold_price/lesson.ipynb) |
<!-- end -->
