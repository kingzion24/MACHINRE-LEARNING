# Sales prediction with an RNN

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kingzion24/MACHINRE-LEARNING/blob/main/1_supervised_learning/forecasting/1_trade_shop_sales/lesson.ipynb)

This tool reads the last 28 days of a store's sales and predicts the next 14. It uses a recurrent neural network built with PyTorch.

**New to RNNs? Start with the notebook.** Click the Colab button above. It explains every step with charts and needs nothing installed.

![Forecast against actual sales](docs/forecast.png)

## Results

Average error on the newest 15% of the data, which was never used in training:

| Forecast | Error |
|---|---|
| LSTM (default) | 2.0% |
| GRU | 2.0% |
| Plain RNN | 2.2% |
| Same as last week | 4.9% |

These come from one training run each, so small gaps between the networks mean little.

The practice data is five years of daily sales for 10 stores, from Kaggle's [Store Item Demand Forecasting Challenge](https://www.kaggle.com/competitions/demand-forecasting-kernels-only). It is very regular and looks simulated. **Expect larger errors on real sales.** The data is downloaded on first use and is not stored in this repo.

## Run it on your computer

You need Python 3.10 or newer.

```bash
git clone https://github.com/kingzion24/MACHINRE-LEARNING.git
cd MACHINRE-LEARNING
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cd 1_supervised_learning/forecasting/1_trade_shop_sales

sales-rnn train                # trains, reports the error, saves the model
sales-rnn forecast --store 1   # prints the next 14 days
python -m pytest .             # runs the tests
```

## Use your own sales

Make a CSV like this. The `store` column is optional, and rows for the same day are added up.

```
date,store,sales
2024-01-31,Kariakoo,120
2024-01-31,Mbezi,85
```

```bash
sales-rnn train --csv my_sales.csv --model models/mine.pt
sales-rnn forecast --csv my_sales.csv --model models/mine.pt
```

Training compares the network with "same as last week" and warns you if it isn't better.

Know the limits:

- About 100 days is the minimum. With less than a year, it can't learn a yearly rhythm.
- Dates must be `2024-01-31` or `31/01/2024`.
- Days with no rows count as zero sales.
- It knows nothing about prices, promotions, public holidays or empty shelves.
- Git ignores `data/` and `models/`. Keep private sales files in `data/` so they are not published.

## What is where

| Path | What it does |
|---|---|
| `lesson.ipynb` | the lesson, with charts |
| `sales_rnn/data.py` | loads sales and cuts them into examples |
| `sales_rnn/model.py` | the network and the simple baseline |
| `sales_rnn/training.py` | training, scoring, forecasting, saving |
| `sales_rnn/plots.py` | the charts |
| `sales_rnn/cli.py` | the `sales-rnn` command |
| `test_sales_rnn.py` | automatic checks |
