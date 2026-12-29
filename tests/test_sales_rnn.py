import numpy as np
import pandas as pd
import pytest
import torch

from sales_rnn.data import SalesWindows, load_sales, make_input, make_splits, split_dates
from sales_rnn.model import CELLS, SalesRNN, same_as_last_week
from sales_rnn.training import forecast, load, save, train, wape


def fake_store(days=400, level=100.0):
    """Weekly pattern plus slow growth, so there is something to learn."""
    dates = pd.date_range("2024-01-01", periods=days)
    values = level * (1 + 0.3 * (dates.dayofweek >= 5) + np.arange(days) / days)
    return pd.Series(np.asarray(values, float), index=dates)


def test_csv_adds_up_rows_and_fills_missing_days(tmp_path):
    path = tmp_path / "sales.csv"
    path.write_text("Date,Sales\n2024-01-01 09:15,10\n2024-01-01 17:40,5\n2024-01-03,7\n")
    assert load_sales(path)["all"].tolist() == [15, 0, 7]


def test_day_comes_before_month_in_slash_dates(tmp_path):
    path = tmp_path / "sales.csv"
    path.write_text("date,sales\n03/04/2024,1\n04/04/2024,2\n")
    assert load_sales(path)["all"].index[0] == pd.Timestamp("2024-04-03")


def test_unclear_dates_are_refused(tmp_path):
    path = tmp_path / "sales.csv"
    path.write_text("date,sales\n01/31/2024,1\n02/01/2024,2\n")
    with pytest.raises(ValueError, match="Every date"):
        load_sales(path)


def test_csv_with_missing_column_is_refused(tmp_path):
    path = tmp_path / "sales.csv"
    path.write_text("date,amount\n2024-01-01,10\n")
    with pytest.raises(ValueError, match="sales"):
        load_sales(path)


def test_window_lines_up_past_and_future():
    sales = fake_store()
    windows = SalesWindows(sales, sales.index[0], sales.index[-1], lookback=28, horizon=14)
    x, y, scale = windows[5]
    np.testing.assert_allclose((x[:, 0] + 1) * scale, sales.iloc[5:33], rtol=1e-5)
    np.testing.assert_allclose((y + 1) * scale, sales.iloc[33:47], rtol=1e-5)


def test_changing_the_future_does_not_change_the_input():
    sales = fake_store()
    changed = sales.copy()
    changed.iloc[33:] *= 50
    ends = sales.index[0], sales.index[-1]
    assert torch.equal(SalesWindows(sales, *ends, 28, 14)[5][0],
                       SalesWindows(changed, *ends, 28, 14)[5][0])


def test_no_predicted_day_is_shared_between_splits():
    stores = {"a": fake_store()}
    _, val_start, test_start, _ = split_dates(stores)
    predicted = []
    for split in make_splits(stores):
        windows = split.datasets[0]
        predicted.append({windows.dates[d + h] for d in windows.days for h in range(14)})
    assert not predicted[0] & predicted[1] and not predicted[1] & predicted[2]
    assert max(predicted[0]) < val_start <= min(predicted[1])
    assert max(predicted[1]) < test_start <= min(predicted[2])


def test_baseline_repeats_last_week():
    x = torch.zeros(1, 28, 5)
    x[0, :, 0] = torch.arange(28)
    assert same_as_last_week(x, 14)[0].tolist() == [21, 22, 23, 24, 25, 26, 27] * 2


@pytest.mark.parametrize("cell", CELLS)
def test_every_cell_gives_one_value_per_future_day(cell):
    assert SalesRNN(cell, hidden=8)(torch.zeros(3, 28, 5)).shape == (3, 14)


def test_forecast_grows_with_store_size():
    model = SalesRNN(hidden=8)
    small = forecast(model, fake_store(level=10))
    np.testing.assert_allclose(forecast(model, fake_store(level=1000)), small * 100, rtol=1e-3)


def test_forecast_starts_the_day_after_the_history():
    sales = fake_store()
    result = forecast(SalesRNN(hidden=8), sales)
    assert result.index[0] == sales.index[-1] + pd.Timedelta(days=1) and len(result) == 14


def test_forecast_needs_enough_history():
    with pytest.raises(ValueError, match="28 days"):
        forecast(SalesRNN(hidden=8), fake_store(days=20))


def test_training_improves_and_saved_model_is_identical(tmp_path):
    train_set, val_set, _ = make_splits({"a": fake_store()})
    model, history = train(train_set, val_set, hidden=8, epochs=5, verbose=False)
    assert history["validation"].min() < history["validation"].iloc[0]
    save(model, tmp_path / "m.pt")
    loaded, lookback = load(tmp_path / "m.pt")
    assert lookback == 28
    pd.testing.assert_series_equal(forecast(model, fake_store()), forecast(loaded, fake_store()))


def test_store_with_no_sales_does_not_crash():
    x, _ = make_input(np.zeros(28), np.zeros((28, 4)))
    assert np.isfinite(x).all()


def test_wape():
    assert wape([100, 100], [90, 110]) == pytest.approx(10)
