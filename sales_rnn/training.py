"""Train, score, save and use the model."""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import LOOKBACK, WEEK, calendar, make_input
from .model import SalesRNN, same_as_last_week


def as_tensors(dataset):
    """Load a whole split at once. It is small, and this is much faster than one by one."""
    return next(iter(DataLoader(dataset, batch_size=len(dataset))))


def train(train_set, val_set, cell="lstm", hidden=64, epochs=40, patience=8, lr=3e-3,
          batch_size=128, seed=0, verbose=True):
    """Fit a model and return it with its loss history.

    After each pass over the training data (an epoch) we score the validation period.
    We keep the version that scored best there and stop once it no longer improves.
    """
    torch.manual_seed(seed)
    x, y, _ = as_tensors(train_set)
    val_x, val_y, _ = as_tensors(val_set)
    model = SalesRNN(cell, hidden, horizon=y.shape[1])
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.L1Loss()  # average absolute error

    history, best_loss, best_weights, waited = [], float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch in torch.randperm(len(x)).split(batch_size):
            loss = loss_fn(model(x[batch]), y[batch])
            optimiser.zero_grad()
            loss.backward()  # backpropagation through time: errors flow back day by day
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # stops exploding gradients
            optimiser.step()
            total += loss.item() * len(batch)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(val_x), val_y).item()
        history.append({"epoch": epoch, "train": total / len(x), "validation": val_loss})
        if verbose:
            print(f"epoch {epoch:2d}  train {total / len(x):.4f}  validation {val_loss:.4f}")

        if val_loss < best_loss:
            best_loss, waited = val_loss, 0
            best_weights = copy.deepcopy(model.state_dict())
        else:
            waited += 1
            if waited == patience:
                break

    model.load_state_dict(best_weights)
    return model, pd.DataFrame(history)


def wape(actual, predicted) -> float:
    """Total error as a percentage of total sales. 5 means "off by 5% on a typical day"."""
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    return float(100 * np.abs(actual - predicted).sum() / np.abs(actual).sum())


@torch.no_grad()
def predict_split(model, dataset) -> dict[str, np.ndarray]:
    """Actual sales, model forecast and baseline forecast for a split, in real units."""
    x, y, scale = as_tensors(dataset)
    scale = scale[:, None]

    def real_units(z):
        return ((z + 1) * scale).clamp(min=0).numpy()

    model.eval()
    return {
        "actual": real_units(y),
        "model": real_units(model(x)),
        "last_week": real_units(same_as_last_week(x, y.shape[1])),
    }


@torch.no_grad()
def forecast(model, sales: pd.Series, lookback: int = LOOKBACK) -> pd.Series:
    """Predict the days straight after the end of `sales`."""
    if len(sales) < max(lookback, WEEK):
        raise ValueError(f"Need at least {lookback} days of sales, got {len(sales)}.")
    past = sales.iloc[-lookback:]
    x, scale = make_input(past.to_numpy(float), calendar(past.index))
    model.eval()
    prediction = (model(torch.from_numpy(x)[None])[0].numpy() + 1) * scale
    dates = pd.date_range(sales.index[-1] + pd.Timedelta(days=1), periods=model.horizon)
    return pd.Series(prediction.clip(min=0), index=dates, name="forecast")


def influence_of_past_days(model, dataset) -> np.ndarray:
    """How strongly the network's correction reacts to a small change in each past day."""
    x, _, _ = as_tensors(dataset)
    x.requires_grad_()
    memory, _ = model.recurrent(x)
    model.head(memory[:, -1]).abs().sum().backward()
    return x.grad[:, :, 0].abs().mean(0).numpy()


def save(model, path, lookback: int = LOOKBACK) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"settings": model.settings, "lookback": lookback,
                "weights": model.state_dict()}, path)


def load(path) -> tuple[SalesRNN, int]:
    """Return the saved model and the number of past days it expects."""
    saved = torch.load(path, weights_only=True)
    model = SalesRNN(**saved["settings"])
    model.load_state_dict(saved["weights"])
    return model.eval(), saved["lookback"]
