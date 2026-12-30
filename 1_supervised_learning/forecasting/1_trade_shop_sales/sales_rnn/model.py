"""The recurrent network, plus the simple baseline it has to beat."""

import torch
from torch import nn

from .data import HORIZON, N_FEATURES, WEEK

CELLS = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}


def same_as_last_week(x: torch.Tensor, horizon: int) -> torch.Tensor:
    """Baseline: next Monday sells what last Monday sold, and so on."""
    last_week = x[:, -WEEK:, 0]
    repeats = -(-horizon // WEEK)  # round up
    return last_week.repeat(1, repeats)[:, :horizon]


class SalesRNN(nn.Module):
    """Read the past one day at a time, then predict all future days at once.

    The recurrent layer keeps a small memory (the hidden state) and updates it every day.
    After the last day, that memory is a summary of the whole window, and a linear layer
    turns it into the forecast.

    The network predicts a *correction* to "same as last week". That gives it the weekly
    pattern for free, so it only has to learn what will be different.
    """

    def __init__(self, cell: str = "lstm", hidden: int = 64, horizon: int = HORIZON):
        super().__init__()
        self.settings = {"cell": cell, "hidden": hidden, "horizon": horizon}
        self.horizon = horizon
        self.recurrent = CELLS[cell](N_FEATURES, hidden, batch_first=True)
        self.head = nn.Linear(hidden, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, past days, features) -> (batch, future days)"""
        memory, _ = self.recurrent(x)
        return same_as_last_week(x, self.horizon) + self.head(memory[:, -1])
