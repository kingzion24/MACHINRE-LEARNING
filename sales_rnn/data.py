"""Load daily sales and cut them into (past, future) examples the network can learn from."""

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, Dataset

WEEK = 7
LOOKBACK = 28  # days of history the network reads
HORIZON = 14  # days it predicts

DATA_PATH = Path("data") / "store_sales.csv"
DATA_URL = "https://raw.githubusercontent.com/skforecast/skforecast-datasets/main/data/store_sales.csv"
DATA_SHA256 = "038f25690a65149c94f86ddd3deceda20c037a5cfd754cafdfc539a72992f2ed"


def download(path: Path = DATA_PATH) -> Path:
    """Fetch the practice dataset once, and check it is the file the results were made with."""
    path = Path(path)
    if not path.exists():
        print(f"Downloading {DATA_URL}")
        with urllib.request.urlopen(DATA_URL, timeout=120) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != DATA_SHA256:
            raise RuntimeError("The downloaded file does not match the expected checksum.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return path


def parse_dates(column: pd.Series) -> pd.Series:
    """Accept 2024-01-31 or 31/01/2024, with or without a time. Never guess day vs month."""
    day = column.astype("string").str.strip().str.split(r"[ T]", regex=True).str[0]
    for style in ("%Y-%m-%d", "%d/%m/%Y"):
        dates = pd.to_datetime(day, format=style, errors="coerce")
        if dates.notna().all():
            return dates
    raise ValueError("Every date must be written like 2024-01-31, or every date like 31/01/2024.")


def load_sales(csv: str | Path | None = None) -> dict[str, pd.Series]:
    """Read a CSV into one daily sales series per store.

    The CSV needs a `date` column (2024-01-31 or 31/01/2024) and a `sales` column. A `store` column is optional.
    Several rows for the same day are added up, so a list of single sales works too.
    Days with no rows count as zero sales.
    """
    table = pd.read_csv(csv or download())
    table.columns = table.columns.str.strip().str.lower()
    missing = {"date", "sales"} - set(table.columns)
    if missing:
        raise ValueError(f"The CSV is missing these columns: {', '.join(sorted(missing))}")
    if "store" not in table:
        table["store"] = "all"
    table["date"] = parse_dates(table["date"])
    table["sales"] = pd.to_numeric(table["sales"])
    if table[["date", "sales", "store"]].isna().any().any():
        raise ValueError("The CSV has empty cells in date, sales or store.")

    last_day = table["date"].max()
    stores = {}
    for name, rows in table.groupby("store"):
        daily = rows.groupby("date")["sales"].sum()
        every_day = pd.date_range(daily.index.min(), last_day, freq="D")
        stores[str(name)] = daily.reindex(every_day, fill_value=0).astype(float)
    return stores


def calendar(dates: pd.DatetimeIndex) -> np.ndarray:
    """Place weekday and day-of-year on circles, so Sunday is next to Monday."""
    week = 2 * np.pi * dates.dayofweek.to_numpy() / 7
    year = 2 * np.pi * dates.dayofyear.to_numpy() / 365.25
    return np.stack([np.sin(week), np.cos(week), np.sin(year), np.cos(year)], axis=1)


N_FEATURES = 1 + 4  # sales + calendar


def make_input(past: np.ndarray, past_calendar: np.ndarray) -> tuple[np.ndarray, float]:
    """Scale a window by its own average, so small and large stores look alike.

    A value of 0.2 means "20% above this store's recent average". Only the past is used
    for the average, so nothing about the future leaks in.
    """
    scale = max(float(past.mean()), 1e-6)
    return np.column_stack([past / scale - 1, past_calendar]).astype(np.float32), scale


class SalesWindows(Dataset):
    """Every item is (past days, future days, scale), one item per possible forecast date.

    `start` and `stop` limit the days being *predicted*. The past may reach back before
    `start`, because on forecast day you really do know the days before it.
    """

    def __init__(self, sales: pd.Series, start, stop, lookback=LOOKBACK, horizon=HORIZON):
        self.values = sales.to_numpy(float)
        self.calendar = calendar(sales.index)
        self.dates = sales.index
        self.lookback, self.horizon = lookback, horizon
        first = max(int(sales.index.searchsorted(pd.Timestamp(start))), lookback)
        end = int(sales.index.searchsorted(pd.Timestamp(stop)))
        # Skip windows with no sales at all: there is no average to scale by.
        self.days = [
            day for day in range(first, end - horizon + 1)
            if self.values[day - lookback : day].sum() > 0
        ]

    def __len__(self) -> int:
        return len(self.days)

    def __getitem__(self, i: int):
        day = self.days[i]
        past = slice(day - self.lookback, day)
        x, scale = make_input(self.values[past], self.calendar[past])
        y = (self.values[day : day + self.horizon] / scale - 1).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y), np.float32(scale)


def split_dates(stores: dict[str, pd.Series], train=0.70, val=0.15):
    """Cut the calendar into past / middle / future. Never shuffle dates between them."""
    first = min(s.index[0] for s in stores.values())
    last = max(s.index[-1] for s in stores.values()) + pd.Timedelta(days=1)
    n_days = (last - first).days
    cuts = [first + pd.Timedelta(days=int(n_days * share)) for share in (train, train + val)]
    return first, cuts[0], cuts[1], last


def make_splits(stores: dict[str, pd.Series], lookback=LOOKBACK, horizon=HORIZON):
    """Return train, validation and test examples from all stores together."""
    first, val_start, test_start, end = split_dates(stores)
    splits = []
    for start, stop in [(first, val_start), (val_start, test_start), (test_start, end)]:
        parts = [SalesWindows(s, start, stop, lookback, horizon) for s in stores.values()]
        parts = [p for p in parts if len(p)]
        if not parts:
            raise ValueError(
                "Not enough history to train on. About 100 days is the minimum, "
                "and two years or more is much better."
            )
        splits.append(ConcatDataset(parts))
    return splits
