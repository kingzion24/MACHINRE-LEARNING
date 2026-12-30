"""Command line: `sales-rnn train` and `sales-rnn forecast`."""

import argparse
import sys

from .data import LOOKBACK, load_sales, make_splits
from .model import CELLS
from .training import forecast, load, predict_split, save, train, wape


def run_train(args):
    stores = load_sales(args.csv)
    print(f"{len(stores)} store(s), up to {max(map(len, stores.values()))} days each")
    train_set, val_set, test_set = make_splits(stores)
    model, _ = train(train_set, val_set, cell=args.cell, epochs=args.epochs)
    result = predict_split(model, test_set)
    model_error = wape(result["actual"], result["model"])
    simple_error = wape(result["actual"], result["last_week"])
    print("\nAverage error on the most recent 15% of the calendar, never used in training:")
    print(f"  this model         {model_error:.1f}%")
    print(f"  same as last week  {simple_error:.1f}%")
    if model_error >= simple_error:
        print("The model is not better than copying last week. Do not rely on it yet.")
    save(model, args.model, LOOKBACK)
    print(f"Saved to {args.model}")


def run_forecast(args):
    stores = load_sales(args.csv)
    if args.store and args.store not in stores:
        raise ValueError(f"No store named {args.store!r}. Choose from: {', '.join(stores)}")
    model, lookback = load(args.model)
    names = [args.store] if args.store else list(stores)
    print("store,date,forecast")
    for name in names:
        for date, value in forecast(model, stores[name], lookback).items():
            print(f"{name},{date.date()},{value:.0f}")


def main():
    parser = argparse.ArgumentParser(prog="sales-rnn", description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, run, text in [
        ("train", run_train, "train a model and report its error"),
        ("forecast", run_forecast, "predict the next 14 days"),
    ]:
        command = commands.add_parser(name, help=text)
        command.set_defaults(run=run)
        command.add_argument("--csv", help="your sales file (default: the practice dataset)")
        command.add_argument("--model", default="models/sales.pt", help="where the model is saved")
        if name == "train":
            command.add_argument("--cell", choices=CELLS, default="lstm")
            command.add_argument("--epochs", type=int, default=40)
        else:
            command.add_argument("--store", help="only this store")
    args = parser.parse_args()
    try:
        args.run(args)
    except (ValueError, FileNotFoundError) as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
