"""Association rules between pairs of items, using the Apriori idea."""

import numpy as np
import pandas as pd


def yes_no_table(baskets: pd.Series, min_support: float = 0.0, columns=None) -> pd.DataFrame:
    """One row per basket, one True/False column per item. Rare items are dropped first."""
    if columns is None:
        share = baskets.explode().value_counts() / len(baskets)
        columns = share[share >= min_support].index
    position = {item: i for i, item in enumerate(columns)}
    table = np.zeros((len(baskets), len(position)), dtype=bool)
    for row, basket in enumerate(baskets):
        for item in basket:
            if item in position:
                table[row, position[item]] = True
    return pd.DataFrame(table, index=baskets.index, columns=list(position))


def find_rules(table: pd.DataFrame, min_support: float, min_confidence: float) -> pd.DataFrame:
    """Return every rule "if A, then B" that is common and reliable enough, strongest lift first."""
    alone = table.mean()
    # Apriori: a pair can't be common unless both of its items are.
    common = alone.index[alone >= min_support]
    values = table[common].to_numpy(np.float32)
    together = values.T @ values / len(values)

    rules = []
    for i, first in enumerate(common):
        for j, second in enumerate(common):
            if i == j or together[i, j] < min_support:
                continue
            confidence = together[i, j] / alone[first]
            if confidence >= min_confidence:
                rules.append({"if": first, "then": second, "support": together[i, j],
                              "confidence": confidence, "lift": confidence / alone[second]})
    columns = ["if", "then", "support", "confidence", "lift"]
    return pd.DataFrame(rules, columns=columns).sort_values(
        ["lift", "confidence"], ascending=False, ignore_index=True)
