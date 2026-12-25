"""Turn YooChoose clicks into next-click retrieval examples with a time-based split."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MAX_HISTORY = 10
PAD = 0


@dataclass
class Examples:
    """One row per predicted click. Item 0 is padding, and in targets it means "unseen in training"."""

    history: np.ndarray  # [n, MAX_HISTORY], most recent click first
    target: np.ndarray  # [n]
    session: np.ndarray  # [n]


def load_clicks(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        header=None,
        names=["session", "ts", "item", "category"],
        dtype={"session": "int64", "item": "int64", "category": "string"},
    )
    frame["ts"] = pd.to_datetime(frame["ts"].str.slice(0, 19))
    return frame


def clean_sessions(clicks: pd.DataFrame) -> pd.DataFrame:
    """Order clicks, collapse consecutive repeats of an item, and drop single-click sessions.

    Repeats are page reloads. Keeping them would reward a model for recommending
    the item the shopper is already looking at.
    """
    clicks = clicks.sort_values(["session", "ts"], kind="stable")
    repeat = (clicks["item"] == clicks["item"].shift()) & (clicks["session"] == clicks["session"].shift())
    clicks = clicks[~repeat]
    return clicks[clicks.groupby("session")["item"].transform("size") > 1].reset_index(drop=True)


def split_by_time(clicks: pd.DataFrame, start: str, cut: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit on sessions that finish inside [start, cut) and evaluate on sessions inside [cut, end).

    Sessions that cross the cut are dropped so no future click reaches training.
    """
    first = clicks.groupby("session")["ts"].transform("min")
    last = clicks.groupby("session")["ts"].transform("max")
    start_ts, cut_ts, end_ts = pd.Timestamp(start), pd.Timestamp(cut), pd.Timestamp(end)
    return (
        clicks[(first >= start_ts) & (last < cut_ts)].reset_index(drop=True),
        clicks[(first >= cut_ts) & (last < end_ts)].reset_index(drop=True),
    )


def build_vocabulary(train: pd.DataFrame, min_count: int = 5) -> dict[int, int]:
    counts = train["item"].value_counts()
    return {int(item): index + 1 for index, item in enumerate(sorted(counts[counts >= min_count].index))}


def item_categories(train: pd.DataFrame, vocabulary: dict[int, int]) -> np.ndarray:
    """Most frequent numbered category per item in training, or 0 when it never has one."""
    numbered = train[train["category"].isin([str(value) for value in range(1, 13)])]
    categories = np.zeros(len(vocabulary) + 1, dtype=np.int64)
    if len(numbered):
        modes = numbered.groupby(["item", "category"]).size().sort_values().reset_index().drop_duplicates("item", keep="last")
        for item, category in zip(modes["item"], modes["category"]):
            if int(item) in vocabulary:
                categories[vocabulary[int(item)]] = int(category)
    return categories


def build_examples(clicks: pd.DataFrame, vocabulary: dict[int, int], keep_unseen_targets: bool) -> Examples:
    """Predict every click after the first from the clicks before it.

    Evaluation keeps targets that were never seen in training and counts them as misses.
    """
    items = clicks["item"].map(vocabulary).fillna(PAD).to_numpy(dtype=np.int64)
    sessions = clicks["session"].to_numpy()
    history = np.zeros((len(items), MAX_HISTORY), dtype=np.int64)
    for lag in range(1, MAX_HISTORY + 1):
        same = sessions[lag:] == sessions[:-lag]
        history[lag:, lag - 1] = np.where(same, items[:-lag], PAD)
    has_previous = np.zeros(len(items), dtype=bool)
    has_previous[1:] = sessions[1:] == sessions[:-1]
    keep = has_previous if keep_unseen_targets else has_previous & (items != PAD) & (history != PAD).any(axis=1)
    return Examples(history[keep], items[keep], sessions[keep])
