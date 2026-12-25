from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.session_data import PAD, build_examples, build_vocabulary, clean_sessions, item_categories, split_by_time
from src.session_metrics import paired_difference, rank_targets, summarize
from src.session_models import ItemKNN, incidence, softmax_loss, train_two_tower


def make_clicks(rows):
    frame = pd.DataFrame(rows, columns=["session", "ts", "item", "category"])
    frame["ts"] = pd.to_datetime(frame["ts"])
    return frame


def test_clean_sessions_orders_clicks_and_collapses_reloads():
    clicks = make_clicks([(1, "2014-09-01 10:02", 20, "S"), (1, "2014-09-01 10:00", 10, "S"), (1, "2014-09-01 10:01", 10, "S"),
                          (2, "2014-09-01 10:00", 30, "S"), (2, "2014-09-01 10:01", 30, "S")])
    cleaned = clean_sessions(clicks)
    assert cleaned["session"].tolist() == [1, 1]
    assert cleaned["item"].tolist() == [10, 20]


def test_split_drops_sessions_that_cross_the_cut():
    clicks = make_clicks([(1, "2014-09-01", 1, "S"), (1, "2014-09-01", 2, "S"), (2, "2014-09-01", 1, "S"), (2, "2014-09-03", 2, "S"),
                          (3, "2014-09-02", 1, "S"), (3, "2014-09-02", 2, "S")])
    train, test = split_by_time(clicks, "2014-09-01", "2014-09-02", "2014-09-04")
    assert set(train["session"]) == {1}
    assert set(test["session"]) == {3}


def test_history_is_most_recent_first_and_never_contains_the_future():
    clicks = make_clicks([(1, "2014-09-01", 10, "S"), (1, "2014-09-02", 20, "S"), (1, "2014-09-03", 30, "S"), (2, "2014-09-01", 30, "S"), (2, "2014-09-02", 99, "S")])
    examples = build_examples(clicks, {10: 1, 20: 2, 30: 3}, keep_unseen_targets=True)
    assert examples.history[:, :3].tolist() == [[1, 0, 0], [2, 1, 0], [3, 0, 0]]
    assert examples.target.tolist() == [2, 3, PAD]
    assert len(build_examples(clicks, {10: 1, 20: 2, 30: 3}, keep_unseen_targets=False).target) == 2


def test_vocabulary_and_categories_use_training_counts():
    clicks = make_clicks([(1, "2014-09-01", 10, "S"), (1, "2014-09-01", 10, "3"), (1, "2014-09-01", 10, "3"), (1, "2014-09-01", 20, "5")])
    vocabulary = build_vocabulary(clicks, min_count=2)
    assert vocabulary == {10: 1}
    assert item_categories(clicks, vocabulary).tolist() == [0, 3]


class FixedScores:
    def __init__(self, scores):
        self.scores = np.asarray(scores, dtype="float32")

    def score(self, examples):
        return np.tile(self.scores, (len(examples.target), 1))


def test_ranks_count_ties_against_the_model_and_unseen_targets_as_misses():
    scores = np.zeros(150, dtype="float32")
    scores[[1, 2, 3]] = [5.0, 4.0, 4.0]
    scores[PAD] = -np.inf
    clicks = make_clicks([(1, "2014-09-01", 9, "S"), (1, "2014-09-02", 1, "S"), (1, "2014-09-03", 2, "S"), (1, "2014-09-04", 77, "S")])
    examples = build_examples(clicks, {9: 9, 1: 1, 2: 2}, keep_unseen_targets=True)
    ranks, coverage = rank_targets(FixedScores(scores), examples, 150)
    assert ranks.tolist() == [1.0, 3.0, np.inf]
    assert summarize(ranks, coverage)["recall@20"] == pytest.approx(2 / 3)


def test_paired_difference_is_zero_for_identical_models():
    ranks = np.array([1.0, 50.0, np.inf])
    result = paired_difference(ranks, ranks, np.array([1, 1, 2]), k=20, draws=20)
    assert result == {"difference": 0.0, "low": 0.0, "high": 0.0}


def synthetic_clicks():
    """Items come in pairs: a click on an even item is always followed by the next odd one."""
    rng = np.random.default_rng(0)
    rows = []
    for session in range(2000):
        first = 2 * int(rng.integers(1, 100))
        rows += [(session, "2014-09-01 10:00", first, "1"), (session, "2014-09-01 10:01", first + 1, "1")]
    return make_clicks(rows)


@pytest.mark.parametrize("objective", ["bce", "softmax", "softmax_logq"])
def test_two_tower_learns_item_pairs(objective):
    clicks = synthetic_clicks()
    vocabulary = build_vocabulary(clicks)
    examples = build_examples(clicks, vocabulary, keep_unseen_targets=False)
    model = train_two_tower(examples, item_categories(clicks, vocabulary), objective, 0.1, seed=0, epochs=40, batch_size=128, learning_rate=1e-2)
    ranks, _ = rank_targets(model, examples, len(vocabulary) + 1)
    assert (ranks <= 5).mean() > 0.9


def test_item_knn_finds_the_paired_item():
    clicks = synthetic_clicks()
    vocabulary = build_vocabulary(clicks)
    items = clicks["item"].map(vocabulary).to_numpy()
    model = ItemKNN(incidence(clicks["session"].to_numpy(), items, len(vocabulary) + 1), alpha=0.5, decay=0.5)
    ranks, _ = rank_targets(model, build_examples(clicks, vocabulary, keep_unseen_targets=False), len(vocabulary) + 1)
    assert (ranks == 1).all()


def test_softmax_ignores_duplicate_targets_in_the_batch():
    clicks = synthetic_clicks()
    vocabulary = build_vocabulary(clicks)
    examples = build_examples(clicks, vocabulary, keep_unseen_targets=False)
    model = train_two_tower(examples, item_categories(clicks, vocabulary), "softmax", 0.1, seed=0, epochs=0)
    history = torch.as_tensor(examples.history[:1]).repeat(4, 1)
    target = torch.as_tensor(examples.target[:1]).repeat(4)
    assert softmax_loss(model, history, target, 0.1, None).item() == pytest.approx(0.0, abs=1e-5)
