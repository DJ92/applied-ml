"""Retrieval models for next-click prediction. Item 0 is padding everywhere."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import svds
from torch import nn

from src.session_data import MAX_HISTORY, PAD, Examples


def session_matrix(examples: Examples, num_items: int, decay: float) -> sp.csr_matrix:
    """Sparse [examples, items] matrix where a click `lag` steps back weighs decay ** lag."""
    rows, lags = np.nonzero(examples.history != PAD)
    weights = (decay**lags).astype("float32")
    return sp.csr_matrix((weights, (rows, examples.history[rows, lags])), shape=(len(examples.history), num_items))


def incidence(sessions: np.ndarray, items: np.ndarray, num_items: int) -> sp.csr_matrix:
    _, rows = np.unique(sessions, return_inverse=True)
    matrix = sp.csr_matrix((np.ones(len(items), dtype="float32"), (rows, items)), shape=(rows.max() + 1, num_items))
    matrix.data[:] = 1.0
    return matrix


class Popularity:
    def __init__(self, recent_items: np.ndarray, num_items: int) -> None:
        self.scores = np.bincount(recent_items, minlength=num_items).astype("float32")
        self.scores[PAD] = -np.inf

    def score(self, examples: Examples) -> np.ndarray:
        return np.broadcast_to(self.scores, (len(examples.history), len(self.scores)))


class ItemKNN:
    """Item-to-item co-occurrence, normalized by popularity ** alpha."""

    def __init__(self, matrix: sp.csr_matrix, alpha: float, decay: float) -> None:
        counts = np.maximum(np.asarray(matrix.sum(axis=0)).ravel(), 1.0)
        norm = sp.diags((counts**-alpha).astype("float32"))
        similarity = (norm @ (matrix.T @ matrix) @ norm).tolil()
        similarity.setdiag(0)
        self.similarity = similarity.tocsr()
        self.decay = decay

    def score(self, examples: Examples) -> np.ndarray:
        scores = (session_matrix(examples, self.similarity.shape[0], self.decay) @ self.similarity).toarray()
        scores[:, PAD] = -np.inf
        return scores


class MatrixFactorization:
    """Truncated SVD of the session-item matrix. New sessions are folded in from their clicks."""

    def __init__(self, matrix: sp.csr_matrix, dim: int, alpha: float, decay: float, seed: int) -> None:
        counts = np.maximum(np.asarray(matrix.sum(axis=0)).ravel(), 1.0)
        weighted = matrix @ sp.diags((counts**-alpha).astype("float32"))
        self.factors = svds(weighted, k=dim, random_state=seed)[2].T.astype("float32")
        self.decay = decay

    def score(self, examples: Examples) -> np.ndarray:
        scores = (session_matrix(examples, len(self.factors), self.decay) @ self.factors) @ self.factors.T
        scores[:, PAD] = -np.inf
        return scores


class SessionTwoTower(nn.Module):
    """A session tower over recent clicks and an item tower over id and category."""

    def __init__(self, categories: np.ndarray, dim: int = 64, hidden: int = 128) -> None:
        super().__init__()
        self.register_buffer("categories", torch.as_tensor(categories))
        self.item_embedding = nn.Embedding(len(categories), dim, padding_idx=PAD)
        self.category_embedding = nn.Embedding(int(categories.max()) + 1, dim)
        self.position_logits = nn.Parameter(-0.5 * torch.arange(MAX_HISTORY, dtype=torch.float32))
        self.session_network = nn.Sequential(nn.Linear(2 * dim, hidden), nn.ReLU(), nn.Linear(hidden, dim))
        self.item_network = nn.Linear(dim, dim)
        nn.init.normal_(self.item_embedding.weight, std=0.1)
        nn.init.normal_(self.category_embedding.weight, std=0.1)

    def features(self, items: torch.Tensor) -> torch.Tensor:
        return self.item_embedding(items) + self.category_embedding(self.categories[items])

    def session_vector(self, history: torch.Tensor) -> torch.Tensor:
        embedded = self.features(history)
        weights = self.position_logits.masked_fill(history == PAD, -1e9).softmax(dim=1).unsqueeze(-1)
        pooled = (weights * embedded).sum(dim=1)
        output = pooled + self.session_network(torch.cat([pooled, embedded[:, 0]], dim=1))
        return nn.functional.normalize(output, dim=1)

    def item_vector(self, items: torch.Tensor) -> torch.Tensor:
        embedded = self.features(items)
        return nn.functional.normalize(embedded + self.item_network(embedded), dim=1)

    @torch.no_grad()
    def all_item_vectors(self) -> torch.Tensor:
        return self.item_vector(torch.arange(len(self.categories)))

    @torch.no_grad()
    def score(self, examples: Examples) -> np.ndarray:
        scores = self.session_vector(torch.as_tensor(examples.history)) @ self.all_item_vectors().T
        scores[:, PAD] = -torch.inf
        return scores.numpy()


def bce_loss(model: SessionTwoTower, history, target, temperature: float, negatives: int = 3) -> torch.Tensor:
    """One positive and a few uniform random negatives per example: the objective in train.py."""
    sampled = torch.randint(1, len(model.categories), (len(target), negatives))
    candidates = model.item_vector(torch.cat([target.unsqueeze(1), sampled], dim=1).flatten())
    logits = (candidates.view(len(target), negatives + 1, -1) * model.session_vector(history).unsqueeze(1)).sum(-1)
    labels = torch.zeros_like(logits)
    labels[:, 0] = 1.0
    return nn.functional.binary_cross_entropy_with_logits(logits / temperature, labels)


def softmax_loss(model: SessionTwoTower, history, target, temperature: float, log_q: torch.Tensor | None) -> torch.Tensor:
    """In-batch softmax. log_q corrects for popular items appearing as negatives more often."""
    logits = model.session_vector(history) @ model.item_vector(target).T / temperature
    if log_q is not None:
        logits = logits - log_q[target]
    same_item = target.unsqueeze(0) == target.unsqueeze(1)
    same_item.fill_diagonal_(False)
    return nn.functional.cross_entropy(logits.masked_fill(same_item, -1e9), torch.arange(len(target)))


def train_two_tower(
    train: Examples,
    categories: np.ndarray,
    objective: str,
    temperature: float,
    seed: int,
    epochs: int,
    batch_size: int = 1024,
    learning_rate: float = 2e-3,
    dim: int = 64,
) -> SessionTwoTower:
    torch.manual_seed(seed)
    model = SessionTwoTower(categories, dim=dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history, target = torch.as_tensor(train.history), torch.as_tensor(train.target)
    frequency = torch.bincount(target, minlength=len(categories)).float()
    log_q = torch.log(frequency.clamp(min=1.0) / len(target))
    steps = epochs * (len(target) // batch_size)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0.05, 1 - step / max(steps, 1)))
    for _ in range(epochs):
        order = torch.randperm(len(target))
        for batch in order[: len(order) // batch_size * batch_size].view(-1, batch_size):
            if objective == "bce":
                loss = bce_loss(model, history[batch], target[batch], temperature)
            elif objective in ("softmax", "softmax_logq"):
                correction = log_q if objective == "softmax_logq" else None
                loss = softmax_loss(model, history[batch], target[batch], temperature, correction)
            else:
                raise ValueError(f"Unknown objective: {objective}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
    return model.eval()
