"""NumPy implementation of the simplified CairoGo Local-k teaching model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass
class LocalKModel:
    features: np.ndarray
    labels: np.ndarray
    selected_k: np.ndarray
    consensus: np.ndarray
    candidate_ks: tuple[int, ...]
    neighborhood_size: int


def choose_k(candidate_ks: tuple[int, ...], loo_errors: Iterable[float]) -> int:
    errors = np.asarray(tuple(loo_errors), dtype=np.float64)
    if errors.shape != (len(candidate_ks),) or not np.isfinite(errors).all():
        raise ValueError("Provide one finite LOO error for each candidate k.")
    return candidate_ks[int(np.argmin(errors))]


def _as_feature_matrix(features: np.ndarray) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("Features must be a non-empty 2D matrix.")
    if not np.isfinite(matrix).all():
        raise ValueError("Features must be finite after preprocessing.")
    return matrix


def nearest_indices(
    query: np.ndarray,
    reference: np.ndarray,
    n_neighbors: int,
    *,
    exclude_self_indices: np.ndarray | None = None,
    batch_size: int = 512,
) -> np.ndarray:
    """Return Euclidean nearest-neighbour indices using chunked NumPy distances."""
    query_matrix = _as_feature_matrix(query)
    reference_matrix = _as_feature_matrix(reference)
    if query_matrix.shape[1] != reference_matrix.shape[1]:
        raise ValueError("Query and reference features must have the same columns.")
    if not 0 < n_neighbors <= len(reference_matrix):
        raise ValueError("n_neighbors must be between 1 and the reference row count.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    excluded = None
    if exclude_self_indices is not None:
        excluded = np.asarray(exclude_self_indices, dtype=np.int64)
        if excluded.shape != (len(query_matrix),):
            raise ValueError("exclude_self_indices must have one index per query row.")
        if np.any((excluded < 0) | (excluded >= len(reference_matrix))):
            raise ValueError("A self-exclusion index is outside the reference matrix.")
        if n_neighbors >= len(reference_matrix):
            raise ValueError("Cannot exclude self when requesting every reference row.")

    reference_norms = np.einsum("ij,ij->i", reference_matrix, reference_matrix)
    result = np.empty((len(query_matrix), n_neighbors), dtype=np.int64)

    for start in range(0, len(query_matrix), batch_size):
        stop = min(start + batch_size, len(query_matrix))
        query_batch = query_matrix[start:stop]
        query_norms = np.einsum("ij,ij->i", query_batch, query_batch)
        squared_distances = (
            query_norms[:, None]
            + reference_norms[None, :]
            - 2.0 * query_batch @ reference_matrix.T
        )
        np.maximum(squared_distances, 0.0, out=squared_distances)

        if excluded is not None:
            batch_rows = np.arange(stop - start)
            squared_distances[batch_rows, excluded[start:stop]] = np.inf

        candidates = np.argpartition(
            squared_distances, n_neighbors - 1, axis=1
        )[:, :n_neighbors]
        candidate_distances = np.take_along_axis(
            squared_distances, candidates, axis=1
        )
        order = np.lexsort((candidates, candidate_distances), axis=1)
        result[start:stop] = np.take_along_axis(candidates, order, axis=1)

    return result


def fit_local_k(
    features: np.ndarray,
    labels: np.ndarray,
    candidate_ks: Iterable[int] = (1, 3, 5, 9),
    neighborhood_size: int = 20,
) -> LocalKModel:
    """Select each training point's k by local leave-one-out error."""
    matrix = _as_feature_matrix(features)
    target = np.asarray(labels, dtype=np.int8)
    ks = tuple(sorted(set(int(k) for k in candidate_ks)))

    if target.shape != (len(matrix),) or not np.isin(target, (0, 1)).all():
        raise ValueError("Labels must be a binary vector aligned with the features.")
    if not ks or ks[0] < 1:
        raise ValueError("candidate_ks must contain positive integers.")
    if neighborhood_size > len(matrix) or neighborhood_size < 2:
        raise ValueError("The local neighbourhood must contain 2..n training rows.")
    if ks[-1] >= neighborhood_size:
        raise ValueError("Every candidate k must be smaller than neighborhood_size.")

    # Include the focal row plus its closest training rows in each local LOO set.
    outside_neighbors = nearest_indices(
        matrix,
        matrix,
        neighborhood_size - 1,
        exclude_self_indices=np.arange(len(matrix)),
    )
    selected_k = np.empty(len(matrix), dtype=np.int16)
    consensus = np.empty(len(matrix), dtype=np.float32)

    for focal_index, neighbors in enumerate(outside_neighbors):
        local_indices = np.concatenate(
            (np.array([focal_index], dtype=np.int64), neighbors)
        )
        local_features = matrix[local_indices]
        local_labels = target[local_indices]
        local_norms = np.einsum("ij,ij->i", local_features, local_features)
        local_distances = (
            local_norms[:, None]
            + local_norms[None, :]
            - 2.0 * local_features @ local_features.T
        )
        np.maximum(local_distances, 0.0, out=local_distances)
        np.fill_diagonal(local_distances, np.inf)
        local_order = np.argsort(local_distances, axis=1, kind="stable")

        errors = []
        for k in ks:
            loo_neighbors = local_order[:, :k]
            loo_predictions = (
                local_labels[loo_neighbors].mean(axis=1) >= 0.5
            ).astype(np.int8)
            errors.append(float(np.mean(loo_predictions != local_labels)))

        # Candidate k values are sorted, so ties resolve toward the smaller k.
        point_k = choose_k(ks, errors)
        selected_k[focal_index] = point_k
        consensus[focal_index] = (
            2.0 * target[focal_index]
            + target[neighbors[:point_k]].sum()
        ) / (2.0 + point_k)

    return LocalKModel(
        features=matrix,
        labels=target,
        selected_k=selected_k,
        consensus=consensus,
        candidate_ks=ks,
        neighborhood_size=neighborhood_size,
    )


def predict_local_k(
    model: LocalKModel,
    query: np.ndarray,
    r: int = 3,
    *,
    return_neighbors: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Average the stored consensus values of the r nearest training rows."""
    neighbors = nearest_indices(query, model.features, r)
    scores = model.consensus[neighbors].mean(axis=1)
    if return_neighbors:
        return scores, neighbors
    return scores


def predict_fixed_k(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    query: np.ndarray,
    k: int,
) -> np.ndarray:
    """Predict failure scores with ordinary uniform fixed-k voting."""
    labels = np.asarray(train_labels, dtype=np.float32)
    if labels.shape != (len(train_features),):
        raise ValueError("Training labels must align with training features.")
    neighbors = nearest_indices(query, train_features, int(k))
    return labels[neighbors].mean(axis=1)


def cost_at_threshold(
    labels: np.ndarray, scores: np.ndarray, threshold: float = 0.2
) -> float:
    """Compute the assignment's normalized (4*FN + FP)/n cost."""
    target = np.asarray(labels, dtype=np.int8)
    probabilities = np.asarray(scores, dtype=np.float64)
    if target.ndim != 1 or probabilities.shape != target.shape or not len(target):
        raise ValueError("Labels and scores must be non-empty aligned vectors.")
    if not np.isfinite(probabilities).all():
        raise ValueError("Scores must be finite.")
    predicted = probabilities >= threshold
    false_negatives = np.sum((target == 1) & ~predicted)
    false_positives = np.sum((target == 0) & predicted)
    return float((4 * false_negatives + false_positives) / len(target))
