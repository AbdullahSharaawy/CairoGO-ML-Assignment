"""Task 5 resampling, evaluation, and result assembly."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from local_k import (
    choose_k,
    cost_at_threshold,
    fit_local_k,
    predict_fixed_k,
    predict_local_k,
)


def run_task5_experiment(
    trips,
    common_columns,
    zone_type_map,
    clean_data,
    make_preprocessor,
    recall_at_top_pct,
    *,
    candidate_ks: Iterable[int] = (1, 3, 5, 9),
    neighborhood_size: int = 20,
    threshold: float = 0.2,
    train_fraction: float = 0.8,
    n_weekly_resamples: int = 5,
) -> dict:
    """Run weekly expanding windows plus the notebook's shared 80/20 split."""
    import pandas as pd
    from sklearn.metrics import brier_score_loss, roc_auc_score

    toy_score = _check_toy_example(threshold)
    ks = tuple(sorted(set(int(k) for k in candidate_ks)))
    ordered = trips.sort_values(["request_ts", "trip_id"]).reset_index(drop=True).copy()
    ordered["request_ts"] = pd.to_datetime(ordered["request_ts"], errors="raise")
    split_position = int(np.floor(train_fraction * len(ordered)))
    if not 0 < split_position < len(ordered):
        raise ValueError("The chronological split requires at least two trip rows.")
    shared_validation_start = ordered.iloc[split_position]["request_ts"]
    periods = ordered["request_ts"].dt.to_period("W-SUN")
    complete_periods = sorted(
        period for period in periods.unique()
        if period.end_time < shared_validation_start
    )
    if len(complete_periods) < n_weekly_resamples:
        raise ValueError("Not enough complete weeks before the shared validation split.")

    resample_specs = []
    for period in complete_periods[-n_weekly_resamples:]:
        fold_valid = ordered.loc[periods == period].copy()
        fold_start = fold_valid["request_ts"].min()
        fold_train = ordered.loc[ordered["request_ts"] < fold_start].copy()
        resample_specs.append((f"week {period}", fold_train, fold_valid))

    shared_train = ordered.loc[
        ordered["request_ts"] < shared_validation_start
    ].copy()
    shared_valid = ordered.loc[
        ordered["request_ts"] >= shared_validation_start
    ].copy()
    resample_specs.append(("shared 80/20 split", shared_train, shared_valid))

    def prepare_features(raw_rows):
        cleaned = clean_data(raw_rows)
        target = cleaned["request_failed"].astype(int).to_numpy()
        features = cleaned.drop(columns=["request_failed"]).reindex(
            columns=common_columns
        )
        return features, target

    resample_results = []
    shared_details = None
    for resample_name, fold_train_raw, fold_valid_raw in resample_specs:
        fold_train_raw = fold_train_raw.sort_values(
            ["request_ts", "trip_id"]
        ).reset_index(drop=True)
        fold_valid_raw = fold_valid_raw.sort_values(
            ["request_ts", "trip_id"]
        ).reset_index(drop=True)
        if fold_train_raw.empty or fold_valid_raw.empty:
            raise ValueError(f"Empty training or validation data in {resample_name}.")
        if fold_train_raw["request_ts"].max() >= fold_valid_raw["request_ts"].min():
            raise ValueError(f"{resample_name} is not forward in time.")

        # Fixed-k tuning uses an inner chronological split of outer-training rows only.
        inner_cut = int(np.floor(train_fraction * len(fold_train_raw)))
        if inner_cut <= ks[-1] or inner_cut >= len(fold_train_raw):
            raise ValueError(f"Not enough training rows for inner tuning in {resample_name}.")
        inner_train_raw = fold_train_raw.iloc[:inner_cut]
        inner_valid_raw = fold_train_raw.iloc[inner_cut:]
        inner_train_x, inner_train_y = prepare_features(inner_train_raw)
        inner_valid_x, inner_valid_y = prepare_features(inner_valid_raw)
        inner_preprocessor = make_preprocessor(scale_numeric=True)
        inner_train_matrix = np.asarray(
            inner_preprocessor.fit_transform(inner_train_x), dtype=np.float32
        )
        inner_valid_matrix = np.asarray(
            inner_preprocessor.transform(inner_valid_x), dtype=np.float32
        )
        fixed_k_costs = {}
        for candidate_k in ks:
            inner_scores = predict_fixed_k(
                inner_train_matrix,
                inner_train_y,
                inner_valid_matrix,
                candidate_k,
            )
            fixed_k_costs[candidate_k] = cost_at_threshold(
                inner_valid_y, inner_scores, threshold
            )
        best_fixed_k = min(ks, key=lambda k: (fixed_k_costs[k], k))

        fold_train_x, fold_train_y = prepare_features(fold_train_raw)
        fold_valid_x, fold_valid_y = prepare_features(fold_valid_raw)
        outer_preprocessor = make_preprocessor(scale_numeric=True)
        train_matrix = np.asarray(
            outer_preprocessor.fit_transform(fold_train_x), dtype=np.float32
        )
        valid_matrix = np.asarray(
            outer_preprocessor.transform(fold_valid_x), dtype=np.float32
        )
        local_model = fit_local_k(
            train_matrix,
            fold_train_y,
            candidate_ks=ks,
            neighborhood_size=neighborhood_size,
        )
        local_scores, local_neighbors = predict_local_k(
            local_model, valid_matrix, r=3, return_neighbors=True
        )
        fixed_scores = predict_fixed_k(
            train_matrix, fold_train_y, valid_matrix, best_fixed_k
        )
        local_cost = cost_at_threshold(fold_valid_y, local_scores, threshold)
        fixed_cost = cost_at_threshold(fold_valid_y, fixed_scores, threshold)
        if resample_name == "shared 80/20 split":
            shared_details = {
                "model": local_model,
                "train_raw": fold_train_raw,
                "valid_raw": fold_valid_raw,
                "valid_y": fold_valid_y,
                "local_scores": local_scores,
                "local_neighbors": local_neighbors,
            }
        else:
            resample_results.append({
                "resample": resample_name,
                "train_start": fold_train_raw["request_ts"].min().isoformat(sep=" "),
                "train_end": fold_train_raw["request_ts"].max().isoformat(sep=" "),
                "validation_start": fold_valid_raw["request_ts"].min().isoformat(sep=" "),
                "validation_end": fold_valid_raw["request_ts"].max().isoformat(sep=" "),
                "n_train": len(fold_train_raw),
                "n_validation": len(fold_valid_raw),
                "best_fixed_k": int(best_fixed_k),
                "local_cost": local_cost,
                "fixed_cost": fixed_cost,
                "delta_cost": local_cost - fixed_cost,
            })

    if shared_details is None or len(resample_results) < 5:
        raise AssertionError("Five weekly resamples and the shared split are required.")

    deltas = np.asarray([row["delta_cost"] for row in resample_results], dtype=float)
    delta_mean = float(deltas.mean())
    delta_std = float(deltas.std(ddof=1))
    if delta_mean < -2 * delta_std:
        claim = "improves"
    elif delta_mean > 2 * delta_std:
        claim = "worse"
    else:
        claim = "no_difference"

    model = shared_details["model"]
    valid_y = shared_details["valid_y"]
    local_scores = shared_details["local_scores"]
    valid_raw = shared_details["valid_raw"]
    trip_ids = valid_raw["trip_id"].to_numpy()
    validation_metrics = {
        "auc": float(roc_auc_score(valid_y, local_scores)),
        "recall_at_15": float(
            recall_at_top_pct(valid_y, local_scores, trip_ids, 0.15)
        ),
        "brier": float(brier_score_loss(valid_y, local_scores)),
        "cost": cost_at_threshold(valid_y, local_scores, threshold),
    }

    zone_types = shared_details["train_raw"]["pickup_zone"].map(zone_type_map)
    if zone_types.isna().any():
        raise ValueError("Some training pickup zones have no zone_type mapping.")
    mean_k_by_zone_type = (
        pd.DataFrame({"zone_type": zone_types.to_numpy(), "k": model.selected_k})
        .groupby("zone_type")["k"]
        .mean()
        .sort_index()
        .round(4)
        .to_dict()
    )
    if not mean_k_by_zone_type:
        raise ValueError("Could not compute mean selected k by pickup zone type.")

    binary_predictions = (local_scores >= threshold).astype(int)
    wrong_indices = np.flatnonzero(binary_predictions != valid_y)
    if len(wrong_indices) < 3:
        raise ValueError("Fewer than three incorrect labelled validation predictions.")
    confidence = np.abs(local_scores[wrong_indices] - threshold)
    selected_wrong = wrong_indices[np.argsort(-confidence, kind="stable")[:3]]
    failure_ids = []
    failure_reasons = []
    for row_index in selected_wrong:
        trip_id = int(trip_ids[row_index])
        observed = int(valid_y[row_index])
        score = float(local_scores[row_index])
        neighbor_consensus = model.consensus[
            shared_details["local_neighbors"][row_index]
        ]
        if observed == 1:
            reason = (
                f"Trip {trip_id} failed, but its Local-k score was {score:.3f}, "
                f"below {threshold:.2f}; the three nearest training consensuses "
                f"averaged {neighbor_consensus.mean():.3f}, missing the failure."
            )
        else:
            reason = (
                f"Trip {trip_id} did not fail, but its Local-k score was {score:.3f}, "
                f"at or above {threshold:.2f}; the three nearest training consensuses "
                f"averaged {neighbor_consensus.mean():.3f}, causing a false alarm."
            )
        failure_ids.append(trip_id)
        failure_reasons.append(reason)

    return {
        "local_k": {
            "k_selected_on": "train_only",
            "n_resamples": len(resample_results),
            "delta_cost_mean": round(delta_mean, 6),
            "delta_cost_std": round(delta_std, 6),
            "claim": claim,
            "mean_k_by_zone_type": mean_k_by_zone_type,
            "failure_case_trip_ids": failure_ids,
            "failure_reasons": failure_reasons,
        },
        "validation_metrics": {
            key: round(value, 4) for key, value in validation_metrics.items()
        },
        "resamples": resample_results,
        "largest_mean_k_zone_type": max(
            mean_k_by_zone_type, key=mean_k_by_zone_type.get
        ),
        "toy_check": toy_score,
    }


def _check_toy_example(threshold: float) -> float:
    """Check the toy k choices, consensus values, and r=3 score."""
    toy_x = np.arange(3, 10, dtype=float)
    toy_y = np.array([0, 0, 1, 0, 1, 1, 1], dtype=np.int8)
    toy_loo_errors = {
        4: (0.33, 0.33),
        5: (0.67, 0.67),
        6: (1.00, 0.67),
        7: (0.67, 0.33),
        8: (0.33, 0.00),
    }
    selected_k = {
        point_x: choose_k((1, 3), errors)
        for point_x, errors in toy_loo_errors.items()
    }
    if selected_k != {4: 1, 5: 1, 6: 3, 7: 3, 8: 3}:
        raise AssertionError("The supplied toy LOO errors do not select the stated k values.")
    consensus = {}
    for point_x, k in selected_k.items():
        point_index = int(point_x - 3)
        neighbors = np.argsort(np.abs(toy_x - point_x), kind="stable")
        neighbors = neighbors[neighbors != point_index][:k]
        consensus[point_x] = (
            2 * toy_y[point_index] + toy_y[neighbors].sum()
        ) / (2 + k)
    expected = np.array([0.0, 2 / 3, 0.4, 0.8, 0.8])
    actual = np.array([consensus[x] for x in (4, 5, 6, 7, 8)])
    if not np.allclose(actual, expected):
        raise AssertionError("The supplied Local-k toy consensus does not reproduce.")
    nearest_x = sorted(toy_x, key=lambda value: (abs(value - 5.6), value))[:3]
    score = float(np.mean([consensus[int(value)] for value in nearest_x]))
    if not np.isclose(score, 0.6222222222) or score < threshold:
        raise AssertionError("The supplied Local-k toy prediction does not reproduce.")
    return score
