from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "model.joblib"
LOOKUPS_PATH = ROOT / "models" / "predictor_lookups.json"

INPUT_COLUMNS = [
    "trip_id",
    "customer_id",
    "driver_id",
    "request_ts",
    "pickup_zone",
    "dropoff_zone",
    "distance_km",
    "surge_multiplier",
    "est_fare",
    "eta_estimate_min",
    "weather",
    "payment_method",
    "service_level",
]
OUTPUT_COLUMNS = ["trip_id", "p_fail"]
DRIVER_FEATURES = [
    "join_date",
    "vehicle_type",
    "experience_months",
    "home_zone",
    "rating_avg",
]
CUSTOMER_FEATURES = [
    "signup_date",
    "channel",
    "customer_home_zone",
    "loyalty_tier",
]


def _identifier_key(value: object) -> str | None:
    if pd.isna(value):
        return None
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value).strip()


def _lookup_features(
    identifiers: pd.Series,
    lookup: dict[str, dict[str, object]],
    fields: list[str],
    index: pd.Index,
) -> pd.DataFrame:
    rows = [lookup.get(_identifier_key(value) or "", {}) for value in identifiers]
    return pd.DataFrame(
        {field: [row.get(field) for row in rows] for field in fields},
        index=index,
    )


def build_features(
    requests: pd.DataFrame,
    lookups: dict[str, object],
    feature_columns: list[str],
) -> pd.DataFrame:
    features = requests.copy()
    request_ts = pd.to_datetime(features["request_ts"], errors="coerce")
    if request_ts.isna().any():
        raise ValueError("request_ts contains missing or invalid timestamps.")

    for column in ("distance_km", "surge_multiplier", "est_fare", "eta_estimate_min"):
        features[column] = pd.to_numeric(features[column], errors="coerce")

    shift_start = pd.Timestamp(lookups["fare_unit_shift_start"])
    post_shift = request_ts >= shift_start
    features.loc[post_shift, "est_fare"] = features.loc[post_shift, "est_fare"] / 100.0

    pickup_aliases = lookups["pickup_aliases"]
    zone_attributes = lookups["zone_attributes"]
    pickup_raw = features["pickup_zone"].astype(str).str.strip()
    features["pickup_zone"] = (
        pickup_raw.str.lower().map(pickup_aliases).fillna(pickup_raw)
    )

    def zone_attribute(values: pd.Series, field: str) -> pd.Series:
        mapped = values.map(
            lambda value: zone_attributes.get(_identifier_key(value) or "", {})
        )
        return mapped.map(
            lambda row: row.get(field) if isinstance(row, dict) else np.nan
        )

    features["pickup_zone_type"] = zone_attribute(features["pickup_zone"], "zone_type")
    features["pickup_has_metro"] = zone_attribute(features["pickup_zone"], "has_metro")
    features["dropoff_zone_type"] = zone_attribute(features["dropoff_zone"], "zone_type")
    features["dropoff_has_metro"] = zone_attribute(features["dropoff_zone"], "has_metro")

    driver_features = _lookup_features(
        features["driver_id"],
        lookups["drivers"],
        DRIVER_FEATURES,
        features.index,
    )
    customer_features = _lookup_features(
        features["customer_id"],
        lookups["customers"],
        CUSTOMER_FEATURES,
        features.index,
    )
    for column in DRIVER_FEATURES:
        features[column] = driver_features[column]
    for column in CUSTOMER_FEATURES:
        features[column] = customer_features[column]

    driver_join_date = pd.to_datetime(driver_features["join_date"], errors="coerce")
    customer_signup_date = pd.to_datetime(customer_features["signup_date"], errors="coerce")
    features["request_hour"] = request_ts.dt.hour
    features["driver_tenure_days"] = (request_ts - driver_join_date).dt.days
    features["customer_tenure_days"] = (request_ts - customer_signup_date).dt.days
    features["rating_avg_missing"] = features["rating_avg"].isna().astype(int)
    features["weather_missing"] = features["weather"].isna().astype(int)

    # These pickup-zone features are also present in the training transformation.
    features["zone_type"] = features["pickup_zone_type"]
    features["has_metro"] = features["pickup_has_metro"]

    features = features.drop(
        columns=["trip_id", "customer_id", "driver_id", "request_ts", "join_date", "signup_date"]
    )
    missing = sorted(set(feature_columns) - set(features.columns))
    extra = sorted(set(features.columns) - set(feature_columns))
    if missing or extra:
        raise ValueError(
            f"Prepared features differ from the saved model; missing={missing}, extra={extra}."
        )
    return features[feature_columns]


def predict(input_path: Path, output_path: Path) -> None:
    requests = pd.read_csv(input_path, encoding="utf-8-sig", dtype={"trip_id": "string"})
    if len(requests.columns) != len(INPUT_COLUMNS) or set(requests.columns) != set(INPUT_COLUMNS):
        raise ValueError(
            "Input columns must exactly match holdout_inputs.csv: "
            + ", ".join(INPUT_COLUMNS)
        )
    requests = requests[INPUT_COLUMNS].copy()
    if requests["trip_id"].isna().any():
        raise ValueError("trip_id must be present for every input row.")

    with LOOKUPS_PATH.open(encoding="utf-8") as file:
        lookups = json.load(file)
    model = joblib.load(MODEL_PATH)
    feature_columns = model.named_steps["prep"].feature_names_in_.tolist()

    if requests.empty:
        output = pd.DataFrame(columns=OUTPUT_COLUMNS)
    else:
        features = build_features(requests, lookups, feature_columns)
        classes = np.asarray(model.classes_)
        positive_class = np.flatnonzero(classes == 1)
        if len(positive_class) != 1:
            raise ValueError("Saved model does not expose exactly one positive class (1).")
        probabilities = model.predict_proba(features)[:, positive_class[0]]
        if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
            raise ValueError("Model produced a non-finite probability or a value outside [0, 1].")
        output = pd.DataFrame(
            {"trip_id": requests["trip_id"].to_numpy(), "p_fail": probabilities}
        )

    output.to_csv(output_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score request-failure probabilities.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    predict(args.input, args.output)


if __name__ == "__main__":
    main()
