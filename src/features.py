"""Feature engineering and pipeline helpers for Part B."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TARGET = "delivery_time_min"
NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used",
           "hour", "is_peak", "hour_sin", "hour_cos", "rest_freq", "rating", "avg_prep_min",
           "price_tier", "dist_x_rain"]
CATEGORICAL = ["city", "weather", "payment_mode", "cuisine", "distance_band"]


def build_features(df, freq_counts):
    """Turn raw order columns into model features (no target information is used)."""
    rest = pd.read_csv(DATA_DIR / "restaurants.csv")
    rest = rest[["restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"]]
    out = df.reset_index(drop=True).merge(rest, on="restaurant_id", how="left")
    hour_ts = pd.to_datetime(out["order_ts"])
    out["hour"] = hour_ts.dt.hour
    out["is_peak"] = out["hour"].between(19, 21).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["rest_freq"] = out["restaurant_id"].map(freq_counts).fillna(0)
    rain = out["weather"].isin(["rain", "heavy_rain"]).astype(int)
    out["dist_x_rain"] = out["distance_km"] * rain
    bands = pd.cut(out["distance_km"], [0, 3, 6, np.inf], labels=["short", "medium", "long"])
    out["distance_band"] = bands.astype(object)
    return out[NUMERIC + CATEGORICAL]


def make_preprocessor(drop_first):
    """Impute, scale numbers and one-hot encode categories (fitted on training data only)."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    onehot = OneHotEncoder(drop="first" if drop_first else None, handle_unknown="ignore", sparse_output=False)
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", onehot)])
    return ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])


def make_pipeline(model, freq_counts, drop_first=True):
    """build_features is always the first step, so the counts travel inside the pipeline."""
    step = FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})
    return Pipeline([("features", step), ("prep", make_preprocessor(drop_first)), ("model", model)])


def eta_validation_split(train):
    """The one ETA validation split (80/20, seed 42) used everywhere in Stage 1."""
    return train_test_split(train, test_size=0.2, random_state=42)


def rmse(actual, predicted):
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))
