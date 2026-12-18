"""Cleaning steps for the raw orders table (Part A)."""
import pandas as pd

MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]


def log_step(log, step, df):
    """Record the row count and missing cells after a cleaning step."""
    if log is not None:
        log.append((step, len(df), int(df[MISSING_COLS].isna().sum().sum())))


def clean_orders(df, log=None):
    """Apply the four cleaning steps, in order, and return a new table."""
    log_step(log, "raw", df)

    # Step 1: remove exact duplicate rows, keeping the first one
    df = df.drop_duplicates(keep="first").copy()
    log_step(log, "1 remove duplicates", df)

    # Step 2: tidy city names and mark the text "NA" in weather as missing
    df["city"] = df["city"].str.strip().str.title().replace("Bangalore", "Bengaluru")
    df["weather"] = df["weather"].mask(df["weather"] == "NA")
    log_step(log, "2 standardise strings", df)

    # Step 3: convert text to numbers and dates
    value = df["order_value_inr"].astype(str)
    value = value.str.replace("INR", "", regex=False).str.replace(",", "", regex=False)
    df["order_value_inr"] = value.str.strip().astype(float)

    iso = pd.to_datetime(df["order_ts"], format="%Y-%m-%d %H:%M", errors="coerce")
    day_first = pd.to_datetime(df["order_ts"], format="%d/%m/%Y %H:%M", errors="coerce")
    df["order_ts"] = iso.fillna(day_first)
    log_step(log, "3 correct types", df)

    # Step 4: remove impossible values (missing distances are kept)
    impossible = (df["items"] == 0) | (df["distance_km"] < 0)
    df = df[~impossible].reset_index(drop=True)
    log_step(log, "4 remove impossible values", df)
    return df


def flag_outliers(train, test):
    """Add is_value_outlier using IQR fences learned on the training set only."""
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train, test = train.copy(), test.copy()
    for part in (train, test):
        outside = (part["order_value_inr"] < low) | (part["order_value_inr"] > high)
        part["is_value_outlier"] = outside.astype(int)
    return train, test, (low, high)


def impute_train_test(train, test):
    """Fill missing values with training medians (numbers) and training mode (weather)."""
    train, test = train.copy(), test.copy()
    fill = {}
    for col in ["distance_km", "prep_time_min", "rider_load"]:
        fill[col] = train[col].median()
    fill["weather"] = train["weather"].mode()[0]
    for part in (train, test):
        for col, value in fill.items():
            part[col] = part[col].fillna(value)
    assert train[MISSING_COLS].isna().sum().sum() == 0, "train still has missing values"
    assert test[MISSING_COLS].isna().sum().sum() == 0, "test still has missing values"
    return train, test, fill
