"""Drift detection: two-sample Kolmogorov-Smirnov test and Population Stability Index."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.features import NUMERIC

INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER = ["clear", "rain", "heavy_rain", "missing"]


def psi_from_shares(expected, actual):
    expected, actual = np.where(expected == 0, 1e-4, expected), np.where(actual == 0, 1e-4, actual)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def numeric_psi(reference, new, n_bins=10):
    """PSI with bins whose edges are reference quantiles; duplicate edges are dropped."""
    ref, new = reference.dropna().to_numpy(), new.dropna().to_numpy()
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    interior = edges[1:-1]

    def shares(values):
        idx = np.searchsorted(interior, values, side="right")     # first and last bin are open-ended
        return np.bincount(idx, minlength=len(interior) + 1) / len(values)

    return psi_from_shares(shares(ref), shares(new)), len(interior) + 1


def weather_psi(reference, new):
    def shares(s):
        s = s.fillna("missing")
        return np.array([(s == w).mean() for w in WEATHER])
    return psi_from_shares(shares(reference), shares(new))


def flag(psi):
    return "no drift" if psi < 0.1 else ("monitor" if psi <= 0.2 else "significant drift")


def drift_table(reference, new):
    rows = []
    for col in INPUTS:
        psi, bins = numeric_psi(reference[col], new[col])
        ks = ks_2samp(reference[col].dropna(), new[col].dropna())
        rows.append(dict(feature=col, model_feature="yes" if col in NUMERIC else "not a model feature", bins_used=bins,
                         ks_statistic=ks.statistic, ks_p_value=ks.pvalue, psi=psi, status=flag(psi)))
    w = weather_psi(reference["weather"], new["weather"])
    rows.append(dict(feature="weather", model_feature="yes", bins_used=4, ks_statistic=np.nan, ks_p_value=np.nan,
                     psi=w, status=flag(w)))
    return pd.DataFrame(rows).set_index("feature")


def shifted_copy(test, seed=42):
    """distance_km + 4, and other weather rows (including missing) relabelled heavy_rain until it is 25 percent."""
    shifted = test.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4
    target = int(round(0.25 * len(shifted)))
    heavy = (shifted["weather"] == "heavy_rain")
    need = target - int(heavy.sum())
    rng = np.random.default_rng(seed)
    pick = rng.choice(np.where(~heavy)[0], size=need, replace=False)
    shifted.iloc[pick, shifted.columns.get_loc("weather")] = "heavy_rain"
    return shifted, need
