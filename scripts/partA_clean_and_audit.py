"""Part A: clean, split, impute, merge, explore and test the orders data."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import clean_orders, flag_outliers, impute_train_test

CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHER = ["clear", "rain", "heavy_rain"]


def md_table(df):
    """Turn a data frame into a Markdown table."""
    df = df.reset_index()
    head = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in r]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, sep] + rows) + "\n"


# ---- tasks 2 and 3: clean and check ----
raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
log = []
orders = clean_orders(raw, log)
distance = orders["distance_km"].dropna()
assert not orders.duplicated().any(), "duplicate rows remain"
assert set(orders["city"]) == set(CITIES), "unexpected city names"
assert (orders["items"] >= 1).all(), "items below 1"
assert (distance > 0).all(), "distance not positive"
assert orders["order_ts"].notna().all(), "unparsed dates"
assert orders["order_ts"].between("2026-01-01 00:00", "2026-04-30 23:59").all(), "date out of range"
assert pd.api.types.is_numeric_dtype(orders["order_value_inr"]), "order value not numeric"

# ---- task 4: split first, then learn everything from train only ----
train, test = train_test_split(orders, test_size=0.2, random_state=42, stratify=orders["cancelled"])
train, test, (low, high) = flag_outliers(train.reset_index(drop=True), test.reset_index(drop=True))
miss = ["distance_km", "prep_time_min", "rider_load", "weather"]
flag_tr, flag_te = int(train["is_value_outlier"].sum()), int(test["is_value_outlier"].sum())
log.append((f"5 train set after split ({flag_tr} outliers flagged)", len(train), int(train[miss].isna().sum().sum())))
log.append((f"5 test set after split ({flag_te} outliers flagged)", len(test), int(test[miss].isna().sum().sum())))
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
train_imp, test_imp, fill = impute_train_test(train, test)
log.append(("6 train set after imputation", len(train_imp), 0))
log.append(("6 test set after imputation", len(test_imp), 0))
train_imp.to_csv("data/train_imputed.csv", index=False)
test_imp.to_csv("data/test_imputed.csv", index=False)

# ---- task 5: merge and group tables ----
rest = pd.read_csv("data/restaurants.csv")
cust = pd.read_csv("data/customers.csv").drop(columns=["city"])
m = train_imp.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
m = m.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
assert not (m["_merge_restaurant"] == "left_only").any(), "unmatched restaurants"
assert not (m["_merge_customer"] == "left_only").any(), "unmatched customers"
by_cw = m.groupby(["city", "weather"]).agg(
    mean_delivery_min=("delivery_time_min", "mean"),
    orders=("order_id", "count"),
    cancel_rate=("cancelled", "mean"))
over60 = m.groupby("city")["delivery_time_min"].apply(lambda s: (s > 60).mean() * 100).rename("pct_over_60_min")

# ---- task 6: NumPy version, no loops over rows ----
t = m["delivery_time_min"].to_numpy()
c = m["city"].to_numpy()
w = m["weather"].to_numpy()
np_over60 = np.array([(t[c == city] > 60).mean() * 100 for city in CITIES])
np_matrix = np.array([[t[(c == city) & (w == wt)].mean() for wt in WEATHER] for city in CITIES])
pd_matrix = by_cw["mean_delivery_min"].unstack().loc[CITIES, WEATHER].to_numpy()
diff_a = np.abs(np_over60 - over60.loc[CITIES].to_numpy()).max()
diff_b = np.abs(np_matrix - pd_matrix).max()
assert diff_a < 1e-6 and diff_b < 1e-6, "NumPy and pandas disagree"
print(f"Max abs difference NumPy vs pandas: percentages {diff_a:.2e}, matrix {diff_b:.2e}")

# ---- task 7: exploratory analysis (training set only) ----
skew = pd.DataFrame({
    "before_log": [stats.skew(train_imp["delivery_time_min"]), stats.skew(train_imp["order_value_inr"])],
    "after_log": [stats.skew(np.log(train_imp["delivery_time_min"])), stats.skew(np.log(train_imp["order_value_inr"]))]},
    index=["delivery_time_min", "order_value_inr"])
features = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
corr = train_imp[features].corrwith(train_imp["delivery_time_min"]).sort_values(key=abs, ascending=False).head(3)
corr = corr.rename("correlation").to_frame()

dd = raw.drop_duplicates()
bad_ts = ~orders["order_ts"].between("2026-01-01 00:00", "2026-04-30 23:59")
dq = pd.DataFrame({
    "dimension": ["accuracy", "completeness", "consistency", "consistency", "consistency", "timeliness"],
    "defect": ["items equal to 0 or negative distance", "missing cells in 4 columns (incl. text NA)",
               "dates in day-first format", "city spelling, case and spaces", "order value stored as text",
               "timestamps outside 2026-01-01 to 2026-04-30"],
    "rows_affected": [int(((dd["items"] == 0) | (dd["distance_km"] < 0)).sum()),
                      int(dd[miss].isna().sum().sum() + (dd["weather"] == "NA").sum()),
                      int(dd["order_ts"].str.contains("/").sum()),
                      int((~dd["city"].isin(CITIES)).sum()),
                      int(dd["order_value_inr"].astype(str).str.startswith("INR").sum()),
                      int(bad_ts.sum())],
    "fixed_by_cleaning_step": ["4", "2 (NA) and imputation in task 4", "3", "2", "3", "none needed"]})

# ---- task 8: hypothesis tests (training set, imputed) ----
x = train_imp["delivery_time_min"]
s_clear = train_imp.loc[train_imp.weather == "clear", "delivery_time_min"].sample(500, random_state=42)
s_rain = train_imp.loc[train_imp.weather == "rain", "delivery_time_min"].sample(500, random_state=42)
p_clear, p_rain = stats.shapiro(s_clear).pvalue, stats.shapiro(s_rain).pvalue
normal = p_clear > 0.05 and p_rain > 0.05
g_clear = train_imp.loc[train_imp.weather == "clear", "delivery_time_min"]
g_rain = train_imp.loc[train_imp.weather == "rain", "delivery_time_min"]
if normal:
    name1 = "Welch two-sample t-test"
    res1 = stats.ttest_ind(g_clear, g_rain, equal_var=False)
else:
    name1 = "Mann-Whitney U test"
    res1 = stats.mannwhitneyu(g_clear, g_rain)
groups = [train_imp.loc[train_imp.city == city, "delivery_time_min"] for city in CITIES]
if normal:
    name2, res2 = "one-way ANOVA", stats.f_oneway(*groups)
else:
    name2, res2 = "Kruskal-Wallis test", stats.kruskal(*groups)
observed = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"])
chi2, p3, dof, exp = stats.chi2_contingency(observed)
expected = pd.DataFrame(exp, index=observed.index, columns=observed.columns)
n, mean, sd = len(x), x.mean(), x.std(ddof=1)
half = 1.96 * sd / np.sqrt(n)


def decide(p, yes, no):
    return yes if p < 0.05 else no


tests = [
    ("Test 1: clear vs rain", name1, "mean delivery time is equal in clear and rain", "the means differ",
     res1.statistic, res1.pvalue,
     decide(res1.pvalue, "Rain changes delivery time, so the ETA model should use weather.", "No evidence that rain changes delivery time.")),
    ("Test 2: five cities", name2, "delivery time is the same in all five cities", "at least one city differs",
     res2.statistic, res2.pvalue,
     decide(res2.pvalue, "Cities differ, so city-level effects matter.", "No evidence that cities differ.")),
    ("Test 3: payment mode vs cancellation", "chi-square test of independence", "payment_mode and cancelled are independent", "they are associated",
     chi2, p3,
     decide(p3, "Payment mode and cancellation are linked.", "No evidence of a link.")),
]

# ---- write the report ----
out = ["# Part A: data audit", "", "## Cleaning log", "", "| Step | Rows | Missing cells |", "|---|---|---|"]
out += [f"| {s} | {r} | {mi} |" for s, r, mi in log]
out += ["", f"Outlier fences from the training set: {low:.1f} to {high:.1f} INR. Flagged rows are kept.",
        f"Imputation values (training set only): {fill}", "",
        "## Mean delivery time, orders and cancellation rate by city and weather", "", md_table(by_cw),
        "## Percentage of orders above 60 minutes by city", "", md_table(over60.to_frame()),
        f"NumPy check: max abs difference {diff_a:.2e} (percentages) and {diff_b:.2e} (5 by 3 matrix).", "",
        "## Skewness (training set)", "", md_table(skew),
        "## Three features most correlated with delivery_time_min", "", md_table(corr),
        "## Data-quality table", "", md_table(dq.set_index("dimension")),
        "## Hypothesis tests (alpha = 0.05)", "",
        f"Shapiro-Wilk p-values on 500-row samples: clear {p_clear:.4g}, rain {p_rain:.4g}. Both normal: {normal}.", ""]
for title, name, h0, h1, stat, p, decision in tests:
    out += [f"### {title}", f"- Test: {name}", f"- H0: {h0}", f"- H1: {h1}",
            f"- Statistic: {stat:.4f}", f"- p-value: {p:.4g}", "- Significance level: 0.05",
            f"- Decision: {decision}", ""]
out += ["### Observed frequencies", "", md_table(observed), "### Expected frequencies", "", md_table(expected),
        "### Test 4: 95 percent confidence interval", f"- Mean {mean:.3f}, s {sd:.3f}, n {n}",
        f"- 95 percent CI: {mean - half:.3f} to {mean + half:.3f} minutes"]
with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")

for s, r, mi in log:
    print(f"{s}: rows={r}, missing={mi}")
print("All checks passed. Cleaned rows:", len(orders))
