"""Part C: customer segmentation, anomaly detection and restaurant recommendation."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import skew
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.reporting import md_table

FEATURES = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
out = ["# Part C: customer intelligence", ""]

# ---- task 1: K-means with WCSS and the Dunn index ----
cust = pd.read_csv("data/customers.csv")
Z = StandardScaler().fit_transform(cust[FEATURES])
D = cdist(Z, Z)


def dunn_index(labels):
    same = labels[:, None] == labels[None, :]
    return D[~same].min() / D[same].max()   # min between-cluster distance / max within-cluster distance


rows, models = [], {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
    models[k] = km
    rows.append(dict(K=k, wcss=km.inertia_, dunn_index=dunn_index(km.labels_)))
k_table = pd.DataFrame(rows).set_index("K")
drops = k_table["wcss"].diff().abs()
second = drops - drops.shift(-1)         # drop into K minus drop out of K: large = sharp elbow at K
chosen_k = int(second.idxmax())
out += ["## 1. Segmentation: K-means for K = 2 to 7", "", md_table(k_table),
        f"Rule used to read the elbow: the K where the drop in WCSS shrinks the most (largest bend). It points to K = {chosen_k}.",
        f"Dunn index at the chosen K: {k_table.loc[chosen_k, 'dunn_index']:.4f}.", "",
        "> TODO (your own words): choose K and justify it using both the WCSS elbow and the Dunn index.", ""]

# ---- task 2: segment profiles and PCA ----
km = models[chosen_k]
cust["segment"] = km.labels_
profile = cust.groupby("segment")[FEATURES].mean()
profile.insert(0, "customers", cust.groupby("segment").size())
z_centres = pd.DataFrame(km.cluster_centers_, columns=FEATURES)
names, actions = {}, {}
late = z_centres["late_night_share"].idxmax()
freq = z_centres["monthly_orders"].drop(index=late).idxmax()
for s in range(chosen_k):
    if s == late:
        names[s], actions[s] = "Late-night big spenders", "Add late-night rider capacity and premium late-night offers"
    elif s == freq:
        names[s], actions[s] = "Frequent deal-seekers", "Offer a loyalty or subscription plan with capped promo codes"
    else:
        names[s], actions[s] = f"Occasional light users (segment {s})", "Run a win-back campaign with one targeted welcome-back offer"
profile.insert(1, "business_name", pd.Series(names))
profile["suggested_action"] = pd.Series(actions)
pca = PCA().fit(Z)
evr = pca.explained_variance_ratio_
assert abs(evr.sum() - 1) < 1e-6, "explained variance ratios must sum to 1"
n95 = int(np.argmax(np.cumsum(evr) >= 0.95) + 1)
evr_table = pd.DataFrame({"explained_variance_ratio": evr, "cumulative": np.cumsum(evr)},
                         index=[f"PC{i + 1}" for i in range(len(evr))])
centres_2d = pd.DataFrame(pca.transform(km.cluster_centers_)[:, :2], columns=["PC1", "PC2"])
centres_2d.index.name = "segment"
out += [f"## 2. Segment profiles (K = {chosen_k}) and PCA", "", md_table(profile),
        "Business names and actions are first drafts from the table above.", "",
        "> TODO (your own words): check the names and actions against the means.", "",
        md_table(evr_table), f"Components needed for 95 percent of the variance: {n95}.", "",
        "PCA coordinates of the cluster centroids:", "", md_table(centres_2d),
        "> TODO (your own words): two sentences on a limitation of PCA for these data.", ""]

# ---- task 3: anomaly detection with three methods ----
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
num = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
orders[num] = orders[num].fillna(orders[num].median())
truth = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
truth_present = truth & set(orders["order_id"])
value = orders["order_value_inr"]


def score(flag):
    flagged = set(orders.loc[flag, "order_id"])
    tp = len(flagged & truth_present)
    precision = tp / len(flagged) if flagged else 0.0
    recall = tp / len(truth_present)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(flagged=len(flagged), true_positives=tp, precision=precision, recall=recall, f1=f1)


z = (value - value.mean()) / value.std(ddof=0)
q1, q3 = value.quantile([0.25, 0.75])
iqr = q3 - q1
iso = IsolationForest(contamination=0.01, random_state=42).fit(orders[num])
flag_iso = iso.predict(orders[num]) == -1
anomaly_table = pd.DataFrame({"z-score (|z| > 3)": score(z.abs() > 3),
                              "IQR rule (1.5 x IQR)": score((value < q1 - 1.5 * iqr) | (value > q3 + 1.5 * iqr)),
                              "isolation forest (0.01)": score(flag_iso)}).T
out += ["## 3. Anomaly detection", "",
        f"Cleaned orders (train and test together): {len(orders)}; abnormal baskets in anomaly_truth.csv that are present: {len(truth_present)}.", "",
        md_table(anomaly_table)]

# ---- task 4: sensitivity ----
sens = {}
for c in (0.005, 0.01, 0.02):
    flag = IsolationForest(contamination=c, random_state=42).fit(orders[num]).predict(orders[num]) == -1
    sens[f"contamination {c}"] = score(flag)
sens_table = pd.DataFrame(sens).T
value_skew = float(skew(value))
out += ["## 4. Sensitivity of the isolation forest", "", md_table(sens_table),
        f"Skewness of order_value_inr on the cleaned orders: {value_skew:.3f}.", "",
        "> TODO (your own words, at most 120 words): which method would you deploy, judging from your own tables, and are the z-score failure conditions (strong skew, masking of the mean and standard deviation) present here?", ""]

# ---- task 5: item-based collaborative filtering ----
inter = pd.read_csv("data/interactions.csv")
n_users, n_items = int(inter["user_id"].max()), int(inter["restaurant_id"].max())
sparsity = 1 - len(inter) / (n_users * n_items)


def fit_cf(ratings):
    """Return user means, centred matrix, item-item cosine similarity and the global mean."""
    R = np.zeros((n_users, n_items))
    rated = np.zeros((n_users, n_items), dtype=bool)
    R[ratings["user_id"] - 1, ratings["restaurant_id"] - 1] = ratings["rating"]
    rated[ratings["user_id"] - 1, ratings["restaurant_id"] - 1] = True
    counts = rated.sum(axis=1)
    user_mean = np.where(counts > 0, R.sum(axis=1) / np.maximum(counts, 1), np.nan)
    centred = np.where(rated, R - np.nan_to_num(user_mean)[:, None], 0.0)
    sim = cosine_similarity(centred.T)           # unrated entries count as 0
    return user_mean, centred, rated, sim, float(ratings["rating"].mean())


def predict(u, i, user_mean, centred, rated, sim, global_mean):
    if np.isnan(user_mean[u]):
        return global_mean
    cand = np.where(rated[u] & (sim[i] > 0))[0]
    cand = cand[cand != i]
    if len(cand) == 0:
        return user_mean[u]
    order_ = np.lexsort((cand, -sim[i, cand]))[:10]   # highest similarity, ties by smaller restaurant_id
    nb = cand[order_]
    return user_mean[u] + (sim[i, nb] * centred[u, nb]).sum() / np.abs(sim[i, nb]).sum()


train_r, test_r = train_test_split(inter, test_size=0.2, random_state=42)
fit80 = fit_cf(train_r)
preds = np.array([predict(u - 1, i - 1, *fit80) for u, i in zip(test_r["user_id"], test_r["restaurant_id"])])
actual = test_r["rating"].to_numpy()
rmse_global = float(np.sqrt(np.mean((actual - fit80[4]) ** 2)))
rmse_item = float(np.sqrt(np.mean((actual - preds) ** 2)))
assert rmse_item < rmse_global, "item-based should beat the global mean"

full = fit_cf(inter)
recs = {}
for u in (1, 2, 3):
    todo = np.where(~full[2][u - 1])[0]
    scores = pd.DataFrame({"restaurant_id": todo + 1,
                           "predicted": [round(predict(u - 1, i, *full), 6) for i in todo]})
    recs[u] = scores.sort_values(["predicted", "restaurant_id"], ascending=[False, True]).head(5).reset_index(drop=True)
out += ["## 5. Item-based collaborative filtering", "",
        f"- Matrix sparsity ({len(inter)} ratings, {n_users} users x {n_items} restaurants): {sparsity:.4f}",
        "- Neighbour rule: the user's training-rated restaurants with positive similarity to the target, at most 10, highest similarity first (ties by smaller restaurant_id); prediction = user mean + sum(sim x centred rating) / sum(|sim|); fall back to the user mean, then to the global training mean.",
        f"- Test RMSE, global-mean predictor: {rmse_global:.4f}",
        f"- Test RMSE, item-based predictor: {rmse_item:.4f}", "",
        "> TODO (your own words): which is lower, and one reason grounded in the sparsity figure.", "",
        "Top-5 recommendations (restaurants the user has not rated anywhere in interactions.csv):", ""]
for u, tab in recs.items():
    out += [f"User {u}:", "", md_table(tab)]
with open("reports/partC_customer_intelligence.md", "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")

print("K table:\n", k_table.round(4).to_string())
print("Chosen K:", chosen_k, "| PCs for 95%:", n95)
print(anomaly_table.round(4).to_string())
print(f"Sparsity {sparsity:.4f}; RMSE global {rmse_global:.4f}, item-based {rmse_item:.4f}")
for u, tab in recs.items():
    print(f"User {u}:", tab["restaurant_id"].tolist(), tab["predicted"].round(3).tolist())
