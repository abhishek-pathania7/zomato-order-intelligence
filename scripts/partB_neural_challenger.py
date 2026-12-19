"""Part B, Stage 3: neural-network challenger for the cancellation task."""
import json
import os

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.features import make_pipeline
from src.reporting import md_table

os.makedirs("models", exist_ok=True)
FN_COST, FP_COST = 120, 15
TARGET = "cancelled"
torch.manual_seed(42)
np.random.seed(42)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
freq_counts = train["restaurant_id"].value_counts().to_dict()

# 20 percent of the training set is held out for validation (stratified, seed 42)
nn_train, nn_val = train_test_split(train, test_size=0.2, stratify=train[TARGET], random_state=42)
# same Stage 2 preprocessing steps (build_features first, then impute / scale / one-hot),
# fitted on the network's training part only so the validation rows stay untouched
prep = make_pipeline(LogisticRegression(), freq_counts, drop_first=False)[:-1]
prep.fit(nn_train.drop(columns=[TARGET]))


def to_tensors(df):
    x = prep.transform(df.drop(columns=[TARGET])).astype(np.float32)
    return torch.tensor(x), torch.tensor(df[TARGET].to_numpy(), dtype=torch.float32)


x_tr, y_tr = to_tensors(nn_train)
x_val, y_val = to_tensors(nn_val)
x_te, y_te = to_tensors(test)
n_features = x_tr.shape[1]


# ---- task 17: the model ----
class CancelMLP(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(n_in, 64), nn.BatchNorm1d(64)
        self.fc2, self.bn2 = nn.Linear(64, 32), nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)
        for layer in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")  # He initialisation
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = torch.relu(self.bn1(self.fc1(x)))   # linear, batch norm, then ReLU
        x = torch.relu(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(1)           # logits: no batch norm, no ReLU


model = CancelMLP(n_features)
formula = (n_features * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) + (2 * 64) + (2 * 32)
counted = sum(p.numel() for p in model.parameters())
assert formula == counted, "parameter counts differ"
print(f"Parameters by formula {formula} = by sum(p.numel()) {counted}")

# ---- task 18: loss and optimiser ----
pos_weight = torch.tensor((y_tr == 0).sum().item() / (y_tr == 1).sum().item())
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)  # sigmoid + BCE, positive class weighted
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# ---- tasks 19 and 20: training loop, scheduler, early stopping ----
loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=256, shuffle=True)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
MAX_EPOCHS, PATIENCE = 60, 8


def val_pr_auc():
    model.eval()
    with torch.no_grad():                                   # evaluation without gradient tracking
        logits = model(x_val)
    return average_precision_score(y_val.numpy(), torch.sigmoid(logits).numpy())


best, bad_epochs, history, stopped_at = -1.0, 0, [], None
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    lr_now = optimizer.param_groups[0]["lr"]
    total = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()            # 1 zero the gradients
        logits = model(xb)               # 2 forward pass
        loss = criterion(logits, yb)     # 3 loss
        loss.backward()                  # 4 backward pass
        optimizer.step()                 # 5 optimiser step
        total += loss.item() * len(xb)
    score = val_pr_auc()
    scheduler.step(score)
    history.append((epoch, total / len(x_tr), score, lr_now))
    if score > best:
        best, bad_epochs = score, 0
        torch.save(model.state_dict(), "models/cancel_mlp.pt")
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            stopped_at = epoch
            break
best_epoch = max(history, key=lambda h: h[2])[0]

# reload the best weights into a freshly built model and compare logits
model.load_state_dict(torch.load("models/cancel_mlp.pt"))
model.eval()
fresh = CancelMLP(n_features)
fresh.load_state_dict(torch.load("models/cancel_mlp.pt"))
fresh.eval()
with torch.no_grad():
    diff = (model(x_val) - fresh(x_val)).abs().max().item()
assert diff < 1e-6, "reloaded logits differ"
print(f"Checkpoint reload assertion passed (max logit difference {diff:.2e}). Best epoch {best_epoch}; early stop at {stopped_at}.")


# ---- task 21: compare with the Stage 2 model on the test set ----
def metrics_at(y_true, prob, threshold):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    cost = (FN_COST * fn + FP_COST * fp) / len(y_true) * 1000
    return dict(threshold=threshold, recall=recall, precision=precision, cost_inr_per_1000=cost)


with torch.no_grad():
    p_val = torch.sigmoid(model(x_val)).numpy()
    p_te = torch.sigmoid(model(x_te)).numpy()
grid = np.round(np.arange(0.05, 0.9501, 0.01), 2)
costs = [metrics_at(y_val.numpy(), p_val, t)["cost_inr_per_1000"] for t in grid]
nn_threshold = float(grid[int(np.argmin(costs))])          # chosen on validation predictions only
row_nn = dict(model="Stage 3 neural network", pr_auc=average_precision_score(y_te.numpy(), p_te),
              **metrics_at(y_te.numpy(), p_te, nn_threshold))

stage2 = joblib.load("models/cancel_pipeline.joblib")
with open("models/cancel_threshold.json") as f:
    s2_threshold = json.load(f)["threshold"]
p_s2 = stage2.predict_proba(test.drop(columns=[TARGET]))[:, 1]
s2_name = type(stage2.steps[-1][1]).__name__
row_s2 = dict(model=f"Stage 2 {s2_name}", pr_auc=average_precision_score(y_te.numpy(), p_s2),
              **metrics_at(y_te.numpy(), p_s2, s2_threshold))
cmp_table = pd.DataFrame([row_s2, row_nn]).set_index("model")

# ---- report ----
hist = pd.DataFrame(history, columns=["epoch", "train_loss", "val_pr_auc", "learning_rate"]).set_index("epoch")
out = ["# Part B, Stage 3: neural-network challenger", "",
       "## 17. Architecture", "", "```", str(model), "```", "",
       f"Input features after preprocessing: {n_features}. Linear layers use He (Kaiming) initialisation; "
       "batch normalisation comes before the ReLU on both hidden layers; the output layer has neither.", "",
       f"- Parameters by formula: {formula}",
       f"- Parameters by sum(p.numel() for p in model.parameters()): {counted} (assertion: equal)", "",
       "## 18. Loss and optimiser", "",
       f"BCEWithLogitsLoss (sigmoid plus binary cross-entropy) with pos_weight {pos_weight.item():.2f} (negatives per positive in the training part); Adam optimiser, learning rate 0.001.", "",
       "## 19. and 20. Training", "",
       f"Mini-batches of 256, shuffled; 20 percent of the training set held out for validation (stratified, seed 42). "
       "Scheduler: ReduceLROnPlateau on validation precision-recall AUC (factor 0.5, patience 3). Early stopping patience 8, cap 60 epochs.", "",
       md_table(hist),
       f"Best validation precision-recall AUC {best:.4f} at epoch {best_epoch}. "
       + (f"Early stopping triggered at epoch {stopped_at}." if stopped_at else "The cap of 60 epochs was reached without early stopping."),
       f"Best weights saved to models/cancel_mlp.pt; reloaded into a fresh model, the validation logits differ by at most {diff:.2e} (assertion passed).", "",
       "## 21. Comparison on the test set", "",
       f"Thresholds: Stage 2 uses the cost-chosen {s2_threshold}; the network uses {nn_threshold} chosen by the same cost rule on validation predictions. Cost is INR per 1,000 orders.", "",
       md_table(cmp_table), "",
       "> TODO (your own words, at most 150 words): which model should be served and why? Cover accuracy, interpretability and operating cost.", ""]
with open("reports/partB_neural_challenger.md", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print(cmp_table.round(4).to_string())
