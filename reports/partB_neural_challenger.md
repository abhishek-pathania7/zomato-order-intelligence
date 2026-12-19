# Part B, Stage 3: neural-network challenger

## 17. Architecture

```
CancelMLP(
  (fc1): Linear(in_features=36, out_features=64, bias=True)
  (bn1): BatchNorm1d(64, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
  (fc2): Linear(in_features=64, out_features=32, bias=True)
  (bn2): BatchNorm1d(32, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
  (out): Linear(in_features=32, out_features=1, bias=True)
)
```

Input features after preprocessing: 36. Linear layers use He (Kaiming) initialisation; batch normalisation comes before the ReLU on both hidden layers; the output layer has neither.

- Parameters by formula: 4673
- Parameters by sum(p.numel() for p in model.parameters()): 4673 (assertion: equal)

## 18. Loss and optimiser

BCEWithLogitsLoss (sigmoid plus binary cross-entropy) with pos_weight 14.28 (negatives per positive in the training part); Adam optimiser, learning rate 0.001.

## 19. and 20. Training

Mini-batches of 256, shuffled; 20 percent of the training set held out for validation (stratified, seed 42). Scheduler: ReduceLROnPlateau on validation precision-recall AUC (factor 0.5, patience 3). Early stopping patience 8, cap 60 epochs.

| epoch | train_loss | val_pr_auc | learning_rate |
|---|---|---|---|
| 1 | 1.3025 | 0.1817 | 0.0010 |
| 2 | 1.1478 | 0.2455 | 0.0010 |
| 3 | 1.0915 | 0.2698 | 0.0010 |
| 4 | 1.0534 | 0.2866 | 0.0010 |
| 5 | 1.0280 | 0.2976 | 0.0010 |
| 6 | 1.0009 | 0.3025 | 0.0010 |
| 7 | 0.9804 | 0.3006 | 0.0010 |
| 8 | 0.9595 | 0.3008 | 0.0010 |
| 9 | 0.9482 | 0.3012 | 0.0010 |
| 10 | 0.9279 | 0.2968 | 0.0010 |
| 11 | 0.9133 | 0.2967 | 0.0005 |
| 12 | 0.9059 | 0.2983 | 0.0005 |
| 13 | 0.9008 | 0.2931 | 0.0005 |
| 14 | 0.8916 | 0.2905 | 0.0005 |

Best validation precision-recall AUC 0.3025 at epoch 6. Early stopping triggered at epoch 14.
Best weights saved to models/cancel_mlp.pt; reloaded into a fresh model, the validation logits differ by at most 0.00e+00 (assertion passed).

## 21. Comparison on the test set

Thresholds: Stage 2 uses the cost-chosen 0.13; the network uses 0.66 chosen by the same cost rule on validation predictions. Cost is INR per 1,000 orders.

| model | pr_auc | threshold | recall | precision | cost_inr_per_1000 |
|---|---|---|---|---|---|
| Stage 2 LogisticRegression | 0.3350 | 0.1300 | 0.5287 | 0.2627 | 5173.4950 |
| Stage 3 neural network | 0.2723 | 0.6600 | 0.4713 | 0.2039 | 5976.1706 |


> TODO (your own words, at most 150 words): which model should be served and why? Cover accuracy, interpretability and operating cost.
