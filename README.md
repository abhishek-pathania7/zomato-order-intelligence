# Zomato Order Intelligence Platform (IIT Patna capstone)

A food-delivery order system built in five Parts: data audit, prediction models, segmentation and recommendation, a support assistant, and a served API. All data is synthetic.

## Python environment

Python 3.12 on Windows with a virtual environment. Pinned versions are in `requirements.txt`.

## How to reproduce Part A

Run these from the repository root:

1. `python data/generate_data.py` (seed 2026, writes the eight data files)
2. `python scripts/partA_clean_and_audit.py` (cleans, splits, imputes, tests, writes `reports/partA_data_audit.md`)

The generator prints: orders.csv has 12,400 rows with 12,000 unique order_id and 400 exact duplicates; the cancel rate of the clean orders is 0.0653; interactions.csv has 19,694 rows (sparsity 0.9179); there are 600 tickets, 18 help-centre documents and 16 golden questions.

## Data dictionary: orders.csv (raw, deliberately dirty)

| Column | Meaning |
|---|---|
| order_id | Order identifier |
| customer_id | Joins to customers.csv |
| restaurant_id | Joins to restaurants.csv |
| order_ts | Order time, stored as text in two formats (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM) |
| city | City, with inconsistent case, stray spaces and the spelling Bangalore |
| items | Number of items in the order |
| order_value_inr | Basket value in rupees; some rows are text such as INR 1,240 |
| distance_km | Distance from restaurant to customer |
| prep_time_min | Kitchen preparation time |
| rider_load | Orders already assigned to the rider |
| weather | clear, rain, heavy_rain, or the text NA for missing |
| payment_mode | upi, card, cod or wallet |
| promo_used | 1 if a promo code was used, else 0 |
| delivery_time_min | Target of Part B Stage 1 (delivery time) |
| cancelled | Target of Part B Stage 2 (1 if the order was cancelled) |
| refund_issued | 1 if a refund was issued; recorded after the outcome |

## Other data files

- `restaurants.csv`: restaurant_id, cuisine, rating, avg_prep_min, price_tier.
- `customers.csv`: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share (three hidden behaviour segments, used in Part C).
- `interactions.csv`: user_id, restaurant_id, rating (1 to 5). A separate rating panel; its user_id is not the customer_id of customers.csv.
- `tickets.csv`: ticket_id, text, category (delivery_delay, refund, wrong_item, payment_failure, food_quality, account).
- `help_center.json`: 18 policy documents (doc_id, text).
- `golden_set.json`: 16 questions with the expected_doc_id that answers each.
- `anomaly_truth.csv`: order_id of the 120 orders into which an abnormal basket was injected; used only to score anomaly detection in Part C.

## Files written by Part A

- `train.csv` and `test.csv`: cleaned 80/20 split (seed 42, stratified on cancelled) with the is_value_outlier flag; missing values kept.
- `train_imputed.csv` and `test_imputed.csv`: the same split with missing values filled using training-set statistics only.

## Repository layout

- `data/`: generator, generated files, train/test split (Part A)
- `src/`: `cleaning.py`, `features.py` (the one `build_features`), `reporting.py`
- `scripts/`: one runnable script per Part (`partA_*.py` to `partE_*.py`)
- `reports/`: Markdown report per Part and per modelling Stage
- `models/`: saved pipelines, threshold and network weights; `experiments/`: experiment log
- `app/`: FastAPI service and the support assistant; `guardrails/`: input and output guards
- `mlops/`: release gates, monitoring, drift; `tests/`: API checks; `docs/`: model cards, decisions, verification log
- `prompts/`: triage, answer and judge prompts

## Reproduction commands, in order

Python 3.12 in a virtual environment, then `pip install -r requirements.txt`. Run every command from the repository root with `PYTHONPATH=.` (PowerShell: `$env:PYTHONPATH="."`). For the assistant parts, set `FORCE_STUB=1` to use the deterministic stand-in instead of the local language model.

1. `python data/generate_data.py` prints orders.csv with 12,400 rows, 12,000 unique order_id and 400 duplicates.
2. `python scripts/partA_clean_and_audit.py` prints the cleaning log and "All checks passed. Cleaned rows: 11960".
3. `python scripts/partB_eta_model.py` prints the design-matrix rank, the baseline and final test RMSE (4.914 minutes, 66.7 percent below baseline) and the model size.
4. `python scripts/partB_cancel_risk.py` prints the passed hand-computed checks, the best approach, the cost-chosen threshold and the test cost.
5. `python scripts/partB_neural_challenger.py` prints equal parameter counts (4673), the checkpoint reload check and a comparison table.
6. `python scripts/partC_customer_intelligence.py` prints the chosen K, the anomaly table, the RMSE values (global mean 1.1751, item-based 1.0055) and the three top-5 lists.
7. `python scripts/partD_build_index.py` rebuilds the Chroma collection and prints its count (18).
8. `python scripts/partD_support_assistant.py` prints the best retriever (rerank), the guardrail threshold (0.3) and the threshold sweep.
9. `python tests/api_checks.py` prints "All API checks passed."
10. `python mlops/pipeline_gates.py` prints PASS for the three gates (exit status 0).
11. `python scripts/partE_serving_and_responsible_ai.py` prints latency percentiles, the drift flags, the fairness measures and the oversight bands, and writes `docs/verification_log.md`.

## Free-path choices

- Language model: the deterministic stub (`FORCE_STUB=1`) for triage, answers and the judge; the optional local model is Qwen/Qwen2.5-0.5B-Instruct through transformers.
- Embedding model: sentence-transformers/all-MiniLM-L6-v2; cross-encoder: cross-encoder/ms-marco-MiniLM-L-6-v2; vector store: ChromaDB (cosine, persisted in `chroma_store/`, git-ignored).
- Docker: not installed on the development machine, so the image build was not executed; the Dockerfile is committed and the API was run locally with Uvicorn.

## Running the API

`pip install -r requirements.txt`, then `uvicorn app.main:app --port 8000` from the repository root with `PYTHONPATH=.`; open `http://127.0.0.1:8000/docs` to try `/health`, `/info`, `/predict/eta`, `/predict/cancel-risk` and `/support/ask`.
