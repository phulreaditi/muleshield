# MuleShield (Level 1 + Level 2)

MuleShield is a fintech fraud-detection application focused on identifying **mule accounts** in UPI-style payment networks—accounts that collect funds from multiple sources and rapidly forward them to obscure the money trail.

- **Level 1** established the full-stack foundation with deterministic heuristic detection rules, a synthetic UPI transaction generator (`--scale small --seed 42`), a FastAPI REST API, and a React dashboard.
- **Level 2** adds a larger, harder synthetic dataset (`--scale large`), leakage-free behavioral feature engineering, time-ordered and group-aware train/validation/test splits, Logistic Regression and XGBoost baselines compared honestly against Level 1 rules on the same held-out test accounts, and UI support for side-by-side rule vs. ML scores and model evaluation.

---

## Tech Stack

- **Backend**: Python 3.11+, FastAPI, SQLAlchemy, SQLite, Pydantic, Uvicorn
- **ML**: scikit-learn 1.6.1, xgboost 2.1.4, pandas 2.2.3, numpy 2.2.3, joblib 1.4.2
- **Frontend**: React 18, Vite (JavaScript), React Router, plain CSS
- **Testing**: pytest, httpx

---

## Setup & Run Instructions (Windows PowerShell)

All commands below assume you start in the `muleshield` project root directory.

### 1. Backend Setup

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Note:** If PowerShell blocks script execution (`Activate.ps1` or `npm`), run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `.\.venv\Scripts\python.exe` and `npm.cmd`.

### 2. Level 2 Quickstart (Large Dataset, Training, Evaluation, & Server)

Generate the Level 2 large dataset (3,000 accounts, 60,000 background transactions over 60 days, 105 fraud rings, ~30% hard mules, ~5% legitimate look-alikes) with seed 7:

```powershell
cd backend; .\.venv\Scripts\Activate.ps1
python -m app.data_generator --scale large --seed 7
python -m app.ml.train
uvicorn app.main:app --reload
```

> To reproduce the original Level 1 small dataset instead, run `python -m app.data_generator` (`--scale small --seed 42`).

To inspect the saved evaluation report or run the full 3-seed benchmark (seeds 7, 8, 9 in isolated in-memory databases):

```powershell
python -m app.ml.evaluate
python -m app.ml.evaluate --seeds 7 8 9
```

### 3. Frontend Setup & Run

Open a second PowerShell terminal in the `muleshield` project root:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. Vite proxies all `/api/*` requests to `http://localhost:8000`.

### 4. Running Tests

From `muleshield/backend` (with the virtual environment activated):

```powershell
pytest
```

---

## Level 2: Dataset, Features, Split Strategy, and Evaluation

### 1. Large Synthetic Dataset (`app/data_generator.py`)
- **Scale**: `3,000` accounts (~85% individual, ~15% merchant), `60,000` background transactions generated uniformly across 60 days (`~62,200` total transactions after pattern injection), and `105` randomized mule fraud rings (`~307–315` mule accounts) placed evenly across the 60-day timeline.
- **Varied fraud parameters**: forwarding fraction (`65–98%`), holding time (`1–25` minutes), victim count (`3–10`), chain length (`2–5`), and split fan-out topologies (`1–3` sinks).
- **Hard mules (~30% of rings)**: keep larger cuts (`15–35%`), hold funds `10–25` minutes, or space incoming transfers outside the 1-hour fan-in threshold so Level 1 rules score `< 60`.
- **Legitimate look-alikes (~5% / 150 accounts)**: busy merchants, landlords, seasonal pop-up merchants, event/trip organizers, and family collection pools spread evenly across the 60 days.
- **No trivial shortcuts**: injected mules and look-alikes also participate in normal background transactions across the 60 days, and mule account age distributions overlap broadly with ordinary accounts.
- **Group tracking**: each fraud instance stores a nullable `ring_id` on `Account` (used strictly for group-aware splitting and evaluation, never as a feature or API field).

### 2. Behavioral Features (`app/ml/features.py`)
All features for an account are computed strictly from transactions within `[as_of_time - 20 days, as_of_time]` with `timestamp <= as_of_time` (no future transactions, no graph/cycle features, and no account IDs, names, labels, `ring_id`, or Level 1 rule outputs):
- **Counts & volume**: `n_in`, `n_out`, `total_in`, `total_out`, `mean_in_amount`, `median_in_amount`, `max_in_amount`, `mean_out_amount`, `median_out_amount`, `max_out_amount`
- **Degree & flow balance**: `unique_senders`, `unique_receivers`, `in_out_degree_ratio`, `pass_through_ratio` (`total_out / total_in`)
- **Holding time & velocity**: `median_holding_minutes`, `min_holding_minutes` (receive-to-next-send; `NaN` when no matched pair exists, handled by training-median imputation for Logistic Regression and natively by XGBoost), `outflow_frac_within_10m`, `outflow_frac_within_30m`, `outflow_frac_within_60m`, `max_distinct_senders_1h`
- **Account profile**: `account_age_days` (at `as_of_time`), `is_individual`, `is_merchant`, `tx_per_day`

### 3. Time-Ordered & Group-Aware Split Strategy (`app/ml/split.py`)
1. **Equal 20-day observation windows**: The 60-day timeline `[T_start, T_end]` is partitioned into three contiguous 20-day periods (`Train`: Days 0–20 with `as_of = T_start + 20d`; `Validation`: Days 20–40 with `as_of = T_start + 40d`; `Test`: Days 40–60 with `as_of = T_end`). Every split observes an identical 20-day window (`window_days = 20`), preventing cumulative horizon drift (`n_in` and `total_in` inflation on later splits).
2. **Group-aware & account-disjoint assignment**: Every fraud group (`ring_id`) is located by its peak 4-hour transaction burst and assigned atomically to Train, Validation, or Test—no `ring_id` and no account ever appears in more than one split. Legitimate look-alikes are placed by their peak burst period, and ordinary accounts are disjointly partitioned (~1/3 each) while respecting `account.created_at <= split_as_of`.
3. **Validation-only tuning & fair baseline**: Logistic Regression (`SimpleImputer` + `StandardScaler` + `class_weight="balanced"`) and XGBoost (`scale_pos_weight = n_neg / n_pos`, small fixed validation grid search) select their decision thresholds on Validation only. Level 1 rules (`risk_score >= 60`) are evaluated on the exact same held-out Test accounts at `reference_time = T_test` using only transactions `<= T_test`.

---

## Level 2 Results

### 3-Seed Benchmark (Mean ± Std across Seeds 7, 8, 9)

| Model | PR-AUC | Precision | Recall | P@25 | Recall@90%P | Easy Mule Recall | Hard Mule Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Level 1 Rules** (`>= 60`) | `0.5698 ± 0.0471` | `0.727 ± 0.052` | `0.196 ± 0.020` | `0.733 ± 0.082` | `0.086` *(1/3 seeds)* | `0.272 ± 0.025` | `0.000 ± 0.000` |
| **Logistic Regression** | `0.8265 ± 0.0526` | `0.697 ± 0.033` | `0.806 ± 0.089` | `0.933 ± 0.068` | `0.269 ± 0.114` | `0.941 ± 0.034` | `0.481 ± 0.176` |
| **XGBoost** | `0.9514 ± 0.0125` | `0.865 ± 0.036` | `0.894 ± 0.047` | `1.000 ± 0.000` | `0.820 ± 0.080` | `0.974 ± 0.037` | `0.677 ± 0.087` |

### Default App Dataset Detail (Seed 7 Held-Out Test Set: 1,001 Accounts, 104 Mules)

| Model | PR-AUC | Thresh | Precision | Recall | P@10 | P@25 | P@50 | Recall@90%P | TP / FP / FN / TN | Easy Recall | Hard Recall | Lookalike FPR | Ordinary FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Level 1 Rules** | `0.6287` | `60.0` | `0.793` | `0.221` | `0.90` | `0.84` | `0.68` | `0.086` | `23 / 6 / 81 / 891` | `28.4%` (23/81) | `0.0%` (0/23) | `12.0%` (6/50) | `0.00%` (0/847) |
| **Logistic Regression** | `0.8759` | `0.547` | `0.691` | `0.923` | `1.00` | `1.00` | `0.88` | `0.346` | `96 / 43 / 8 / 854` | `98.8%` (80/81) | `69.6%` (16/23) | `40.0%` (20/50) | `2.72%` (23/847) |
| **XGBoost** | `0.9689` | `0.604` | `0.906` | `0.923` | `1.00` | `1.00` | `0.98` | `0.933` | `96 / 10 / 8 / 887` | `100.0%` (81/81) | `65.2%` (15/23) | `8.0%` (4/50) | `0.71%` (6/847) |

### Positive Counts & Sanity Checks

- **Positive counts per split** (all splits well above the `< 20` warning threshold):
  - **Seed 7**: Train `103/1002` (`easy=76, hard=27`), Val `100/997` (`easy=78, hard=22`), Test `104/1001` (`easy=81, hard=23`)
  - **Seed 8**: Train `106/1003` (`easy=83, hard=23`), Val `103/999` (`easy=84, hard=19`), Test `102/998` (`easy=68, hard=34`)
  - **Seed 9**: Train `98/993` (`easy=74, hard=24`), Val `112/1007` (`easy=93, hard=19`), Test `105/1000` (`easy=76, hard=29`)
- **Ordinary-account window consistency check** (`n_in`, `total_in`, `tx_per_day` medians across Train/Val/Test):
  - Seed 7: `n_in` = `6.00 / 6.00 / 6.00` (`0.0%` diff), `total_in` = `20,136 / 19,448 / 21,015` (`7.8%` diff), `tx_per_day` = `0.70 / 0.70 / 0.70` (`0.0%` diff) — **PASSED**
  - Seed 8: `0.0%` / `8.9%` / `7.3%` diff — **PASSED**
  - Seed 9: `0.0%` / `2.0%` / `7.3%` diff — **PASSED**
- **Label-shuffle sanity check** (XGBoost trained on shuffled `y_train`):
  - Seed 7: `0.0756` (test base rate `0.1039`)
  - Seed 8: `0.1075` (test base rate `0.1022`)
  - Seed 9: `0.1152` (test base rate `0.1050`)
- **Top-3 feature drop ablation** (dropping `outflow_frac_within_60m`, `outflow_frac_within_30m`, `min_holding_minutes`):
  - Seed 7: `0.8559` (`-0.1130`) | Seed 8: `0.8100` (`-0.1305`) | Seed 9: `0.8294` (`-0.1153`)
- **Rule-score ablation** (adding Level 1 rule `risk_score` as an extra feature):
  - Seed 7: `0.9701` (`+0.0012`) | Seed 8: `0.9481` (`+0.0076`) | Seed 9: `0.9433` (`-0.0014`)
- **Top features**: `outflow_frac_within_60m`, `outflow_frac_within_30m`, and `min_holding_minutes` (no `account_age_days` or `is_merchant` shortcut).

---

## Detection Rules (Level 1 Baseline)

All time-based rules use a **deterministic reference time** defined as the **latest transaction timestamp currently in the database**. Ground-truth `is_mule` and `ring_id` columns are never read by any detector. Scores are summed and capped at `100`; accounts with `risk_score >= 60` are flagged (`is_flagged = True`).

| Rule | Points | Threshold & Exact Window Calculation |
| :--- | :--- | :--- |
| **1. Pass-Through** | `35` | Forward sliding `[t_in, t_in + 10m]` window: incoming `>= ₹1,000` and outgoing `>= 90%` of incoming. |
| **2. Fan-In** | `30` (ind) / `10` (merch) | Forward sliding `[t_in, t_in + 60m]` window with `>= 5` distinct `sender_id`s. |
| **3. Fast Forward** | `25` | Median receive-to-next-send holding time `< 5.0` minutes across at least 1 matched pair. |
| **4. Circular Flow** | `40` | Bounded 3–4 hop time-ordered DFS cycle completing within `6` hours. |
| **5. New + High Activity** | `25` | `account_age < 7 days` and (`total_volume >= ₹20,000` or `tx_count >= 15`). |

---

## API Endpoints

All endpoints are served under `/api`:

- `GET /api/health` — Service health check.
- `GET /api/stats` — Totals for accounts, transactions, rule-flagged accounts, and flagged transaction volume.
- `GET /api/transactions?page=1&page_size=20&account_id=` — Paginated transactions sorted newest first, with optional `account_id` filter.
- `POST /api/transactions` — Creates a transaction and re-scores sender and receiver (both rule and ML scores).
- `GET /api/accounts?page=1&page_size=20&sort_by=rule|ml` — Paginated account list including `risk_score` and `ml_score`, sortable by rules or ML score.
- `GET /api/accounts/{id}` — Account metadata, rule reasons, `ml_score`, top ML contributing features, and recent transactions.
- `GET /api/alerts?sort_by=rule|ml` — Rule-flagged accounts (`risk_score >= 60`) with `ml_score`, sortable by rules or ML score.
- `GET /api/score/{id}` — Side-by-side rule score, ML score, availability status, and top 5 TreeSHAP contributing features in plain language.
- `GET /api/model/metrics` — Saved evaluation comparison table, PR-curve points, feature importance, window check, and sanity checks.
- `POST /api/detection/run` — Recomputes rule and ML detection scores across all accounts in the database.

---

## Limitations and Honest Caveats

- **Synthetic Data**: All accounts and transactions generated by `app.data_generator` are synthetic simulations, not real banking or NPCI/UPI traffic.
- **Same-Author Generator & Detector Design**: Because both the synthetic fraud generator and the feature engineering/rule thresholds were designed by the same author, ML performance (`PR-AUC ~0.95`) measures separation within our simulated behavior space and **does not transfer directly to real-world UPI fraud**, where fraudsters adapt continuously and background distributions are far heavier-tailed.
- **Background Dilution on Level 1 Rules**: In Level 2's large dataset, easy mules also participate in normal background transactions across 60 days; this frequently pushes their `median_holding_minutes` above 5 minutes and drops Level 1 rule recall on easy mules to `~27%` (while XGBoost leverages `min_holding_minutes` and `outflow_frac_within_30m/60m` to achieve `~97%` easy recall and `~68%` hard recall).
- **Trailing 20-Day ML Window**: `MLDetector` evaluates each account over `[reference_time - 20 days, reference_time]` to match the fixed training window. Consequently, historical mules whose fraud burst occurred more than 20 days before `reference_time` receive low `ml_score` at `reference_time` even if Level 1 rules still flag them across the full 60-day history.
- **Single-Node Prototype**: Uses local SQLite without authentication, rate limiting, graph features (Level 3), or streaming ingestion.
