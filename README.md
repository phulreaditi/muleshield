# MuleShield (Level 1)

MuleShield is a fintech fraud-detection application focused on identifying **mule accounts** in UPI-style payment networks—accounts that collect funds from multiple sources and rapidly forward them to obscure the money trail.

Level 1 establishes the full-stack foundation using transparent, heuristic detection rules, a synthetic UPI transaction generator, a REST API, and a React dashboard.

---

## Tech Stack

- **Backend**: Python 3.11+, FastAPI, SQLAlchemy, SQLite, Pydantic, Uvicorn
- **Frontend**: React 18, Vite (JavaScript), React Router, plain CSS
- **Testing**: pytest, httpx

---

## Setup & Run Instructions (Windows PowerShell)

All commands below assume you start in the `muleshield` project root directory.

### 1. Backend Setup & Seeding

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Note:** If PowerShell blocks script execution (`Activate.ps1` or `npm`), run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `.\.venv\Scripts\python.exe` and `npm.cmd`.

Seed the SQLite database (`backend/muleshield.db`) with synthetic accounts, transactions, and initial detection scores:

```powershell
python -m app.data_generator
```

Start the FastAPI backend server:

```powershell
uvicorn app.main:app --reload
```

Verify the backend health endpoint at `http://localhost:8000/api/health` (`{"status": "ok"}`).

### 2. Frontend Setup & Run

Open a second PowerShell terminal in the `muleshield` project root:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. Vite proxies all `/api/*` requests to `http://localhost:8000`.

### 3. Running Tests

From `muleshield/backend` (with the virtual environment activated):

```powershell
pytest
```

---

## Detection Rules & Time Window Calculations

All time-based rules use a **deterministic reference time** defined as the **latest transaction timestamp currently in the database** (falling back to UTC now only when the transactions table is empty), rather than `datetime.now()`. Ground-truth `is_mule` flags are never read by any detector.

Each rule outputs whether it triggered, a point value, and a number-backed reason string. Scores are summed and capped at `100`; accounts with `risk_score >= 60` are flagged (`is_flagged = True`).

| Rule | Points | Threshold & Exact Window Calculation |
| :--- | :--- | :--- |
| **1. Pass-Through** | `35` | For each incoming transaction timestamp `t_in`, evaluates the forward sliding window `[t_in, t_in + 10 minutes]`. Triggers if total incoming in that window is `>= ₹1,000` and total outgoing in the same `[t_in, t_in + 10 minutes]` window is `>= 90%` of the incoming amount. |
| **2. Fan-In** | `30` (individual) / `10` (merchant) | For each incoming transaction timestamp `t_in`, evaluates `[t_in, t_in + 60 minutes]`. Triggers if `>= 5` distinct `sender_id`s appear in that window. Merchant accounts receive a reduced weight (`10` vs `30`) to limit false positives on busy shops. |
| **3. Fast Forward** | `25` | Matches each outgoing transaction (chronologically) to the most recent preceding incoming transaction (`in_ts <= out_ts`) and computes holding delay in minutes. Triggers if at least 1 matched pair exists and the **median** holding time is `< 5.0` minutes. |
| **4. Circular Flow** | `40` | Runs a bounded depth-first search (length 3 to 4 hops) over the global directed transfer graph starting at the target account. Edges along the path must have non-decreasing timestamps and the entire loop must complete within `[t_first, t_first + 6 hours]`. |
| **5. New + High Activity** | `25` | Computes `account_age = reference_time - account.created_at`. Triggers if `account_age < 7 days` **and** either total volume `>= ₹20,000` or transaction count `>= 15`. |

---

## API Endpoints

All endpoints are served under `/api`:

- `GET /api/health` — Service health check.
- `GET /api/stats` — Totals for accounts, transactions, flagged accounts, and total transaction volume involving flagged accounts.
- `GET /api/transactions?page=1&page_size=20&account_id=` — Paginated transactions sorted newest first, with optional exact `account_id` filter.
- `POST /api/transactions` — Creates a transaction (validates `sender_id != receiver_id`, `amount > 0`, and both accounts exist) and returns the created transaction plus updated risk summaries. **Note:** `POST /api/transactions` only re-scores the **two accounts directly involved** (`sender_id` and `receiver_id`). Indirectly affected accounts (for example, other members of a newly closed cycle or accounts impacted by an updated reference time) update only after calling `POST /api/detection/run`.
- `GET /api/accounts?page=1&page_size=20` — Paginated account list sorted by `risk_score` descending.
- `GET /api/accounts/{id}` — Account metadata, risk score, plain-English triggered reasons, and recent incoming/outgoing transactions.
- `GET /api/alerts` — All flagged accounts (`risk_score >= 60`) sorted by `risk_score` descending.
- `POST /api/detection/run` — Recomputes detection scores across all accounts in the database.

---

## Limitations

- **Synthetic Data**: All accounts and transactions generated by `app.data_generator` are synthetic simulations, not real banking or NPCI/UPI records.
- **Heuristic False Positives & False Negatives**: Fixed rule thresholds inevitably miss evasive mules (e.g., accounts that retain a 25% cut, wait 15–20 minutes before forwarding, or split payouts slowly) while flagging legitimate high-velocity edge cases (e.g., new seasonal merchants, landlords collecting and forwarding rent, or group trip organizers).
- **Incremental vs. Global Re-scoring**: `POST /api/transactions` re-evaluates only the sender and receiver; network-wide updates require `POST /api/detection/run`.
- **Single-Node Prototype**: Uses local SQLite without authentication, rate limiting, or streaming ingestion.

---

## Roadmap

- **Level 2 — Feature Engineering & ML Scoring**: Train supervised classifiers (e.g., gradient-boosted trees) on behavioral features evaluated against `is_mule` holdout splits.
- **Level 3 — Graph Analytics & Community Detection**: Add multi-hop graph centrality, PageRank, and strongly connected component analysis across the transfer network.
- **Level 4 — LLM Investigation Summaries**: Generate analyst-ready case narratives from account timelines and graph motifs.
- **Level 5 — Real-Time Streaming**: Ingest live payment events via Kafka/Redpanda with sliding-window stateful stream processing.
- **Level 6 — Production Packaging**: Containerize services with Docker, migrate storage to PostgreSQL, and add authentication and role-based access control.
