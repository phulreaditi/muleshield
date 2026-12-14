import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  createTransaction,
  fetchTransactions,
  formatDateTime,
  formatINR,
} from "../api";
import DataTable from "../components/DataTable";
import RiskBadge from "../components/RiskBadge";

const PAGE_SIZE = 20;

export default function Transactions() {
  const [searchInput, setSearchInput] = useState("");
  const [appliedAccountId, setAppliedAccountId] = useState("");
  const [page, setPage] = useState(1);
  const [data, setData] = useState({ items: [], total: 0, total_pages: 1 });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  // Add transaction form state
  const [senderId, setSenderId] = useState("");
  const [receiverId, setReceiverId] = useState("");
  const [amount, setAmount] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState("");
  const [createResult, setCreateResult] = useState(null);

  const loadTransactions = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const result = await fetchTransactions({
        page,
        pageSize: PAGE_SIZE,
        accountId: appliedAccountId,
      });
      setData(result);
    } catch (err) {
      setError(err.message || "Failed to load transactions.");
    } finally {
      setLoading(false);
    }
  }, [page, appliedAccountId]);

  useEffect(() => {
    loadTransactions();
  }, [loadTransactions]);

  function handleSearchSubmit(e) {
    e.preventDefault();
    setPage(1);
    setAppliedAccountId(searchInput.trim());
  }

  function handleClearSearch() {
    setSearchInput("");
    setAppliedAccountId("");
    setPage(1);
  }

  async function handleCreateTransaction(e) {
    e.preventDefault();
    setFormError("");
    setCreateResult(null);

    if (!senderId.trim() || !receiverId.trim() || !amount) {
      setFormError("Please enter sender ID, receiver ID, and amount.");
      return;
    }

    setSubmitting(true);
    try {
      const result = await createTransaction({
        sender_id: senderId,
        receiver_id: receiverId,
        amount,
      });
      setCreateResult(result);
      setAmount("");
      setPage(1);
      await loadTransactions();
    } catch (err) {
      setFormError(err.message || "Failed to submit transaction.");
    } finally {
      setSubmitting(false);
    }
  }

  const columns = [
    {
      key: "timestamp",
      header: "Time",
      render: (row) => formatDateTime(row.timestamp),
    },
    {
      key: "sender_id",
      header: "Sender",
      render: (row) => (
        <Link to={`/accounts/${row.sender_id}`} className="link-id">
          {row.sender_id}
        </Link>
      ),
    },
    {
      key: "receiver_id",
      header: "Receiver",
      render: (row) => (
        <Link to={`/accounts/${row.receiver_id}`} className="link-id">
          {row.receiver_id}
        </Link>
      ),
    },
    {
      key: "amount",
      header: "Amount",
      align: "right",
      render: (row) => <span className="mono">{formatINR(row.amount)}</span>,
    },
  ];

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1>Transactions</h1>
          <p className="muted">Browse UPI transfers newest-first or simulate a new transaction.</p>
        </div>
      </div>

      <section className="card">
        <div className="card-header">
          <h2>Add Transaction</h2>
          <span className="muted">Re-scores sender and receiver immediately</span>
        </div>
        <form className="tx-form" onSubmit={handleCreateTransaction}>
          <div className="form-field">
            <label htmlFor="sender-id">Sender ID</label>
            <input
              id="sender-id"
              type="text"
              placeholder="e.g. ACC0001"
              value={senderId}
              onChange={(e) => setSenderId(e.target.value)}
              disabled={submitting}
            />
          </div>
          <div className="form-field">
            <label htmlFor="receiver-id">Receiver ID</label>
            <input
              id="receiver-id"
              type="text"
              placeholder="e.g. ACC0002"
              value={receiverId}
              onChange={(e) => setReceiverId(e.target.value)}
              disabled={submitting}
            />
          </div>
          <div className="form-field">
            <label htmlFor="tx-amount">Amount (INR)</label>
            <input
              id="tx-amount"
              type="number"
              min="1"
              step="0.01"
              placeholder="e.g. 2500"
              value={amount}
              onChange={(e) => setAmount(e.target.value)}
              disabled={submitting}
            />
          </div>
          <div className="form-actions">
            <button type="submit" className="btn btn-primary" disabled={submitting}>
              {submitting ? "Submitting..." : "Send Payment"}
            </button>
          </div>
        </form>

        {formError && <div className="inline-alert error">{formError}</div>}

        {createResult && (
          <div className="inline-alert success">
            <div>
              <strong>Transaction #{createResult.transaction.id} recorded</strong> (
              {formatINR(createResult.transaction.amount)} from{" "}
              <Link to={`/accounts/${createResult.sender_risk.account_id}`} className="link-id">
                {createResult.sender_risk.account_id}
              </Link>{" "}
              to{" "}
              <Link to={`/accounts/${createResult.receiver_risk.account_id}`} className="link-id">
                {createResult.receiver_risk.account_id}
              </Link>
              ).
            </div>
            <div className="risk-update-row">
              <span>
                Sender rule: <RiskBadge score={createResult.sender_risk.risk_score} />
              </span>
              <span>
                Sender ML: <RiskBadge score={createResult.sender_risk.ml_score} decimals={1} nullLabel="No model" />
              </span>
              <span>
                Receiver rule: <RiskBadge score={createResult.receiver_risk.risk_score} />
              </span>
              <span>
                Receiver ML: <RiskBadge score={createResult.receiver_risk.ml_score} decimals={1} nullLabel="No model" />
              </span>
            </div>
          </div>
        )}
      </section>

      <section className="card">
        <div className="card-header">
          <h2>Transaction Ledger ({data.total.toLocaleString("en-IN")})</h2>
          <form className="search-bar" onSubmit={handleSearchSubmit}>
            <input
              type="text"
              aria-label="Filter by account ID"
              placeholder="Account ID (e.g. ACC0037)"
              value={searchInput}
              onChange={(e) => setSearchInput(e.target.value)}
            />
            <button type="submit" className="btn btn-secondary">
              Filter
            </button>
            {appliedAccountId && (
              <button type="button" className="btn btn-ghost" onClick={handleClearSearch}>
                Clear
              </button>
            )}
          </form>
        </div>

        {loading ? (
          <div className="status-box">Loading transactions...</div>
        ) : error ? (
          <div className="status-box error">{error}</div>
        ) : (
          <>
            <DataTable
              columns={columns}
              rows={data.items}
              emptyMessage={
                appliedAccountId
                  ? `No transactions found for account '${appliedAccountId}'.`
                  : "No transactions available."
              }
            />
            <div className="pagination">
              <span className="muted">
                Page {page} of {data.total_pages}
              </span>
              <div className="pagination-buttons">
                <button
                  type="button"
                  className="btn btn-secondary"
                  disabled={page <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                >
                  Previous
                </button>
                <button
                  type="button"
                  className="btn btn-secondary"
                  disabled={page >= data.total_pages}
                  onClick={() => setPage((p) => Math.min(data.total_pages, p + 1))}
                >
                  Next
                </button>
              </div>
            </div>
          </>
        )}
      </section>
    </div>
  );
}
