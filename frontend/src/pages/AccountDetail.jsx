import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { fetchAccountDetail, formatDateTime, formatINR } from "../api";
import DataTable from "../components/DataTable";
import RiskBadge from "../components/RiskBadge";

export default function AccountDetail() {
  const { id } = useParams();
  const [account, setAccount] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    async function load() {
      setLoading(true);
      setError("");
      try {
        const detail = await fetchAccountDetail(id);
        if (active) setAccount(detail);
      } catch (err) {
        if (active) setError(err.message || "Failed to load account details.");
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => {
      active = false;
    };
  }, [id]);

  if (loading) {
    return <div className="status-box">Loading account {id}...</div>;
  }

  if (error) {
    return (
      <div className="page">
        <div className="status-box error">{error}</div>
        <Link to="/" className="btn btn-secondary">
          &larr; Back to Dashboard
        </Link>
      </div>
    );
  }

  const txColumns = [
    {
      key: "timestamp",
      header: "Time",
      render: (row) => formatDateTime(row.timestamp),
    },
    {
      key: "direction",
      header: "Direction",
      render: (row) => {
        const isIncoming = row.receiver_id === account.id;
        return (
          <span className={`pill ${isIncoming ? "pill-in" : "pill-out"}`}>
            {isIncoming ? "Incoming" : "Outgoing"}
          </span>
        );
      },
    },
    {
      key: "sender_id",
      header: "Sender",
      render: (row) =>
        row.sender_id === account.id ? (
          <span className="mono">{row.sender_id}</span>
        ) : (
          <Link to={`/accounts/${row.sender_id}`} className="link-id">
            {row.sender_id}
          </Link>
        ),
    },
    {
      key: "receiver_id",
      header: "Receiver",
      render: (row) =>
        row.receiver_id === account.id ? (
          <span className="mono">{row.receiver_id}</span>
        ) : (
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
          <div className="breadcrumb">
            <Link to="/">Dashboard</Link> / <span>{account.id}</span>
          </div>
          <h1>
            {account.name} <span className="mono muted">({account.id})</span>
          </h1>
        </div>
        <RiskBadge score={account.risk_score} />
      </div>

      <section className="detail-meta-grid">
        <div className="stat-card">
          <div className="stat-label">Account Type</div>
          <div className="stat-value-sm">{account.account_type}</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Created At</div>
          <div className="stat-value-sm">{formatDateTime(account.created_at)}</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Flag Status</div>
          <div className="stat-value-sm">
            {account.is_flagged ? "Flagged (>= 60)" : "Not Flagged"}
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Last Evaluated</div>
          <div className="stat-value-sm">{formatDateTime(account.computed_at)}</div>
        </div>
      </section>

      <section className="card">
        <div className="card-header">
          <h2>Detection Reasons ({account.reasons.length})</h2>
        </div>
        {account.reasons.length === 0 ? (
          <div className="empty-state">No heuristic rules triggered for this account.</div>
        ) : (
          <ul className="reasons-list">
            {account.reasons.map((reason, idx) => (
              <li key={idx}>{reason}</li>
            ))}
          </ul>
        )}
      </section>

      <section className="card">
        <div className="card-header">
          <h2>Recent Transactions ({account.recent_transactions.length})</h2>
          <span className="muted">Newest incoming and outgoing transfers</span>
        </div>
        <DataTable
          columns={txColumns}
          rows={account.recent_transactions}
          emptyMessage="No transactions recorded for this account."
        />
      </section>
    </div>
  );
}
