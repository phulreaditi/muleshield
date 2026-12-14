import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { fetchAccountDetail, fetchAccountScore, formatDateTime, formatINR } from "../api";
import DataTable from "../components/DataTable";
import RiskBadge from "../components/RiskBadge";

export default function AccountDetail() {
  const { id } = useParams();
  const [account, setAccount] = useState(null);
  const [scoreInfo, setScoreInfo] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    async function load() {
      setLoading(true);
      setError("");
      try {
        const [detail, score] = await Promise.all([
          fetchAccountDetail(id),
          fetchAccountScore(id),
        ]);
        if (active) {
          setAccount(detail);
          setScoreInfo(score);
        }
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

  const topFeatures = scoreInfo?.top_contributing_features || [];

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
        <div className="header-actions">
          <RiskBadge score={account.risk_score} />
        </div>
      </div>

      {/* Side-by-side Rule vs ML Score comparison */}
      <section className="score-compare-grid" aria-label="Rule and ML score comparison">
        <div className="card score-card">
          <div className="stat-label">Level 1 Rule Score</div>
          <div className="score-card-row">
            <div className="stat-value">{scoreInfo?.rule_score ?? account.risk_score} / 100</div>
            <RiskBadge score={scoreInfo?.rule_score ?? account.risk_score} />
          </div>
          <p className="muted">
            {account.is_flagged
              ? "Flagged by deterministic rules (score >= 60)."
              : "Not flagged by deterministic rules (< 60)."}
          </p>
        </div>

        <div className="card score-card">
          <div className="stat-label">Level 2 ML Score (XGBoost)</div>
          <div className="score-card-row">
            <div className="stat-value">
              {scoreInfo?.ml_available && scoreInfo.ml_score !== null
                ? `${scoreInfo.ml_score.toFixed(1)} / 100`
                : "Unavailable"}
            </div>
            <RiskBadge
              score={scoreInfo?.ml_available ? scoreInfo.ml_score : null}
              decimals={1}
              nullLabel="No model"
            />
          </div>
          <p className="muted">
            {scoreInfo?.ml_message || "Independent probability score (not merged with rule decision)."}
          </p>
        </div>
      </section>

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
          <div className="stat-label">Rule Flag Status</div>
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
          <h2>Top Contributing ML Features ({topFeatures.length})</h2>
          <span className="muted">TreeSHAP behavioral drivers</span>
        </div>
        {!scoreInfo?.ml_available ? (
          <div className="empty-state">{scoreInfo?.ml_message || "ML model not loaded."}</div>
        ) : topFeatures.length === 0 ? (
          <div className="empty-state">No ML feature contributions available.</div>
        ) : (
          <ul className="feature-contrib-list">
            {topFeatures.map((feat) => {
              const isUp = feat.direction === "increases_risk";
              return (
                <li key={feat.feature} className="feature-contrib-item">
                  <div>
                    <strong>{feat.description}</strong>
                    <div className="muted">
                      Value: <span className="mono">{feat.display_value}</span>
                    </div>
                  </div>
                  <span className={`contrib-badge ${isUp ? "contrib-up" : "contrib-down"}`}>
                    {isUp ? "Increases risk" : "Decreases risk"} ({feat.contribution >= 0 ? "+" : ""}
                    {feat.contribution.toFixed(2)})
                  </span>
                </li>
              );
            })}
          </ul>
        )}
      </section>

      <section className="card">
        <div className="card-header">
          <h2>Rule Detection Reasons ({account.reasons.length})</h2>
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
