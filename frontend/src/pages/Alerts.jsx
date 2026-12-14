import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { fetchAlerts, formatDateTime, runDetection } from "../api";
import DataTable from "../components/DataTable";
import RiskBadge from "../components/RiskBadge";

export default function Alerts() {
  const [alerts, setAlerts] = useState([]);
  const [sortBy, setSortBy] = useState("rule");
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");
  const [statusMessage, setStatusMessage] = useState("");

  const loadAlerts = useCallback(async (sortMode) => {
    setLoading(true);
    setError("");
    try {
      const items = await fetchAlerts(sortMode);
      setAlerts(items);
    } catch (err) {
      setError(err.message || "Failed to load alerts.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAlerts(sortBy);
  }, [loadAlerts, sortBy]);

  async function handleRunAll() {
    setRunning(true);
    setError("");
    setStatusMessage("");
    try {
      const res = await runDetection();
      setStatusMessage(
        `Evaluated ${res.accounts_evaluated} accounts; ${res.flagged_accounts} flagged by rules.`
      );
      await loadAlerts(sortBy);
    } catch (err) {
      setError(err.message || "Failed to run detection.");
    } finally {
      setRunning(false);
    }
  }

  const columns = [
    {
      key: "account_id",
      header: "Account ID",
      render: (row) => (
        <Link to={`/accounts/${row.account_id}`} className="link-id">
          {row.account_id}
        </Link>
      ),
    },
    { key: "name", header: "Name" },
    {
      key: "account_type",
      header: "Type",
      render: (row) => <span className="pill">{row.account_type}</span>,
    },
    {
      key: "risk_score",
      header: "Rule Score",
      render: (row) => <RiskBadge score={row.risk_score} />,
    },
    {
      key: "ml_score",
      header: "ML Score",
      render: (row) => <RiskBadge score={row.ml_score} decimals={1} nullLabel="No model" />,
    },
    {
      key: "reasons_count",
      header: "Reasons",
      align: "right",
    },
    {
      key: "computed_at",
      header: "Evaluated At",
      render: (row) => formatDateTime(row.computed_at),
    },
    {
      key: "details",
      header: "Details",
      render: (row) => (
        <Link to={`/accounts/${row.account_id}`} className="btn-link">
          Inspect &rarr;
        </Link>
      ),
    },
  ];

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1>Flagged Alerts ({alerts.length})</h1>
          <p className="muted">
            Accounts scoring 60+ on Level 1 rules, with independent ML probability scores shown alongside.
          </p>
        </div>
        <div className="header-actions">
          <div className="sort-toggle" role="group" aria-label="Sort alerts by">
            <button
              type="button"
              className={`sort-btn ${sortBy === "rule" ? "active" : ""}`}
              onClick={() => setSortBy("rule")}
              disabled={loading || running}
            >
              Sort: Rules
            </button>
            <button
              type="button"
              className={`sort-btn ${sortBy === "ml" ? "active" : ""}`}
              onClick={() => setSortBy("ml")}
              disabled={loading || running}
            >
              Sort: ML Score
            </button>
          </div>
          <button
            type="button"
            className="btn btn-primary"
            onClick={handleRunAll}
            disabled={running || loading}
          >
            {running ? "Running Detection..." : "Re-run Full Detection"}
          </button>
        </div>
      </div>

      {statusMessage && <div className="inline-alert success">{statusMessage}</div>}

      <section className="card">
        {loading ? (
          <div className="status-box">Loading alerts...</div>
        ) : error ? (
          <div className="status-box error">{error}</div>
        ) : (
          <DataTable
            columns={columns}
            rows={alerts}
            rowKey={(row) => row.account_id}
            emptyMessage="No accounts are currently flagged."
          />
        )}
      </section>
    </div>
  );
}
