import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { fetchAccounts, fetchStats, formatINR } from "../api";
import DataTable from "../components/DataTable";
import RiskBadge from "../components/RiskBadge";

export default function Dashboard() {
  const [stats, setStats] = useState(null);
  const [topAccounts, setTopAccounts] = useState([]);
  const [sortBy, setSortBy] = useState("rule");
  const [loading, setLoading] = useState(true);
  const [tableLoading, setTableLoading] = useState(false);
  const [error, setError] = useState("");

  const loadInitial = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const [statsData, accountsData] = await Promise.all([
        fetchStats(),
        fetchAccounts(1, 10, "rule"),
      ]);
      setStats(statsData);
      setTopAccounts(accountsData.items || []);
    } catch (err) {
      setError(err.message || "Failed to load dashboard data.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadInitial();
  }, [loadInitial]);

  async function handleSortChange(nextSort) {
    if (nextSort === sortBy) return;
    setSortBy(nextSort);
    setTableLoading(true);
    setError("");
    try {
      const accountsData = await fetchAccounts(1, 10, nextSort);
      setTopAccounts(accountsData.items || []);
    } catch (err) {
      setError(err.message || "Failed to sort accounts.");
    } finally {
      setTableLoading(false);
    }
  }

  if (loading) {
    return <div className="status-box">Loading dashboard...</div>;
  }

  if (error && !stats) {
    return <div className="status-box error">{error}</div>;
  }

  const columns = [
    {
      key: "id",
      header: "Account ID",
      render: (row) => (
        <Link to={`/accounts/${row.id}`} className="link-id">
          {row.id}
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
      header: "Rules Hit",
      align: "right",
    },
    {
      key: "actions",
      header: "Details",
      render: (row) => (
        <Link to={`/accounts/${row.id}`} className="btn-link">
          Inspect &rarr;
        </Link>
      ),
    },
  ];

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1>Overview</h1>
          <p className="muted">Rule-based and ML mule monitoring across seeded and live transactions.</p>
        </div>
        <div className="header-actions">
          <Link to="/model" className="btn btn-secondary">
            Model Evaluation
          </Link>
          <Link to="/alerts" className="btn btn-secondary">
            View All Alerts
          </Link>
        </div>
      </div>

      <section className="stats-grid" aria-label="Platform statistics">
        <div className="stat-card">
          <div className="stat-label">Total Transactions</div>
          <div className="stat-value">{stats?.total_transactions?.toLocaleString("en-IN") ?? 0}</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Total Accounts</div>
          <div className="stat-value">{stats?.total_accounts?.toLocaleString("en-IN") ?? 0}</div>
        </div>
        <div className="stat-card stat-card-alert">
          <div className="stat-label">Rule-Flagged Accounts</div>
          <div className="stat-value">{stats?.flagged_accounts?.toLocaleString("en-IN") ?? 0}</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Flagged Tx Volume</div>
          <div className="stat-value">{formatINR(stats?.total_flagged_amount)}</div>
        </div>
      </section>

      {error && <div className="inline-alert error">{error}</div>}

      <section className="card">
        <div className="card-header">
          <div>
            <h2>Top 10 Riskiest Accounts</h2>
            <span className="muted">
              Sorted by {sortBy === "ml" ? "ML score" : "rule risk score"} descending
            </span>
          </div>
          <div className="sort-toggle" role="group" aria-label="Sort accounts by">
            <button
              type="button"
              className={`sort-btn ${sortBy === "rule" ? "active" : ""}`}
              onClick={() => handleSortChange("rule")}
              disabled={tableLoading}
            >
              Sort: Rules
            </button>
            <button
              type="button"
              className={`sort-btn ${sortBy === "ml" ? "active" : ""}`}
              onClick={() => handleSortChange("ml")}
              disabled={tableLoading}
            >
              Sort: ML Score
            </button>
          </div>
        </div>
        {tableLoading ? (
          <div className="status-box">Refreshing account ranking...</div>
        ) : (
          <DataTable
            columns={columns}
            rows={topAccounts}
            emptyMessage="No accounts available."
          />
        )}
      </section>
    </div>
  );
}
