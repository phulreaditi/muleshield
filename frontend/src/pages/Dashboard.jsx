import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { fetchAccounts, fetchStats, formatINR } from "../api";
import DataTable from "../components/DataTable";
import RiskBadge from "../components/RiskBadge";

export default function Dashboard() {
  const [stats, setStats] = useState(null);
  const [topAccounts, setTopAccounts] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    async function load() {
      setLoading(true);
      setError("");
      try {
        const [statsData, accountsData] = await Promise.all([
          fetchStats(),
          fetchAccounts(1, 5),
        ]);
        if (!active) return;
        setStats(statsData);
        setTopAccounts(accountsData.items || []);
      } catch (err) {
        if (active) setError(err.message || "Failed to load dashboard data.");
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => {
      active = false;
    };
  }, []);

  if (loading) {
    return <div className="status-box">Loading dashboard...</div>;
  }

  if (error) {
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
      header: "Risk Score",
      render: (row) => <RiskBadge score={row.risk_score} />,
    },
    {
      key: "reasons_count",
      header: "Triggered Rules",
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
          <p className="muted">Rule-based UPI mule monitoring across seeded and live transactions.</p>
        </div>
        <Link to="/alerts" className="btn btn-secondary">
          View All Alerts
        </Link>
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
          <div className="stat-label">Flagged Accounts</div>
          <div className="stat-value">{stats?.flagged_accounts?.toLocaleString("en-IN") ?? 0}</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Flagged Tx Volume</div>
          <div className="stat-value">{formatINR(stats?.total_flagged_amount)}</div>
        </div>
      </section>

      <section className="card">
        <div className="card-header">
          <h2>Top 5 Riskiest Accounts</h2>
          <span className="muted">Sorted by risk score descending</span>
        </div>
        <DataTable
          columns={columns}
          rows={topAccounts}
          emptyMessage="No accounts available."
        />
      </section>
    </div>
  );
}
