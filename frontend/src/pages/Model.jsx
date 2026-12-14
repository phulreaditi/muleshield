import { useEffect, useState } from "react";
import { fetchModelMetrics } from "../api";

const MODEL_SERIES = [
  { key: "xgboost", label: "XGBoost", color: "#1d4ed8" },
  { key: "logistic_regression", label: "Logistic Regression", color: "#d97706" },
  { key: "rules", label: "Level 1 Rules", color: "#dc2626" },
];

function formatPct(val) {
  if (val === null || val === undefined) return "N/A";
  return `${(Number(val) * 100).toFixed(1)}%`;
}

function formatNum(val, digits = 3) {
  if (val === null || val === undefined) return "N/A";
  return Number(val).toFixed(digits);
}

function PrecisionRecallSvg({ prCurves, models, baseRate }) {
  const width = 580;
  const height = 320;
  const pad = { top: 20, right: 24, bottom: 44, left: 52 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const toX = (r) => pad.left + r * plotW;
  const toY = (p) => pad.top + (1 - p) * plotH;

  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0];

  return (
    <div className="pr-svg-wrap">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="pr-svg"
        role="img"
        aria-label="Precision-Recall curve comparing Level 1 Rules, Logistic Regression, and XGBoost"
      >
        {/* Grid lines */}
        {ticks.map((t) => (
          <g key={t}>
            <line
              x1={pad.left}
              y1={toY(t)}
              x2={width - pad.right}
              y2={toY(t)}
              stroke="#e2e8f0"
              strokeWidth="1"
            />
            <line
              x1={toX(t)}
              y1={pad.top}
              x2={toX(t)}
              y2={height - pad.bottom}
              stroke="#e2e8f0"
              strokeWidth="1"
            />
            <text
              x={pad.left - 8}
              y={toY(t) + 4}
              textAnchor="end"
              fontSize="11"
              fill="#64748b"
            >
              {t.toFixed(1)}
            </text>
            <text
              x={toX(t)}
              y={height - pad.bottom + 18}
              textAnchor="middle"
              fontSize="11"
              fill="#64748b"
            >
              {t.toFixed(1)}
            </text>
          </g>
        ))}

        {/* Axes */}
        <line
          x1={pad.left}
          y1={pad.top}
          x2={pad.left}
          y2={height - pad.bottom}
          stroke="#94a3b8"
          strokeWidth="1.5"
        />
        <line
          x1={pad.left}
          y1={height - pad.bottom}
          x2={width - pad.right}
          y2={height - pad.bottom}
          stroke="#94a3b8"
          strokeWidth="1.5"
        />

        {/* Random baseline */}
        {baseRate !== undefined && baseRate !== null && (
          <line
            x1={pad.left}
            y1={toY(baseRate)}
            x2={width - pad.right}
            y2={toY(baseRate)}
            stroke="#94a3b8"
            strokeDasharray="5 4"
            strokeWidth="1.5"
          />
        )}

        {/* Model Curves */}
        {MODEL_SERIES.map((series) => {
          const pts = prCurves?.[series.key] || [];
          if (pts.length === 0) return null;
          const polylinePts = pts.map((pt) => `${toX(pt.recall).toFixed(1)},${toY(pt.precision).toFixed(1)}`).join(" ");
          return (
            <polyline
              key={series.key}
              fill="none"
              stroke={series.color}
              strokeWidth="2.5"
              strokeLinejoin="round"
              strokeLinecap="round"
              points={polylinePts}
            />
          );
        })}

        {/* Axis labels */}
        <text
          x={pad.left + plotW / 2}
          y={height - 6}
          textAnchor="middle"
          fontSize="12"
          fontWeight="600"
          fill="#334155"
        >
          Recall
        </text>
        <text
          x={14}
          y={pad.top + plotH / 2}
          textAnchor="middle"
          fontSize="12"
          fontWeight="600"
          fill="#334155"
          transform={`rotate(-90 14 ${pad.top + plotH / 2})`}
        >
          Precision
        </text>
      </svg>

      <div className="pr-legend">
        {MODEL_SERIES.map((series) => (
          <div key={series.key} className="pr-legend-item">
            <span className="pr-swatch" style={{ backgroundColor: series.color }} />
            <span>
              {series.label} (PR-AUC: {formatNum(models?.[series.key]?.pr_auc, 4)})
            </span>
          </div>
        ))}
        {baseRate !== undefined && baseRate !== null && (
          <div className="pr-legend-item">
            <span className="pr-swatch pr-swatch-dashed" />
            <span>Base Rate ({formatPct(baseRate)})</span>
          </div>
        )}
      </div>
    </div>
  );
}

export default function Model() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    async function load() {
      setLoading(true);
      setError("");
      try {
        const res = await fetchModelMetrics();
        if (active) setData(res);
      } catch (err) {
        if (active) setError(err.message || "Failed to load model metrics.");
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
    return <div className="status-box">Loading model evaluation metrics...</div>;
  }

  if (error) {
    return <div className="status-box error">{error}</div>;
  }

  if (!data?.available) {
    return (
      <div className="page">
        <div className="page-header">
          <div>
            <h1>Model Evaluation</h1>
            <p className="muted">Held-out comparison of Level 1 rules vs ML baselines.</p>
          </div>
        </div>
        <div className="status-box">{data?.message || "No trained model metrics available."}</div>
      </div>
    );
  }

  const comparisonRows = data.comparison_table || [];
  const featureImp = (data.feature_importance || []).slice(0, 12);
  const maxImp = featureImp.length > 0 ? Math.max(...featureImp.map((f) => f.importance), 1e-6) : 1;
  const sanity = data.sanity_checks || {};
  const splitSummary = data.split_summary || {};
  const windowCheck = data.window_check || {};

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1>Model Evaluation (Level 2)</h1>
          <p className="muted">
            Held-out test comparison over identical {data.split_config?.window_days ?? 20}-day behavioral windows.
          </p>
        </div>
      </div>

      <div className="notice-banner" role="note">
        <strong>Synthetic Data Notice:</strong>{" "}
        {data.synthetic_data_notice ||
          "All accounts and transactions are synthetic simulations. Results do not transfer directly to real UPI traffic."}
      </div>

      <section className="card">
        <div className="card-header">
          <h2>Test Set Model Comparison</h2>
          <span className="muted">
            Same {splitSummary.test?.total ?? "-"} held-out test accounts ({splitSummary.test?.positives ?? "-"} mules)
          </span>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Model</th>
                <th className="align-right">PR-AUC</th>
                <th className="align-right">Threshold</th>
                <th className="align-right">Precision</th>
                <th className="align-right">Recall</th>
                <th className="align-right">P@10</th>
                <th className="align-right">P@25</th>
                <th className="align-right">P@50</th>
                <th className="align-right">Recall@90%P</th>
                <th className="align-right">Easy Recall</th>
                <th className="align-right">Hard Recall</th>
                <th className="align-right">Lookalike FPR</th>
                <th className="align-right">Ordinary FPR</th>
                <th className="align-right">TP / FP / FN / TN</th>
              </tr>
            </thead>
            <tbody>
              {comparisonRows.map((row) => (
                <tr key={row.key}>
                  <td><strong>{row.label}</strong></td>
                  <td className="align-right mono"><strong>{formatNum(row.pr_auc, 4)}</strong></td>
                  <td className="align-right mono">{formatNum(row.threshold, 3)}</td>
                  <td className="align-right mono">{formatPct(row.precision)}</td>
                  <td className="align-right mono">{formatPct(row.recall)}</td>
                  <td className="align-right mono">{formatPct(row.precision_at_10)}</td>
                  <td className="align-right mono">{formatPct(row.precision_at_25)}</td>
                  <td className="align-right mono">{formatPct(row.precision_at_50)}</td>
                  <td className="align-right mono">{formatPct(row.recall_at_90_precision)}</td>
                  <td className="align-right mono">{formatPct(row.easy_mule_recall)}</td>
                  <td className="align-right mono">{formatPct(row.hard_mule_recall)}</td>
                  <td className="align-right mono">{formatPct(row.lookalike_fpr)}</td>
                  <td className="align-right mono">{formatPct(row.ordinary_fpr)}</td>
                  <td className="align-right mono">
                    {row.tp} / {row.fp} / {row.fn} / {row.tn}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="model-two-col">
        <div className="card">
          <div className="card-header">
            <h2>Precision-Recall Curve</h2>
            <span className="muted">Held-out Test Set</span>
          </div>
          <PrecisionRecallSvg
            prCurves={data.pr_curves}
            models={data.models}
            baseRate={sanity.test_base_rate}
          />
        </div>

        <div className="card">
          <div className="card-header">
            <h2>Feature Importance (XGBoost)</h2>
            <span className="muted">Top {featureImp.length} behavioral features</span>
          </div>
          <ul className="hbar-list">
            {featureImp.map((item) => {
              const pct = Math.max(2, (item.importance / maxImp) * 100);
              return (
                <li key={item.feature} className="hbar-item">
                  <div className="hbar-label-row">
                    <span>
                      <strong>{item.description}</strong>{" "}
                      <span className="mono muted">({item.feature})</span>
                    </span>
                    <span className="mono">{(item.importance * 100).toFixed(1)}%</span>
                  </div>
                  <div className="hbar-track">
                    <div className="hbar-fill" style={{ width: `${pct}%` }} />
                  </div>
                </li>
              );
            })}
          </ul>
        </div>
      </section>

      <section className="card">
        <div className="card-header">
          <h2>Sanity Checks, Ablations & Split Hygiene</h2>
          <span className="muted">Window check: {windowCheck.passed ? "PASSED" : "FAILED"}</span>
        </div>
        <div className="stats-grid">
          <div className="stat-card">
            <div className="stat-label">Label-Shuffle PR-AUC</div>
            <div className="stat-value-sm mono">
              {formatNum(sanity.label_shuffle_pr_auc, 4)} (base rate {formatNum(sanity.test_base_rate, 4)})
            </div>
          </div>
          <div className="stat-card">
            <div className="stat-label">Drop Top-3 Features PR-AUC</div>
            <div className="stat-value-sm mono">
              {formatNum(sanity.drop_top3_pr_auc, 4)} ({sanity.drop_top3_delta >= 0 ? "+" : ""}
              {formatNum(sanity.drop_top3_delta, 4)})
            </div>
          </div>
          <div className="stat-card">
            <div className="stat-label">+ Rule Score Ablation PR-AUC</div>
            <div className="stat-value-sm mono">
              {formatNum(sanity.with_rule_score_pr_auc, 4)} ({sanity.with_rule_score_delta >= 0 ? "+" : ""}
              {formatNum(sanity.with_rule_score_delta, 4)})
            </div>
          </div>
          <div className="stat-card">
            <div className="stat-label">Positives (Train / Val / Test)</div>
            <div className="stat-value-sm mono">
              {splitSummary.train?.positives ?? "-"} / {splitSummary.val?.positives ?? "-"} /{" "}
              {splitSummary.test?.positives ?? "-"}
            </div>
          </div>
        </div>
        {sanity.shortcut_warning && (
          <div className="inline-alert error">{sanity.shortcut_warning}</div>
        )}
        {sanity.near_perfect_note && (
          <div className="inline-alert error">{sanity.near_perfect_note}</div>
        )}
      </section>
    </div>
  );
}
