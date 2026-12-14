export default function RiskBadge({ score, nullLabel = "N/A", decimals = 0 }) {
  if (score === null || score === undefined || Number.isNaN(Number(score))) {
    return <span className="risk-badge risk-na">{nullLabel}</span>;
  }

  const numericScore = Number(score);
  const display = decimals > 0 ? numericScore.toFixed(decimals) : Math.round(numericScore);
  let levelClass = "risk-low";
  let label = "Low";

  if (numericScore >= 60) {
    levelClass = "risk-high";
    label = "High";
  } else if (numericScore >= 30) {
    levelClass = "risk-medium";
    label = "Medium";
  }

  return (
    <span className={`risk-badge ${levelClass}`} title={`${label} risk (${display}/100)`}>
      {display} &middot; {label}
    </span>
  );
}
