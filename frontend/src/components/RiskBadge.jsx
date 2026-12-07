export default function RiskBadge({ score }) {
  const numericScore = Number(score ?? 0);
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
    <span className={`risk-badge ${levelClass}`} title={`${label} risk (${numericScore}/100)`}>
      {numericScore} &middot; {label}
    </span>
  );
}
