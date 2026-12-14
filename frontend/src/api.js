const API_BASE = "/api";

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const errData = await response.json();
      if (typeof errData.detail === "string") {
        message = errData.detail;
      } else if (Array.isArray(errData.detail) && errData.detail.length > 0) {
        message = errData.detail.map((d) => d.msg).join("; ");
      }
    } catch {
      // keep default status error message
    }
    throw new Error(message);
  }

  return response.json();
}

export function fetchStats() {
  return request("/stats");
}

export function fetchAccounts(page = 1, pageSize = 20, sortBy = "rule") {
  const params = new URLSearchParams({
    page: String(page),
    page_size: String(pageSize),
    sort_by: sortBy,
  });
  return request(`/accounts?${params.toString()}`);
}

export function fetchAccountDetail(accountId) {
  return request(`/accounts/${encodeURIComponent(accountId)}`);
}

export function fetchAccountScore(accountId) {
  return request(`/score/${encodeURIComponent(accountId)}`);
}

export function fetchModelMetrics() {
  return request("/model/metrics");
}

export function fetchTransactions({ page = 1, pageSize = 20, accountId = "" } = {}) {
  const params = new URLSearchParams({
    page: String(page),
    page_size: String(pageSize),
  });
  if (accountId.trim()) {
    params.set("account_id", accountId.trim());
  }
  return request(`/transactions?${params.toString()}`);
}

export function createTransaction({ sender_id, receiver_id, amount }) {
  return request("/transactions", {
    method: "POST",
    body: JSON.stringify({
      sender_id: sender_id.trim(),
      receiver_id: receiver_id.trim(),
      amount: Number(amount),
    }),
  });
}

export function fetchAlerts(sortBy = "rule") {
  const params = new URLSearchParams({ sort_by: sortBy });
  return request(`/alerts?${params.toString()}`);
}

export function runDetection() {
  return request("/detection/run", { method: "POST" });
}

export function formatINR(value) {
  return new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 2,
  }).format(value ?? 0);
}

export function formatDateTime(isoString) {
  if (!isoString) return "-";
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return isoString;
  return date.toLocaleString("en-IN", {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}
