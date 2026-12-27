const $ = (id) => document.getElementById(id);

async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) throw new Error(`Request failed (${res.status})`);
  return res.json();
}

async function refresh() {
  try {
    const h = await api("/api/health");
    $("status").textContent = `\u25cf API healthy \u00b7 model ${h.model_version}`;
    const s = await api("/api/stats");
    $("total").textContent = s.total;
    $("suspicious").textContent = s.suspicious;
    $("percent").textContent = `${s.fraud_risk_percent}%`;
    $("chart").innerHTML = Object.entries(s.levels)
      .map(([k, v]) => `<div class="${k}">${k}: ${v}<div class="bar" style="width:${Math.max(2, (100 * v) / s.total)}%"></div></div>`).join("");
    $("drift").textContent = `Drift: ${s.drift.status} (${s.drift.samples} live samples)`;
    $("rows").innerHTML = s.history
      .map((t) => `<tr><td>\u20b9${t.amount}</td><td>${t.hour}</td><td>${t.distance_km}</td><td>${t.risk_score}%</td><td class="${t.risk_category}">${t.risk_category}</td></tr>`).join("");
  } catch (error) {
    $("status").textContent = `API unavailable: ${error.message}`;
  }
}

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const body = Object.fromEntries([...new FormData(event.target)].map(([k, v]) => [k, Number(v)]));
  try {
    const r = await api("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    $("result").innerHTML = `<div class="big ${r.risk_category}">${r.risk_category} risk</div><p>Risk score: ${r.risk_score}/100<br>Prediction: ${r.prediction}<br>Anomaly score: ${r.anomaly_score}</p>`;
    refresh();
  } catch (error) {
    $("result").textContent = error.message;
  }
});

refresh();
