const $ = (id) => document.getElementById(id);

async function api(path, options = {}) {
  let res;
  try {
    // Stop waiting after 20 seconds so the page never hangs
    res = await fetch(path, { ...options, signal: AbortSignal.timeout(20000) });
  } catch (error) {
    throw new Error(error.name === "TimeoutError" ? "The server took too long" : "Network problem");
  }
  if (res.status === 429) throw new Error("Too many requests. Try again in a minute.");
  if (!res.ok) throw new Error(`Request failed (${res.status})`);
  return res.json();
}

// Pulsing placeholder while data loads
function skeleton(element) {
  element.textContent = "Loading\u2026";
  return element.animate([{ opacity: 0.25 }, { opacity: 0.8 }], { duration: 700, iterations: Infinity, direction: "alternate" });
}

async function refresh() {
  const loading = ["total", "suspicious", "percent", "chart"].map((id) => skeleton($(id)));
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
      .map((t) => `<tr><td>\u20b9${t.amount}</td><td>${t.hour}</td><td>${t.distance_km}</td><td>${t.risk_score}%</td><td class="${t.risk_category}">${t.risk_category}</td></tr>`).join("")
      || '<tr><td colspan="5">No transactions yet.</td></tr>';
  } catch (error) {
    $("status").textContent = `API unavailable: ${error.message}`;
    ["total", "suspicious", "percent"].forEach((id) => ($(id).textContent = "\u2013"));
    $("chart").textContent = "No data. Reload to try again.";
  } finally {
    loading.forEach((animation) => animation.cancel());
  }
}

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.target.querySelector("button");
  const body = Object.fromEntries([...new FormData(event.target)].map(([k, v]) => [k, Number(v)]));
  button.disabled = true; // no double submit
  const loading = skeleton($("result"));
  try {
    const r = await api("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    $("result").innerHTML = `<div class="big ${r.risk_category}">${r.risk_category} risk</div><p>Risk score: ${r.risk_score}/100<br>Prediction: ${r.prediction}<br>Anomaly score: ${r.anomaly_score}</p>`;
    refresh();
  } catch (error) {
    $("result").textContent = error.message;
  } finally {
    loading.cancel();
    button.disabled = false;
  }
});

refresh();
