const form = document.querySelector("#configForm");
const stopBtn = document.querySelector("#stopBtn");
const probeBtn = document.querySelector("#probeBtn");
const runState = document.querySelector("#runState");
const shimUrl = document.querySelector("#shimUrl");
const totalProbes = document.querySelector("#totalProbes");
const blockedCount = document.querySelector("#blockedCount");
const alertCount = document.querySelector("#alertCount");
const avgLatency = document.querySelector("#avgLatency");
const latencyChart = document.querySelector("#latencyChart");
const eventList = document.querySelector("#eventList");
const uptime = document.querySelector("#uptime");
const modeLabel = document.querySelector("#modeLabel");
const claudeEnv = document.querySelector("#claudeEnv");

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.message || data.error || "request failed");
  }
  return data;
}

function configPayload() {
  const data = new FormData(form);
  return {
    protocol: data.get("protocol"),
    providerMode: data.get("providerMode"),
    relayMode: data.get("relayMode"),
    shimPort: Number(data.get("shimPort") || 4000),
    stream: data.get("stream") === "on",
    upstreamUrl: data.get("upstreamUrl"),
    upstreamApiKey: data.get("upstreamApiKey"),
    anthropicVersion: data.get("anthropicVersion"),
    model: data.get("model"),
  };
}

function setBusy(isBusy) {
  for (const control of form.querySelectorAll("button, select, input")) {
    control.disabled = isBusy;
  }
  stopBtn.disabled = isBusy;
  probeBtn.disabled = isBusy;
}

function render(status) {
  runState.classList.toggle("online", status.running);
  runState.querySelector("span:last-child").textContent = status.running ? "Online" : "Offline";
  shimUrl.textContent = status.endpoints.shim || "No shim";
  totalProbes.textContent = status.summary.totalProbes;
  blockedCount.textContent = status.summary.blocked;
  alertCount.textContent = status.summary.alerts;
  avgLatency.textContent = `${status.summary.avgLatencyMs} ms`;
  uptime.textContent = `${status.uptimeSec}s`;
  modeLabel.textContent = status.relayMode;
  claudeEnv.textContent = `$env:ANTHROPIC_BASE_URL="${status.endpoints.shim || `http://127.0.0.1:${status.shimPort}`}"`;
  form.elements.providerMode.value = status.providerMode || form.elements.providerMode.value;

  latencyChart.replaceChildren();
  const series = status.series || [];
  const maxLatency = Math.max(10, ...series.map((item) => item.latencyMs || 0));
  if (series.length === 0) {
    const empty = document.createElement("div");
    empty.className = "event";
    empty.innerHTML = "<strong>No probes</strong><span>Timeline waiting.</span>";
    latencyChart.appendChild(empty);
  } else {
    for (const point of series) {
      const bar = document.createElement("div");
      bar.className = `bar ${point.blocked ? "blocked" : ""}`;
      bar.style.height = `${Math.max(8, (point.latencyMs / maxLatency) * 240)}px`;
      bar.dataset.label = `${Math.round(point.latencyMs)}ms`;
      latencyChart.appendChild(bar);
    }
  }

  eventList.replaceChildren();
  const events = status.events || [];
  if (events.length === 0) {
    const empty = document.createElement("div");
    empty.className = "event";
    empty.innerHTML = "<strong>Quiet</strong><span>No warnings recorded.</span>";
    eventList.appendChild(empty);
  } else {
    for (const event of events) {
      const row = document.createElement("div");
      row.className = `event ${event.severity}`;
      const time = new Date(event.ts * 1000).toLocaleTimeString();
      const code = event.code ? ` · ${event.code}` : "";
      const latency = event.latencyMs == null ? "" : ` · ${event.latencyMs}ms`;
      row.innerHTML = `<strong>${event.message}</strong><span>${time} · ${event.protocol} · ${event.relayMode}${code}${latency}</span>`;
      eventList.appendChild(row);
    }
  }
}

async function refresh() {
  render(await api("/api/status"));
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  setBusy(true);
  try {
    render(await api("/api/start", { method: "POST", body: JSON.stringify(configPayload()) }));
  } catch (error) {
    alert(error.message);
  } finally {
    setBusy(false);
  }
});

stopBtn.addEventListener("click", async () => {
  setBusy(true);
  try {
    render(await api("/api/stop", { method: "POST", body: "{}" }));
  } catch (error) {
    alert(error.message);
  } finally {
    setBusy(false);
  }
});

probeBtn.addEventListener("click", async () => {
  setBusy(true);
  try {
    const result = await api("/api/probe", { method: "POST", body: "{}" });
    render(result.status);
  } catch (error) {
    alert(error.message);
  } finally {
    setBusy(false);
  }
});

setInterval(refresh, 2500);
refresh();
