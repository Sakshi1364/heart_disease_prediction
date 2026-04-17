/**
 * frontend/static/js/main.js
 * --------------------------
 * Handles form submission, API calls, and dynamic result rendering.
 */

const API_BASE = "";   // same origin (Flask serves both)

// ── On page load ──────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  checkModelStatus();
  document.getElementById("predict-form").addEventListener("submit", handleSubmit);
});


// ── Check model & dataset status ──────────────────────────────────────────────
async function checkModelStatus() {
  try {
    const res  = await fetch(`${API_BASE}/api/model-status`);
    const data = await res.json();

    const rfBadge   = document.getElementById("badge-rf");
    const dataBadge = document.getElementById("badge-data");

    rfBadge.classList.add(data.random_forest ? "active" : "inactive");
    rfBadge.textContent = data.random_forest ? "✓ RF Model" : "✗ RF Model";

    dataBadge.classList.add(data.dataset ? "active" : "inactive");
    dataBadge.textContent = data.dataset ? "✓ Dataset" : "✗ Dataset";

  } catch (err) {
    console.warn("Could not reach /api/model-status:", err);
  }
}


// ── Load sample patient data ──────────────────────────────────────────────────
async function loadSample(type) {
  try {
    const res  = await fetch(`${API_BASE}/api/sample?type=${type}`);
    const data = await res.json();
    Object.entries(data).forEach(([key, val]) => {
      const el = document.getElementById(key);
      if (el) el.value = val;
    });
  } catch (err) {
    console.error("Failed to load sample:", err);
  }
}


// ── Clear form ────────────────────────────────────────────────────────────────
function clearForm() {
  document.getElementById("predict-form").reset();
  showState("idle");
}


// ── Form submission ───────────────────────────────────────────────────────────
async function handleSubmit(e) {
  e.preventDefault();

  const formData = new FormData(e.target);
  const payload  = {};
  let   valid    = true;

  const fields = [
    "age","sex","cp","trestbps","chol","fbs",
    "restecg","thalach","exang","oldpeak","slope","ca","thal"
  ];

  for (const field of fields) {
    const val = formData.get(field);
    if (val === null || val === "") {
      alert(`Please fill in: ${field.toUpperCase()}`);
      valid = false;
      break;
    }
    payload[field] = parseFloat(val);
  }

  if (!valid) return;

  // Show loading
  showState("loading");
  document.getElementById("predict-btn").disabled = true;

  try {
    const res  = await fetch(`${API_BASE}/api/predict`, {
      method : "POST",
      headers: { "Content-Type": "application/json" },
      body   : JSON.stringify(payload),
    });

    const data = await res.json();

    if (!data.success) {
      showError(data.error || "Prediction failed.");
      return;
    }

    renderResults(data.results);
    showState("results");

  } catch (err) {
    showError("Cannot connect to server. Make sure Flask is running:\n python backend/app.py");
  } finally {
    document.getElementById("predict-btn").disabled = false;
  }
}


// ── Render results ────────────────────────────────────────────────────────────
function renderResults(results) {
  const overall = results.overall;
  const rf      = results.random_forest;

  // ── Overall risk meter ──
  const avg = overall.avg_probability ?? 50;
  const riskLabel = document.getElementById("risk-label");
  const riskFill  = document.getElementById("risk-fill");
  const riskProb  = document.getElementById("risk-probability");
  const riskCard  = document.getElementById("risk-meter-card");

  riskProb.textContent = `Probability: ${avg.toFixed(1)}%`;

  // The fill darkens the right side — so fill from right
  // fill width = (100 - avg)% from the right → we use margin-left trick
  riskFill.style.width     = "0%";
  riskFill.style.marginLeft = `${avg}%`;
  setTimeout(() => {
    riskFill.style.width      = `${100 - avg}%`;
  }, 50);

  const level = overall.risk_level;
  riskLabel.textContent = level;
  riskLabel.style.color =
    level === "Low Risk"      ? "#22c55e" :
    level === "Moderate Risk" ? "#eab308" : "#ef4444";

  // ── Random Forest card ──
  if (rf && !rf.error) {
    updateModelCard({
      cardId     : "rf-card",
      badgeId    : "rf-badge",
      probFillId : "rf-prob-fill",
      probTextId : "rf-prob-text",
      verdictId  : "rf-verdict",
      result     : rf
    });
  } else if (rf?.error) {
    document.getElementById("rf-verdict").textContent = rf.error;
  }
}


function updateModelCard({ cardId, badgeId, probFillId, probTextId, verdictId, result }) {
  const card   = document.getElementById(cardId);
  const badge  = document.getElementById(badgeId);
  const fill   = document.getElementById(probFillId);
  const text   = document.getElementById(probTextId);
  const verdict = document.getElementById(verdictId);

  const isDisease = result.prediction === 1;

  card.classList.remove("disease", "healthy");
  card.classList.add(isDisease ? "disease" : "healthy");

  badge.textContent = result.label;
  badge.className   = "model-badge " + (isDisease ? "disease" : "healthy");

  text.textContent  = `${result.probability.toFixed(1)}%`;

  fill.style.width  = "0%";
  setTimeout(() => { fill.style.width = `${result.probability}%`; }, 80);

  verdict.textContent = `Confidence: ${result.confidence.toFixed(1)}%  ·  ${result.label}`;
  verdict.style.color = isDisease ? "#ef4444" : "#22c55e";
}


// ── UI state switcher ─────────────────────────────────────────────────────────
function showState(state) {
  const idle    = document.getElementById("idle-state");
  const loading = document.getElementById("loading-state");
  const results = document.getElementById("results-content");
  const error   = document.getElementById("error-state");

  idle.classList.add("hidden");
  loading.classList.add("hidden");
  results.classList.add("hidden");
  error.classList.add("hidden");

  if (state === "idle")    idle.classList.remove("hidden");
  if (state === "loading") loading.classList.remove("hidden");
  if (state === "results") results.classList.remove("hidden");
  if (state === "error")   error.classList.remove("hidden");
}

function showError(msg) {
  showState("error");
  const el = document.getElementById("error-msg");
  if (el) el.textContent = msg;
}