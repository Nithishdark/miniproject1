// HomeValue frontend – talks to the Flask API. All prices come from the backend.
const API_BASE = ["localhost", "127.0.0.1"].includes(location.hostname)
  ? "http://127.0.0.1:5000"
  : "https://house-pricing-942o.onrender.com/";   // fill in after Step 4
const form = document.getElementById("predictForm");
const submitBtn = document.getElementById("submitBtn");
const spinner = submitBtn.querySelector(".spinner");
const label = submitBtn.querySelector(".label");
const apiError = document.getElementById("apiError");
const resultBox = document.getElementById("result");
const citySel = document.getElementById("city");
const zipSel = document.getElementById("statezip");

// Same names as the model's feature columns / the API's JSON fields.
const NUMBER_FIELDS = ["bedrooms", "bathrooms", "floors", "sqft_above", "sqft_basement", "sqft_lot",
  "condition", "view", "waterfront", "yr_built", "yr_renovated", "Month", "Day", "DayOfWeek"];
const TEXT_FIELDS = ["city", "statezip"];
let options = { statezips: [], zips_by_city: null };
let busy = false;

function showError(msg) { apiError.textContent = msg; apiError.hidden = !msg; }

function fillSelect(select, values, placeholder) {
  select.innerHTML = `<option value="">${placeholder}</option>` +
    values.map(v => `<option value="${v}">${v}</option>`).join("");
}

// ZIP list follows the chosen city when the backend provides a city->ZIP map.
function refreshZips() {
  const map = options.zips_by_city;
  const zips = map && citySel.value ? (map[citySel.value] || []) : options.statezips;
  fillSelect(zipSel, zips, "Select ZIP…");
}

async function loadOptions() {
  try {
    const res = await fetch(`${API_BASE}/api/options`);
    if (!res.ok) throw new Error();
    options = await res.json();
    fillSelect(citySel, options.cities, "Select city…");
    refreshZips();
  } catch {
    fillSelect(citySel, [], "Unavailable");
    fillSelect(zipSel, [], "Unavailable");
    showError("Cannot reach the prediction server. Start the Flask backend at " + API_BASE + " and reload.");
  }
}

// ----- validation -----
function setFieldError(input, msg) {
  const old = input.parentElement.querySelector(".err");
  if (old) old.remove();
  input.classList.toggle("invalid", !!msg);
  if (msg) input.parentElement.insertAdjacentHTML("beforeend", `<span class="err">${msg}</span>`);
}

function validateForm() {
  let ok = true;
  for (const name of [...NUMBER_FIELDS, ...TEXT_FIELDS]) {
    const el = form.elements[name];
    let msg = "";
    if (el.value === "") msg = "Required";
    else if (el.type === "number") {
      const v = Number(el.value);
      if (v < Number(el.min) || v > Number(el.max)) msg = `Enter a value between ${el.min} and ${el.max}`;
    }
    setFieldError(el, msg);
    if (msg) ok = false;
  }
  const built = Number(form.elements.yr_built.value), reno = Number(form.elements.yr_renovated.value);
  if (reno && reno < built) { setFieldError(form.elements.yr_renovated, "Cannot be before year built"); ok = false; }
  return ok;
}

function setLoading(on) {
  busy = on;
  submitBtn.disabled = on;
  spinner.hidden = !on;
  label.textContent = on ? "Estimating…" : "Estimate Price";
}

// ----- submit -----
form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (busy) return;                 // block double submissions
  showError("");
  if (!validateForm()) return;

  const payload = {};
  NUMBER_FIELDS.forEach(n => payload[n] = Number(form.elements[n].value));
  TEXT_FIELDS.forEach(n => payload[n] = form.elements[n].value);

  setLoading(true);
  try {
    const res = await fetch(`${API_BASE}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok || !data.success) {
      // Show per-field messages from the API (422) or a general message.
      if (data.details) Object.entries(data.details).forEach(([k, m]) => form.elements[k] && setFieldError(form.elements[k], m));
      throw new Error(data.error || "Prediction failed.");
    }
    const money = new Intl.NumberFormat("en-US", { style: "currency", currency: data.currency, maximumFractionDigits: 0 });
    document.getElementById("price").textContent = money.format(data.predicted_price);
    form.hidden = true;
    resultBox.hidden = false;
    resultBox.scrollIntoView({ behavior: "smooth", block: "center" });
  } catch (err) {
    showError(err instanceof TypeError
      ? "Cannot reach the prediction server. Is the Flask backend running at " + API_BASE + "?"
      : err.message);
  } finally {
    setLoading(false);
  }
});

citySel.addEventListener("change", refreshZips);

document.getElementById("againBtn").addEventListener("click", () => {
  form.reset();
  form.querySelectorAll(".err").forEach(e => e.remove());
  form.querySelectorAll(".invalid").forEach(e => e.classList.remove("invalid"));
  refreshZips();
  resultBox.hidden = true;
  form.hidden = false;
  document.getElementById("predict").scrollIntoView({ behavior: "smooth" });
});

loadOptions();
