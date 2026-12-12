/* =========================================================
   Navigation
========================================================= */
const navItems = document.querySelectorAll(".nav-item");
const views = document.querySelectorAll(".view");
const loadedViews = new Set();

function showView(name) {
  navItems.forEach((btn) => btn.classList.toggle("active", btn.dataset.view === name));
  views.forEach((view) => view.classList.toggle("active", view.id === `view-${name}`));

  // Each data-backed view fetches on first visit only, not on every
  // click, so switching tabs afterward is instant.
  if (!loadedViews.has(name)) {
    loadedViews.add(name);
    if (name === "model") loadModelPerformance();
    if (name === "fairness") loadFairnessAudit();
    if (name === "dataset") loadDatasetOverview();
    if (name === "modelcard") loadModelCard();
  }
}

navItems.forEach((btn) => {
  btn.addEventListener("click", () => showView(btn.dataset.view));
});

/* =========================================================
   Predict form
========================================================= */
const form = document.getElementById("predict-form");
const submitButton = form.querySelector("button[type='submit']");

const resultEmpty = document.getElementById("result-empty");
const resultBox = document.getElementById("result");
const scoreNumber = document.getElementById("score-number");
const intervalBox = document.getElementById("interval");
const intervalFill = document.getElementById("interval-fill");
const intervalMarker = document.getElementById("interval-marker");
const intervalText = document.getElementById("interval-text");

const explanationBox = document.getElementById("explanation");
const baseValueSpan = document.getElementById("base-value");
const barsContainer = document.getElementById("bars");
const barsTotal = document.getElementById("bars-total");

const errorBox = document.getElementById("error");

function renderBars(container, contributions) {
  container.innerHTML = "";
  const maxAbs = Math.max(...contributions.map((c) => Math.abs(c.contribution)), 0.01);

  contributions.forEach((c, index) => {
    const isPositive = c.contribution >= 0;
    const widthPercent = (Math.abs(c.contribution) / maxAbs) * 50;
    const sign = isPositive ? "+" : "";

    const row = document.createElement("div");
    row.className = "bar-row";
    row.style.animationDelay = `${index * 55}ms`;

    row.innerHTML = `
      <div class="bar-label-row">
        <span class="bar-label">${c.feature}</span>
        <span class="bar-value ${isPositive ? "positive" : "negative"}">${sign}${c.contribution.toFixed(2)}</span>
      </div>
      <div class="bar-track">
        <div class="bar-fill ${isPositive ? "positive" : "negative"}"></div>
      </div>
    `;

    container.appendChild(row);
    requestAnimationFrame(() => {
      row.querySelector(".bar-fill").style.width = `${widthPercent}%`;
    });
  });
}

function setLoading(isLoading) {
  submitButton.disabled = isLoading;
  submitButton.classList.toggle("loading", isLoading);
  submitButton.querySelector(".btn-label").textContent = isLoading
    ? "Predicting…"
    : "Predict math score";
}

form.addEventListener("submit", async function (event) {
  event.preventDefault();

  resultEmpty.classList.add("hidden");
  resultBox.classList.add("hidden");
  explanationBox.classList.add("hidden");
  errorBox.classList.add("hidden");
  setLoading(true);

  const payload = {
    gender: document.getElementById("gender").value,
    "race/ethnicity": document.getElementById("race").value,
    parental_level_of_education: document.getElementById("education").value,
    lunch: document.getElementById("lunch").value,
    test_preparation_course: document.getElementById("prep").value,
  };

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail ? JSON.stringify(data.detail) : "Prediction failed");
    }

    scoreNumber.textContent = data.predicted_math_score;

    // A single number implies more certainty than the model has, so the
    // prediction is shown together with a range drawn on the 0 to 100 scale.
    if (data.interval) {
      const { lower, upper, level } = data.interval;
      intervalFill.style.left = `${lower}%`;
      intervalFill.style.width = `${upper - lower}%`;
      intervalMarker.style.left = `${data.predicted_math_score}%`;
      intervalText.textContent =
        `${Math.round(level * 100)}% prediction range: ${lower.toFixed(1)} to ` +
        `${upper.toFixed(1)}. The range is wide because only five background ` +
        `factors are known, and the model explains a modest share of the ` +
        `differences between students.`;
      intervalBox.classList.remove("hidden");
    } else {
      intervalBox.classList.add("hidden");
    }
    resultBox.classList.remove("hidden");

    baseValueSpan.textContent = data.base_value;
    renderBars(barsContainer, data.contributions);

    // Shows that the bars reconcile with the prediction: baseline plus the
    // net effect of every factor equals the predicted score.
    const shift = data.predicted_math_score - data.base_value;
    barsTotal.textContent =
      `Baseline ${data.base_value.toFixed(2)} ${shift >= 0 ? "+" : "-"} ` +
      `${Math.abs(shift).toFixed(2)} (net effect of all factors) = ` +
      `${data.predicted_math_score.toFixed(2)} predicted`;
    explanationBox.classList.remove("hidden");

  } catch (err) {
    errorBox.textContent = `Something went wrong: ${err.message}`;
    errorBox.classList.remove("hidden");

  } finally {
    setLoading(false);
  }
});

/* ---------------------------------------------------------
   Presets
   Gender and race/ethnicity are held constant across both
   presets, on purpose: the point is to isolate the effect of
   preparation and support factors, not to imply anything about
   demographic traits themselves.
--------------------------------------------------------- */
const PRESETS = {
  high: {
    gender: "female",
    race: "group C",
    education: "master's degree",
    lunch: "standard",
    prep: "completed",
  },
  low: {
    gender: "female",
    race: "group C",
    education: "some high school",
    lunch: "free/reduced",
    prep: "none",
  },
};

document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const preset = PRESETS[btn.dataset.preset];
    document.getElementById("gender").value = preset.gender;
    document.getElementById("race").value = preset.race;
    document.getElementById("education").value = preset.education;
    document.getElementById("lunch").value = preset.lunch;
    document.getElementById("prep").value = preset.prep;
    form.requestSubmit();
  });
});

/* =========================================================
   Model Performance view
========================================================= */
async function loadModelPerformance() {
  const container = document.getElementById("model-content");

  try {
    const response = await fetch("/model-info");
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Failed to load model metrics");

    const before = data.before_leakage.linear_regression.rmse;
    const after = data.after_leakage_fix["Linear Regression"].rmse;

    const models = { ...data.after_leakage_fix, "Random Forest (Tuned)": data.tuned_random_forest };
    const maxRmse = Math.max(...Object.values(models).map((m) => m.rmse));

    const compareRows = Object.entries(models).map(([name, m]) => {
      const isFinal = name.toLowerCase() === data.final_model.toLowerCase();
      const widthPercent = (m.rmse / maxRmse) * 100;
      return `
        <div class="compare-row">
          <div class="compare-label-row">
            <span class="compare-label ${isFinal ? "is-final" : ""}">${name}</span>
            <span class="compare-value">RMSE ${m.rmse.toFixed(2)} · MAE ${m.mae.toFixed(2)}</span>
          </div>
          <div class="compare-track">
            <div class="compare-fill ${isFinal ? "is-final" : ""}" data-width="${widthPercent}"></div>
          </div>
        </div>
      `;
    }).join("");

    container.innerHTML = `
      <div class="callout">
        <div class="callout-stat">
          <div class="callout-number">${before}</div>
          <div class="callout-label">Before fix (RMSE)</div>
        </div>
        <span class="callout-arrow">→</span>
        <div class="callout-stat">
          <div class="callout-number">${after}</div>
          <div class="callout-label">After fix (RMSE)</div>
        </div>
        <p class="callout-text">
          An earlier version used the student's reading and writing scores as
          features. Since those come from the same exam sitting as the
          target, this leaked the answer rather than predicting it. Removing
          them raised RMSE from ${before} to ${after}, which looks worse and is
          genuinely honest.
        </p>
      </div>

      <div class="panel">
        <h2>Model comparison</h2>
        <p class="panel-note">Evaluated on the same held-out test set (${data.test_set_size} students), after the leakage fix.</p>
        ${compareRows}
      </div>
    `;

    container.querySelectorAll(".compare-fill").forEach((el) => {
      requestAnimationFrame(() => { el.style.width = `${el.dataset.width}%`; });
    });

    // Extra analysis panels load independently, so a missing report never
    // breaks the rest of this page.
    await appendModelAnalysis(container, data);

  } catch (err) {
    container.innerHTML = `<div class="error">${err.message}</div>`;
  }
}

/* ---------------------------------------------------------
   Extra Model Performance panels: headline numbers, the wider model
   comparison, and feature ablation. Each reads a real report endpoint.
--------------------------------------------------------- */
async function fetchReport(url) {
  try {
    const response = await fetch(url);
    const data = await response.json();
    if (!response.ok) return { ok: false, message: data.detail || "Unavailable" };
    return { ok: true, rows: data.rows };
  } catch (err) {
    return { ok: false, message: err.message };
  }
}

function unavailablePanel(title, message) {
  return `<div class="panel"><h2>${title}</h2><p class="panel-note">Not available yet. ${message}</p></div>`;
}

async function appendModelAnalysis(container, modelInfo) {
  try {
    const [comparison, importance] = await Promise.all([
      fetchReport("/model-comparison"),
      fetchReport("/feature-importance"),
    ]);

    let html = "";

    // Headline numbers: how much the model explains, and how trustworthy its ranges are.
    const stats = [];
    if (comparison.ok) {
      const finalRow = comparison.rows.find(
        (r) => r.model.toLowerCase() === modelInfo.final_model.toLowerCase()
      );
      if (finalRow) {
        stats.push({ value: finalRow.test_r2.toFixed(2), label: "Test R²: share of score variation explained" });
      }
    }
    if (modelInfo.intervals) {
      const iv = modelInfo.intervals;
      stats.push({ value: `${(iv.test_coverage * 100).toFixed(1)}%`, label: `Actual coverage of the ${Math.round(iv.level * 100)}% prediction range` });
      stats.push({ value: `${iv.test_avg_width.toFixed(1)} pts`, label: "Average prediction range width" });
    }
    if (stats.length) {
      html += `<div class="stat-grid">${stats.map((s) =>
        `<div class="stat-card"><div class="stat-value">${s.value}</div><div class="stat-label">${s.label}</div></div>`
      ).join("")}</div>`;
    }

    // Wider model comparison.
    if (comparison.ok) {
      const rows = [...comparison.rows].sort((a, b) => a.cv_rmse_mean - b.cv_rmse_mean);
      const maxCv = Math.max(...rows.map((r) => r.cv_rmse_mean));
      const avgStd = rows.reduce((sum, r) => sum + r.cv_rmse_std, 0) / rows.length;
      const rowsHtml = rows.map((r) => {
        const isBaseline = r.model.toLowerCase().includes("baseline");
        return `
          <div class="compare-row">
            <div class="compare-label-row">
              <span class="compare-label">${r.model}</span>
              <span class="compare-value">CV ${r.cv_rmse_mean.toFixed(2)} (±${r.cv_rmse_std.toFixed(2)}) · test ${r.test_rmse.toFixed(2)} · R² ${r.test_r2.toFixed(2)}</span>
            </div>
            <div class="compare-track">
              <div class="compare-fill ${isBaseline ? "is-baseline" : ""}" data-width="${(r.cv_rmse_mean / maxCv) * 100}"></div>
            </div>
          </div>`;
      }).join("");
      html += `
        <div class="panel">
          <h2>Wider model comparison</h2>
          <p class="panel-note">
            Cross-validated error on the training set, the fair basis for comparing models.
            Typical fold-to-fold variation is about ±${avgStd.toFixed(1)}, so models closer
            than that are effectively tied. The mean-guess baseline shows what no model at
            all would score. Lower is better.
          </p>
          ${rowsHtml}
        </div>`;
    } else {
      html += unavailablePanel("Wider model comparison", comparison.message);
    }

    // Feature ablation.
    if (importance.ok) {
      const maxInc = Math.max(...importance.rows.map((r) => r.rmse_increase), 0.01);
      const rowsHtml = importance.rows.map((r) => `
          <div class="compare-row">
            <div class="compare-label-row">
              <span class="compare-label">${r.feature}</span>
              <span class="compare-value">+${r.rmse_increase.toFixed(2)} RMSE (+${r.increase_pct.toFixed(1)}%)</span>
            </div>
            <div class="compare-track">
              <div class="compare-fill" data-width="${Math.max(0, r.rmse_increase / maxInc) * 100}"></div>
            </div>
          </div>`).join("");
      html += `
        <div class="panel">
          <h2>What each feature contributes</h2>
          <p class="panel-note">
            How much worse the cross-validated error gets when that feature is removed from
            the deployed model. A small bar means the feature adds little, which strengthens
            the case for dropping sensitive features such as race/ethnicity.
          </p>
          ${rowsHtml}
        </div>`;
    } else {
      html += unavailablePanel("What each feature contributes", importance.message);
    }

    const before = container.querySelectorAll(".compare-fill").length;
    container.insertAdjacentHTML("beforeend", html);
    Array.from(container.querySelectorAll(".compare-fill")).slice(before).forEach((el) => {
      requestAnimationFrame(() => { el.style.width = `${el.dataset.width}%`; });
    });
  } catch (err) {
    console.error("Could not load extra model analysis:", err);
  }
}

/* =========================================================
   Fairness Audit view
========================================================= */
async function loadFairnessAudit() {
  const container = document.getElementById("fairness-content");

  try {
    const response = await fetch("/fairness-audit");
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Failed to load fairness audit");

    const groups = {};
    data.rows.forEach((row) => {
      if (!groups[row.group]) groups[row.group] = [];
      groups[row.group].push(row);
    });

    const groupsHtml = Object.entries(groups).map(([groupName, rows]) => {
      const maxAbs = Math.max(...rows.map((r) => Math.abs(r.avg_shap_contribution)), 0.01);
      const barsHtml = rows.map((r) => {
        const isPositive = r.avg_shap_contribution >= 0;
        const widthPercent = (Math.abs(r.avg_shap_contribution) / maxAbs) * 50;
        const sign = isPositive ? "+" : "";
        return `
          <div class="bar-row">
            <div class="bar-label-row">
              <span class="bar-label">${r.category} <span style="color:var(--ink-45); font-weight:400;">(n=${r.count}, RMSE ${r.rmse.toFixed(1)}${r.interval_coverage != null ? `, range covers ${Math.round(r.interval_coverage * 100)}%` : ""})</span></span>
              <span class="bar-value ${isPositive ? "positive" : "negative"}">${sign}${r.avg_shap_contribution.toFixed(2)}</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill ${isPositive ? "positive" : "negative"}" data-width="${widthPercent}"></div>
            </div>
          </div>
        `;
      }).join("");

      return `
        <div class="panel fairness-group">
          <h2>${groupName}</h2>
          ${barsHtml}
        </div>
      `;
    }).join("");

    container.innerHTML = groupsHtml;

    container.querySelectorAll(".bar-fill").forEach((el, i) => {
      setTimeout(() => { el.style.width = `${el.dataset.width}%`; }, i * 25);
    });

  } catch (err) {
    container.innerHTML = `<div class="error">${err.message}</div>`;
  }
}

/* =========================================================
   Dataset Overview view
========================================================= */
async function loadDatasetOverview() {
  const container = document.getElementById("dataset-content");

  try {
    const response = await fetch("/dataset-info");
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Failed to load dataset info");

    function distRows(counts) {
      const max = Math.max(...Object.values(counts));
      return Object.entries(counts).map(([name, count]) => {
        const widthPercent = (count / max) * 100;
        return `
          <div class="dist-row">
            <span class="dist-name">${name}</span>
            <div class="dist-track"><div class="dist-fill" data-width="${widthPercent}"></div></div>
            <span class="dist-count">${count}</span>
          </div>
        `;
      }).join("");
    }

    container.innerHTML = `
      <div class="stat-grid">
        <div class="stat-card"><div class="stat-value">${data.total_students}</div><div class="stat-label">Total students</div></div>
        <div class="stat-card"><div class="stat-value">${data.average_math_score}</div><div class="stat-label">Avg. math score</div></div>
        <div class="stat-card"><div class="stat-value">${data.average_reading_score}</div><div class="stat-label">Avg. reading score</div></div>
        <div class="stat-card"><div class="stat-value">${data.average_writing_score}</div><div class="stat-label">Avg. writing score</div></div>
      </div>

      <div class="panel">
        <h2>Gender</h2>
        ${distRows(data.gender)}
      </div>
      <div class="panel">
        <h2>Race / ethnicity</h2>
        ${distRows(data.race_ethnicity)}
      </div>
      <div class="panel">
        <h2>Parental level of education</h2>
        ${distRows(data.parental_level_of_education)}
      </div>
      <div class="panel">
        <h2>Lunch type</h2>
        ${distRows(data.lunch)}
      </div>
      <div class="panel">
        <h2>Test preparation course</h2>
        ${distRows(data.test_preparation_course)}
      </div>
    `;

    container.querySelectorAll(".dist-fill").forEach((el, i) => {
      setTimeout(() => { el.style.width = `${el.dataset.width}%`; }, i * 20);
    });

  } catch (err) {
    container.innerHTML = `<div class="error">${err.message}</div>`;
  }
}

/* =========================================================
   Model Card view
========================================================= */
async function loadModelCard() {
  const container = document.getElementById("modelcard-content");

  try {
    const response = await fetch("/model-card");
    const card = await response.json();
    if (!response.ok) throw new Error(card.detail || "Failed to load the model card");

    const list = (items) => `<ul class="card-list">${items.map((x) => `<li>${x}</li>`).join("")}</ul>`;
    const pair = (c) => `${c.category} (${c.value})`;

    const details = `<dl class="kv">${card.details.map((d) =>
      `<dt>${d.label}</dt><dd>${d.value}</dd>`).join("")}</dl>`;

    const stats = card.performance.overall.map((m) =>
      `<div class="stat-card"><div class="stat-value">${m.value}</div><div class="stat-label">${m.label}</div></div>`
    ).join("");

    const groupRows = card.performance.groups.map((g) => {
      const cov = g.coverage_lowest ? `${g.coverage_lowest.category} (${Math.round(g.coverage_lowest.value * 100)}%)` : "n/a";
      return `<tr>
        <td>${g.group}</td>
        <td>${pair(g.rmse_lowest)}</td>
        <td>${pair(g.rmse_highest)}</td>
        <td>${cov}</td>
        <td>${g.smallest_group}</td>
      </tr>`;
    }).join("");

    const groupTable = card.performance.groups.length ? `
      <h3 class="card-subhead">Accuracy and reliability by group</h3>
      <div class="table-scroll">
        <table class="gap-table">
          <thead><tr><th>Feature</th><th>Lowest RMSE</th><th>Highest RMSE</th><th>Lowest range coverage</th><th>Smallest group</th></tr></thead>
          <tbody>${groupRows}</tbody>
        </table>
      </div>` : "";

    container.innerHTML = `
      <div class="panel"><h2>Model details</h2>${details}</div>

      <div class="panel">
        <h2>Intended use</h2>
        <h3 class="card-subhead">Primary uses</h3>${list(card.intended_use.primary)}
        <h3 class="card-subhead">Intended users</h3>${list(card.intended_use.users)}
        <h3 class="card-subhead">Out of scope</h3>${list(card.intended_use.out_of_scope)}
      </div>

      <div class="panel">
        <h2>Data</h2>
        <dl class="kv"><dt>Dataset</dt><dd>${card.data.name}</dd><dt>Size</dt><dd>${card.data.size}</dd></dl>
        ${list(card.data.notes)}
      </div>

      <div class="panel">
        <h2>Performance</h2>
        <div class="stat-grid">${stats}</div>
        ${groupTable}
      </div>

      <div class="panel"><h2>Limitations</h2>${list(card.limitations)}</div>
      <div class="panel"><h2>Ethical considerations</h2>${list(card.ethics)}</div>
      <div class="panel callout-panel"><h2>Recommendations</h2>${list(card.recommendations)}</div>
    `;
  } catch (err) {
    container.innerHTML = `<div class="error">${err.message}</div>`;
  }
}