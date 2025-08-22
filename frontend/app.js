document.addEventListener("DOMContentLoaded", () => {
  const API_BASE = "http://127.0.0.1:5000";  // Flask API endpoint

  // Buttons and Elements
  const trainBtn = document.getElementById("trainBtn");
  const csvInput = document.getElementById("csvFile");
  const trainOutput = document.getElementById("trainOutput");

  const predictForm = document.getElementById("predictForm");
  const addRowBtn = document.getElementById("addRowBtn");
  const predictBtn = document.getElementById("predictBtn");
  const predictOutput = document.getElementById("predictOutput");

  const checkModelBtn = document.getElementById("checkModelBtn");
  const modelBadge = document.getElementById("modelBadge");
  const metricOutput = document.getElementById("metricOutput");

  let chart;

  /** ---------- Helpers ---------- **/
  function pretty(obj) {
    return JSON.stringify(obj, null, 2);
  }

  async function getJSON(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  }

  async function postJSON(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  }

  function updateBadge(trained) {
    modelBadge.textContent = trained ? "Trained" : "Not Trained";
    modelBadge.style.background = trained ? "#15351e" : "#2a354f";
    modelBadge.style.borderColor = trained ? "#2e7d32" : "#223055";
  }

  /** ---------- Train ---------- **/
  trainBtn.addEventListener("click", async () => {
    try {
      if (!csvInput.files[0]) {
        trainOutput.textContent = "⚠️ Please choose a CSV file first.";
        return;
      }

      const form = new FormData();
      form.append("file", csvInput.files[0]);

      trainOutput.textContent = "⏳ Training in progress...";
      const res = await fetch(`${API_BASE}/train`, {
        method: "POST",
        body: form,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Training failed.");

      trainOutput.textContent = pretty(data);
      updateBadge(true);

      if (data.metrics) renderMetrics(data.metrics);
    } catch (err) {
      trainOutput.textContent = `❌ ${err.message || err}`;
    }
  });

  /** ---------- Add row ---------- **/
  addRowBtn.addEventListener("click", () => {
    const container = document.createElement("div");
    container.className = "grid predict-row";

    predictForm.querySelectorAll("input").forEach(inp => {
      const wrap = document.createElement("div");
      const label = document.createElement("label");
      label.textContent = inp.name;

      const input = document.createElement("input");
      input.name = inp.name;
      input.type = inp.type;
      input.step = "any";
      input.value = inp.value; // clone current values

      wrap.appendChild(label);
      wrap.appendChild(input);
      container.appendChild(wrap);
    });

    predictForm.parentNode.insertBefore(container, predictForm.nextSibling);
  });

  /** ---------- Predict ---------- **/
  predictBtn.addEventListener("click", async () => {
    try {
      const rows = [];

      // Collect rows: the original form + any dynamically added rows
      const groups = [predictForm, ...document.querySelectorAll(".predict-row")];

      groups.forEach(group => {
        let obj = {};
        group.querySelectorAll("input").forEach(inp => {
          if (inp.value.trim() !== "") {
            obj[inp.name] = inp.type === "number" ? Number(inp.value) : inp.value;
          }
        });
        if (Object.keys(obj).length > 0) rows.push(obj);
      });

      if (rows.length === 0) {
        predictOutput.textContent = "⚠️ Please fill at least one row.";
        return;
      }

      predictOutput.textContent = "⏳ Predicting...";
      const data = await postJSON(`${API_BASE}/predict`, { rows });
      predictOutput.textContent = pretty(data);
    } catch (err) {
      predictOutput.textContent = `❌ ${err.message || err}`;
    }
  });

  /** ---------- Model status & metrics ---------- **/
  checkModelBtn.addEventListener("click", async () => {
    try {
      const data = await getJSON(`${API_BASE}/metrics`);
      updateBadge(!!data.trained);
      metricOutput.textContent = pretty(data);

      if (data.metrics) renderMetrics(data.metrics);
    } catch (err) {
      metricOutput.textContent = `❌ ${err.message || err}`;
    }
  });

  /** ---------- Metrics chart ---------- **/
  function renderMetrics(metrics) {
    const ctx = document.getElementById("metricChart");

    if (chart) chart.destroy(); // avoid duplicate chart

    chart = new Chart(ctx, {
      type: "bar",
      data: {
        labels: ["RMSE", "R²"],
        datasets: [
          {
            label: "Training Metrics",
            data: [metrics.rmse, metrics.r2],
            backgroundColor: ["#4caf50", "#2196f3"]
          }
        ]
      },
      options: {
        responsive: true,
        plugins: {
          legend: { display: false }
        },
        scales: {
          y: { beginAtZero: true }
        }
      }
    });
  }

  /** ---------- On page load ---------- **/
  (async () => {
    try {
      const data = await getJSON(`${API_BASE}/metrics`);
      updateBadge(!!data.trained);
    } catch {
      updateBadge(false);
    }
  })();
});
