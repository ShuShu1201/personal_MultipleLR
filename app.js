// ============================================================================
// RT-IoT2022 ML Lab — Interactive Charts, Tables & Edge Gateway Simulator
// ============================================================================

document.addEventListener("DOMContentLoaded", () => {
  // Global Chart.js Dark Theme Defaults
  if (typeof Chart !== "undefined") {
    Chart.defaults.color = "#94a3b8";
    Chart.defaults.font.family = '"Inter", "Noto Sans TC", sans-serif';
    Chart.defaults.borderColor = "rgba(148, 163, 184, 0.1)";
  }

  const state = {
    activeTab: "compare",
    visibleMethods: new Set(RT_IOT_DATA.methods.map((m) => m.id)),
    cipiModel: "multi",
    showAnomalies: true,
    charts: {}
  };

  // --------------------------------------------------------------------------
  // 1. Navigation Tabs
  // --------------------------------------------------------------------------
  const navTabs = document.querySelectorAll(".nav-tab");
  const tabPanels = document.querySelectorAll(".tab-panel");

  navTabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      state.activeTab = target;

      navTabs.forEach((b) => {
        const active = b.dataset.tab === target;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });

      tabPanels.forEach((panel) => {
        panel.classList.toggle("active", panel.id === `tab-${target}`);
      });

      // Ensure charts inside newly shown tab initialize or resize cleanly
      if (target === "matrix") {
        initMatrixCharts();
      } else if (target === "dataset") {
        initDistributionCharts();
      }
      Object.values(state.charts).forEach((ch) => {
        if (ch && typeof ch.resize === "function") ch.resize();
      });
    });
  });

  // --------------------------------------------------------------------------
  // 2. Tab 1: 5-Method Feature Selection Comparison Charts
  // --------------------------------------------------------------------------
  function renderMethodPills() {
    const container = document.getElementById("method-pills");
    container.innerHTML = "";
    RT_IOT_DATA.methods.forEach((method) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "method-pill" + (state.visibleMethods.has(method.id) ? "" : " inactive");
      btn.dataset.methodId = method.id;
      btn.innerHTML = `<span class="method-dot" style="background:${method.color}; box-shadow:0 0 8px ${method.color};"></span>${method.name}`;
      btn.addEventListener("click", () => {
        if (state.visibleMethods.has(method.id)) {
          if (state.visibleMethods.size > 1) {
            state.visibleMethods.delete(method.id);
          }
        } else {
          state.visibleMethods.add(method.id);
        }
        renderMethodPills();
        updateComparisonChartsVisibility();
      });
      container.appendChild(btn);
    });
  }

  function buildComparisonDatasets(metricKey) {
    return RT_IOT_DATA.methods.map((m) => ({
      label: m.shortName,
      data: m[metricKey],
      borderColor: m.color,
      backgroundColor: m.color,
      borderWidth: 2.3,
      borderDash: m.dashed ? [6, 4] : [],
      pointRadius: 3.5,
      pointHoverRadius: 6,
      pointBackgroundColor: m.color,
      pointBorderColor: "#0b1020",
      pointBorderWidth: 1.5,
      tension: 0.25,
      hidden: !state.visibleMethods.has(m.id)
    }));
  }

  function createComparisonCharts() {
    if (typeof Chart === "undefined") return;

    const commonOptions = (yTitle, yMin, yMax) => ({
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          position: "top",
          labels: {
            usePointStyle: true,
            pointStyle: "circle",
            boxWidth: 8,
            boxHeight: 8,
            padding: 14,
            color: "#cbd5e1",
            font: { size: 11.5 }
          },
          onClick: (_e, legendItem) => {
            const method = RT_IOT_DATA.methods[legendItem.datasetIndex];
            if (!method) return;
            if (state.visibleMethods.has(method.id)) {
              if (state.visibleMethods.size > 1) state.visibleMethods.delete(method.id);
            } else {
              state.visibleMethods.add(method.id);
            }
            renderMethodPills();
            updateComparisonChartsVisibility();
          }
        },
        tooltip: {
          backgroundColor: "rgba(10, 16, 30, 0.95)",
          borderColor: "rgba(56, 189, 248, 0.35)",
          borderWidth: 1,
          titleColor: "#f8fafc",
          bodyColor: "#cbd5e1",
          padding: 10,
          callbacks: {
            title: (items) => `特徵數量 k = ${items[0].label}`
          }
        }
      },
      scales: {
        x: {
          title: { display: true, text: "Number of Features (k)", color: "#94a3b8", font: { size: 11.5 } },
          grid: { color: "rgba(148, 163, 184, 0.07)" }
        },
        y: {
          min: yMin,
          max: yMax,
          title: { display: true, text: yTitle, color: "#94a3b8", font: { size: 11.5 } },
          grid: { color: "rgba(148, 163, 184, 0.08)" }
        }
      }
    });

    const rmseCtx = document.getElementById("chart-rmse").getContext("2d");
    state.charts.rmse = new Chart(rmseCtx, {
      type: "line",
      data: {
        labels: RT_IOT_DATA.featureCounts,
        datasets: buildComparisonDatasets("rmse")
      },
      options: commonOptions("Test RMSE (log1p scale)", 0.32, 0.68)
    });

    const r2Ctx = document.getElementById("chart-r2").getContext("2d");
    state.charts.r2 = new Chart(r2Ctx, {
      type: "line",
      data: {
        labels: RT_IOT_DATA.featureCounts,
        datasets: buildComparisonDatasets("adjR2")
      },
      options: commonOptions("Test Adjusted R²", 0.68, 0.94)
    });
  }

  function updateComparisonChartsVisibility() {
    [state.charts.rmse, state.charts.r2].forEach((chart) => {
      if (!chart) return;
      RT_IOT_DATA.methods.forEach((m, idx) => {
        chart.data.datasets[idx].hidden = !state.visibleMethods.has(m.id);
      });
      chart.update();
    });
  }

  document.getElementById("btn-reset-lines").addEventListener("click", () => {
    state.visibleMethods = new Set(RT_IOT_DATA.methods.map((m) => m.id));
    renderMethodPills();
    updateComparisonChartsVisibility();
  });

  // --------------------------------------------------------------------------
  // 3. Tab 1: 95% CI vs 95% PI Chart
  // --------------------------------------------------------------------------
  function buildCiPiDatasets() {
    const isMulti = state.cipiModel === "multi";
    const samples = RT_IOT_DATA.ciPiSamples;

    const meanData = samples.map((s) => (isMulti ? s.meanMulti : s.meanSimple));
    const ciUpper = samples.map((s) => (isMulti ? s.ciUpperMulti : s.ciUpperSimple));
    const ciLower = samples.map((s) => (isMulti ? s.ciLowerMulti : s.ciLowerSimple));
    const piUpper = samples.map((s) => (isMulti ? s.piUpperMulti : s.piUpperSimple));
    const piLower = samples.map((s) => (isMulti ? s.piLowerMulti : s.piLowerSimple));

    const normalActual = samples.map((s) => {
      const isAnom = isMulti ? s.isAnomalyMulti : s.isAnomalySimple;
      return isAnom && state.showAnomalies ? null : s.actual;
    });

    const anomalyActual = samples.map((s) => {
      const isAnom = isMulti ? s.isAnomalyMulti : s.isAnomalySimple;
      return isAnom && state.showAnomalies ? s.actual : null;
    });

    const anomalyCount = samples.filter((s) => (isMulti ? s.isAnomalyMulti : s.isAnomalySimple)).length;
    const badge = document.getElementById("cipi-anomaly-badge");
    badge.textContent = `偵測異常暴增：${anomalyCount} 筆 / ${samples.length} 抽樣連線`;

    const titleEl = document.getElementById("cipi-chart-title");
    titleEl.textContent = isMulti
      ? "Multiple Linear Regression (OLS, k=12) — 95% CI vs 95% PI"
      : "Simple Linear Regression (Baseline, k=1) — 95% CI vs 95% PI（區間明顯較寬）";

    return [
      {
        label: "95% PI Upper",
        data: piUpper,
        borderColor: "rgba(129, 140, 248, 0.45)",
        borderWidth: 1,
        borderDash: [4, 4],
        pointRadius: 0,
        fill: false,
        tension: 0.25
      },
      {
        label: "95% Prediction Interval (PI)",
        data: piLower,
        borderColor: "rgba(129, 140, 248, 0.45)",
        backgroundColor: "rgba(129, 140, 248, 0.17)",
        borderWidth: 1,
        borderDash: [4, 4],
        pointRadius: 0,
        fill: "-1",
        tension: 0.25
      },
      {
        label: "95% CI Upper",
        data: ciUpper,
        borderColor: "rgba(56, 189, 248, 0.5)",
        borderWidth: 1,
        pointRadius: 0,
        fill: false,
        tension: 0.25
      },
      {
        label: "95% Confidence Interval (CI)",
        data: ciLower,
        borderColor: "rgba(56, 189, 248, 0.5)",
        backgroundColor: "rgba(56, 189, 248, 0.34)",
        borderWidth: 1,
        pointRadius: 0,
        fill: "-1",
        tension: 0.25
      },
      {
        label: "OLS 預測均值 (Regression Line)",
        data: meanData,
        borderColor: "#38bdf8",
        borderWidth: 2.5,
        pointRadius: 0,
        fill: false,
        tension: 0.25
      },
      {
        label: "正常觀測流量 log(1+y)",
        data: normalActual,
        showLine: false,
        pointRadius: 3.3,
        pointHoverRadius: 5.5,
        pointBackgroundColor: "#94a3b8",
        pointBorderColor: "rgba(15,23,42,0.8)",
        pointBorderWidth: 1
      },
      {
        label: "異常流量告警 (> 95% PI 上界)",
        data: anomalyActual,
        showLine: false,
        pointRadius: 6,
        pointHoverRadius: 8,
        pointBackgroundColor: "#f43f5e",
        pointBorderColor: "#ffffff",
        pointBorderWidth: 1.5
      }
    ];
  }

  function createCiPiChart() {
    if (typeof Chart === "undefined") return;
    const ctx = document.getElementById("chart-cipi").getContext("2d");
    const labels = RT_IOT_DATA.ciPiSamples.map((s) => `#${s.idx}`);

    state.charts.cipi = new Chart(ctx, {
      type: "line",
      data: {
        labels,
        datasets: buildCiPiDatasets()
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: {
            position: "top",
            labels: {
              usePointStyle: true,
              boxWidth: 9,
              padding: 14,
              color: "#cbd5e1",
              filter: (item) => !item.text.includes("Upper")
            }
          },
          tooltip: {
            backgroundColor: "rgba(10, 16, 30, 0.96)",
            borderColor: "rgba(56, 189, 248, 0.4)",
            borderWidth: 1,
            padding: 12,
            callbacks: {
              title: (items) => {
                const s = RT_IOT_DATA.ciPiSamples[items[0].dataIndex];
                return `${s.flowId} · ${s.attackType}`;
              },
              label: () => null,
              afterBody: (items) => {
                const s = RT_IOT_DATA.ciPiSamples[items[0].dataIndex];
                const isMulti = state.cipiModel === "multi";
                const mean = isMulti ? s.meanMulti : s.meanSimple;
                const ciL = isMulti ? s.ciLowerMulti : s.ciLowerSimple;
                const ciU = isMulti ? s.ciUpperMulti : s.ciUpperSimple;
                const piL = isMulti ? s.piLowerMulti : s.piLowerSimple;
                const piU = isMulti ? s.piUpperMulti : s.piUpperSimple;
                const anom = isMulti ? s.isAnomalyMulti : s.isAnomalySimple;
                return [
                  `實際觀測 log(1+y): ${s.actual.toFixed(3)} (${Math.round(Math.expm1(s.actual)).toLocaleString()} B/s)`,
                  `OLS 預測均值: ${mean.toFixed(3)}`,
                  `95% CI: [${ciL.toFixed(3)}, ${ciU.toFixed(3)}]`,
                  `95% PI: [${piL.toFixed(3)}, ${piU.toFixed(3)}]`,
                  `狀態判定: ${anom ? "⚠️ 超出 95% PI 上界 (異常告警)" : "✅ 正常落於預測區間內"}`
                ];
              }
            }
          }
        },
        scales: {
          x: {
            title: { display: true, text: "Sorted Test Flow Samples (依 OLS 預測吞吐量排序)", color: "#94a3b8" },
            grid: { display: false },
            ticks: { maxTicksLimit: 12 }
          },
          y: {
            min: 0,
            max: 12.5,
            title: { display: true, text: "log(1 + payload_bytes_per_second)", color: "#94a3b8" },
            grid: { color: "rgba(148, 163, 184, 0.08)" }
          }
        }
      }
    });
  }

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.cipiModel = btn.dataset.model;
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      if (state.charts.cipi) {
        state.charts.cipi.data.datasets = buildCiPiDatasets();
        state.charts.cipi.update();
      }
    });
  });

  document.getElementById("toggle-anomalies").addEventListener("change", (e) => {
    state.showAnomalies = e.target.checked;
    if (state.charts.cipi) {
      state.charts.cipi.data.datasets = buildCiPiDatasets();
      state.charts.cipi.update();
    }
  });

  // --------------------------------------------------------------------------
  // 4. Tab 2: Evaluation Matrix & OLS Coefficients Table
  // --------------------------------------------------------------------------
  function renderModelComparisonTable() {
    const tbody = document.getElementById("model-comparison-tbody");
    tbody.innerHTML = RT_IOT_DATA.modelComparison
      .map(
        (r) => `
      <tr class="${r.highlight ? "row-highlight" : ""}">
        <td><strong>${r.model}</strong> ${r.highlight ? '<span class="badge badge-green">推薦主模型</span>' : ""}</td>
        <td><span class="badge ${r.split.includes("Test") ? "badge-blue" : "badge-slate"}">${r.split}</span></td>
        <td class="mono-text">${r.k}</td>
        <td class="mono-text">${r.r2.toFixed(4)}</td>
        <td class="mono-text"><strong>${r.adjR2.toFixed(4)}</strong></td>
        <td class="mono-text">${r.maeLog.toFixed(4)}</td>
        <td class="mono-text">${r.mseLog.toFixed(4)}</td>
        <td class="mono-text"><strong>${r.rmseLog.toFixed(4)}</strong></td>
        <td class="mono-text">${r.maeOrig.toLocaleString()}</td>
        <td class="mono-text">${r.rmseOrig.toLocaleString()}</td>
      </tr>`
      )
      .join("");
  }

  function renderOlsTable(query = "") {
    const tbody = document.getElementById("ols-coef-tbody");
    const q = query.trim().toLowerCase();
    const rows = RT_IOT_DATA.olsCoefficients.filter(
      (c) =>
        c.feature.toLowerCase().includes(q) ||
        c.category.toLowerCase().includes(q) ||
        c.desc.toLowerCase().includes(q)
    );

    tbody.innerHTML = rows
      .map((c) => {
        const signClass = c.beta >= 0 ? "text-pos" : "text-neg";
        const signPrefix = c.beta > 0 ? "+" : "";
        return `
        <tr>
          <td class="mono-text"><strong>${c.feature}</strong></td>
          <td><span class="badge badge-purple">${c.category}</span></td>
          <td class="mono-text ${signClass}">${signPrefix}${c.beta.toFixed(4)}</td>
          <td class="mono-text">${c.se.toFixed(4)}</td>
          <td class="mono-text">${c.tStat.toFixed(2)}</td>
          <td class="mono-text"><span class="badge badge-green">${c.pValue}</span></td>
          <td class="mono-text">${typeof c.vif === "number" ? c.vif.toFixed(2) : c.vif}</td>
          <td class="wrap-cell">${c.desc}</td>
        </tr>`;
      })
      .join("");
  }

  document.getElementById("ols-search").addEventListener("input", (e) => {
    renderOlsTable(e.target.value);
  });

  function initMatrixCharts() {
    if (typeof Chart === "undefined") return;
    if (!state.charts.trainTestRmse) {
      const ctx1 = document.getElementById("chart-train-test-rmse").getContext("2d");
      state.charts.trainTestRmse = new Chart(ctx1, {
        type: "bar",
        data: {
          labels: ["Simple Baseline (k=1)", "Multiple OLS (k=12)"],
          datasets: [
            {
              label: "Train RMSE (log1p)",
              data: [0.6391, 0.3376],
              backgroundColor: "rgba(56, 189, 248, 0.72)",
              borderColor: "#38bdf8",
              borderWidth: 1.5,
              borderRadius: 8
            },
            {
              label: "Test RMSE (log1p)",
              data: [0.6425, 0.3418],
              backgroundColor: "rgba(16, 185, 129, 0.75)",
              borderColor: "#34d399",
              borderWidth: 1.5,
              borderRadius: 8
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { position: "top", labels: { color: "#cbd5e1" } }
          },
          scales: {
            y: { beginAtZero: true, max: 0.75, title: { display: true, text: "RMSE (log1p)" } },
            x: { grid: { display: false } }
          }
        }
      });
    }

    if (!state.charts.olsBeta) {
      const features = RT_IOT_DATA.olsCoefficients
        .filter((c) => !c.feature.startsWith("const"))
        .sort((a, b) => Math.abs(b.beta) - Math.abs(a.beta));

      const ctx2 = document.getElementById("chart-ols-beta").getContext("2d");
      state.charts.olsBeta = new Chart(ctx2, {
        type: "bar",
        data: {
          labels: features.map((f) => f.feature),
          datasets: [
            {
              label: "標準化係數 β",
              data: features.map((f) => f.beta),
              backgroundColor: features.map((f) =>
                f.beta >= 0 ? "rgba(56, 189, 248, 0.78)" : "rgba(251, 146, 60, 0.8)"
              ),
              borderColor: features.map((f) => (f.beta >= 0 ? "#38bdf8" : "#fb923c")),
              borderWidth: 1,
              borderRadius: 6
            }
          ]
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { title: { display: true, text: "Standardized β (對 log1p 吞吐量之影響)" } },
            y: { grid: { display: false }, ticks: { font: { family: "JetBrains Mono", size: 11 } } }
          }
        }
      });
    }
  }

  // --------------------------------------------------------------------------
  // 5. Tab 3: Interactive Edge Gateway Throughput & 95% PI Simulator
  // --------------------------------------------------------------------------
  const simInputs = {
    proto: document.getElementById("sim-proto"),
    service: document.getElementById("sim-service"),
    fwdPayload: document.getElementById("sim-fwd-payload"),
    duration: document.getElementById("sim-duration"),
    pktsSec: document.getElementById("sim-pkts-sec"),
    bwdPayload: document.getElementById("sim-bwd-payload"),
    iat: document.getElementById("sim-iat"),
    observed: document.getElementById("sim-observed")
  };

  function formatBps(val) {
    if (val >= 100000) return `${(val / 1000).toFixed(1)} KB/s`;
    if (val >= 10000) return `${Math.round(val).toLocaleString()} B/s`;
    return `${val.toFixed(1)} B/s`;
  }

  function updateSimulator() {
    const proto = simInputs.proto.value;
    const service = simInputs.service.value;
    const fwdPayload = Number(simInputs.fwdPayload.value);
    const duration = Number(simInputs.duration.value);
    const pktsSec = Number(simInputs.pktsSec.value);
    const bwdPayload = Number(simInputs.bwdPayload.value);
    const iat = Number(simInputs.iat.value);
    const observedBps = Number(simInputs.observed.value);

    // Update slider readout labels
    document.getElementById("val-fwd-payload").textContent = `${fwdPayload.toLocaleString()} B`;
    document.getElementById("val-duration").textContent = `${duration.toFixed(2)} s`;
    document.getElementById("val-pkts-sec").textContent = `${pktsSec} pkts/s`;
    document.getElementById("val-bwd-payload").textContent = `${bwdPayload.toLocaleString()} B`;
    document.getElementById("val-iat").textContent = `${iat.toFixed(3)} s`;
    document.getElementById("val-observed").textContent = `${observedBps.toLocaleString()} B/s`;

    // Physically grounded log-linear OLS throughput model aligned with RT-IoT2022 coefficients
    const zFwd = (Math.log1p(fwdPayload) - 6.3) / 1.45;
    const zDur = (Math.log(duration + 0.05) - 0.15) / 1.15;
    const zPkts = (Math.log1p(pktsSec) - 3.6) / 1.35;
    const zBwd = (Math.log1p(bwdPayload) - 5.4) / 1.65;
    const zIat = (Math.log(iat + 0.005) + 2.4) / 1.25;

    const protoTerm = proto === "tcp" ? 0.24 : proto === "udp" ? 0.08 : -0.14;
    const serviceTerm = service === "mqtt" ? -0.18 : service === "http" ? 0.26 : 0.0;

    let predLog =
      6.15 +
      1.18 * zFwd -
      0.92 * zDur +
      0.56 * zPkts +
      0.34 * zBwd -
      0.26 * zIat +
      protoTerm +
      serviceTerm;

    predLog = Math.max(1.2, Math.min(12.2, predLog));

    // Leverage-sensitive 95% CI (narrow) and 95% PI (wide, sigma_resid ≈ 0.3418 -> 1.96*0.3418 ≈ 0.67)
    const leverage = Math.min(0.28, (zFwd * zFwd + zDur * zDur + zPkts * zPkts) * 0.02);
    const ciHalf = 0.08 + leverage * 0.45;
    const piHalf = 0.67 + leverage * 0.55;

    const ciLowLog = Math.max(0, predLog - ciHalf);
    const ciHighLog = predLog + ciHalf;
    const piLowLog = Math.max(0, predLog - piHalf);
    const piHighLog = predLog + piHalf;

    const predBps = Math.expm1(predLog);
    const ciLowBps = Math.expm1(ciLowLog);
    const ciHighBps = Math.expm1(ciHighLog);
    const piLowBps = Math.expm1(piLowLog);
    const piHighBps = Math.expm1(piHighLog);

    const obsLog = Math.log1p(observedBps);
    const ratio = observedBps / Math.max(piHighBps, 1);
    const isAnomaly = obsLog > piHighLog;

    // Populate telemetry cards
    document.getElementById("out-pred-bps").textContent = formatBps(predBps);
    document.getElementById("out-pred-log").textContent = `log(1+y) = ${predLog.toFixed(3)}`;

    document.getElementById("out-ci-bps").textContent = `${formatBps(ciLowBps)} – ${formatBps(ciHighBps)}`;
    document.getElementById("out-ci-log").textContent = `log: [${ciLowLog.toFixed(2)}, ${ciHighLog.toFixed(2)}]`;

    document.getElementById("out-pi-bps").textContent = `${formatBps(piLowBps)} – ${formatBps(piHighBps)}`;
    document.getElementById("out-pi-log").textContent = `log: [${piLowLog.toFixed(2)}, ${piHighLog.toFixed(2)}]`;

    const ratioEl = document.getElementById("out-ratio");
    ratioEl.textContent = `${ratio.toFixed(2)}×`;
    ratioEl.style.color = isAnomaly ? "#fb7185" : "#34d399";
    document.getElementById("out-ratio-sub").textContent = isAnomaly
      ? "突破 95% PI 上界！建議啟動限流"
      : "≤ 1.00× 為正常預測容許區間";

    // Alert Banner
    const banner = document.getElementById("sim-alert-banner");
    const alertIcon = document.getElementById("sim-alert-icon");
    const alertTitle = document.getElementById("sim-alert-title");
    const alertDesc = document.getElementById("sim-alert-desc");

    banner.className = isAnomaly ? "alert-banner alert-danger" : "alert-banner alert-normal";
    alertIcon.textContent = isAnomaly ? "🚨" : "✅";
    alertTitle.textContent = isAnomaly
      ? "異常流量告警 — 實際吞吐量突破 95% 預測區間上界！"
      : "正常流量 — 實際觀測值落於 95% 預測區間內";
    alertDesc.textContent = isAnomaly
      ? `實測流量 (${observedBps.toLocaleString()} B/s) 為 95% PI 上界 (${formatBps(piHighBps)}) 的 ${ratio.toFixed(2)} 倍，建議即時通報 SIEM 資安系統並執行 Rate Limiting。`
      : `實測流量 (${observedBps.toLocaleString()} B/s) 符合該連線封包特徵之預期吞吐分佈，閘道器維持正常放行。`;

    // Update Visual Gauge (range: 0 to 13 in log1p space)
    const minScale = 0;
    const maxScale = 13.2;
    const toPct = (v) => Math.max(0, Math.min(100, ((v - minScale) / (maxScale - minScale)) * 100));

    document.getElementById("gauge-observed-log").textContent = `Observed log(1+y): ${obsLog.toFixed(2)}`;
    const piBand = document.getElementById("gauge-pi-band");
    piBand.style.left = `${toPct(piLowLog)}%`;
    piBand.style.width = `${Math.max(2, toPct(piHighLog) - toPct(piLowLog))}%`;

    const ciBand = document.getElementById("gauge-ci-band");
    ciBand.style.left = `${toPct(ciLowLog)}%`;
    ciBand.style.width = `${Math.max(1.5, toPct(ciHighLog) - toPct(ciLowLog))}%`;

    document.getElementById("gauge-mean-pin").style.left = `${toPct(predLog)}%`;

    const obsPin = document.getElementById("gauge-obs-pin");
    obsPin.style.left = `${toPct(obsLog)}%`;
    obsPin.classList.toggle("is-alert", isAnomaly);
  }

  function renderSimulatorPresets() {
    const container = document.getElementById("simulator-presets");
    container.innerHTML = "";
    RT_IOT_DATA.simulatorPresets.forEach((p, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-btn" + (idx === 0 ? " active" : "");
      btn.textContent = `${p.name} (${p.badge})`;
      btn.addEventListener("click", () => {
        container.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        simInputs.proto.value = p.proto;
        simInputs.service.value = p.service;
        simInputs.fwdPayload.value = p.fwdPayload;
        simInputs.duration.value = p.flowDuration;
        simInputs.pktsSec.value = p.fwdPktsPerSec;
        simInputs.bwdPayload.value = p.bwdPayload;
        simInputs.iat.value = p.flowIat;
        simInputs.observed.value = p.observedThroughput;
        updateSimulator();
      });
      container.appendChild(btn);
    });
  }

  Object.values(simInputs).forEach((el) => {
    el.addEventListener("input", () => {
      document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
      updateSimulator();
    });
    el.addEventListener("change", updateSimulator);
  });

  // --------------------------------------------------------------------------
  // 6. Tab 4: CRISP-DM 6 Stages, Distribution Charts & Dataset Explorer
  // --------------------------------------------------------------------------
  function renderCrispDmCards() {
    const grid = document.getElementById("crisp-dm-grid");
    grid.innerHTML = RT_IOT_DATA.crispDmStages
      .map(
        (stage) => `
      <article class="crisp-card">
        <div class="crisp-head">
          <div class="crisp-step" style="background:${stage.accent};">${stage.step}</div>
          <div>
            <div class="crisp-title">${stage.title}</div>
            <div class="crisp-sub">${stage.subtitle}</div>
          </div>
        </div>
        <p class="crisp-summary">${stage.summary}</p>
        <ul class="crisp-list">
          ${stage.bullets.map((b) => `<li>${b}</li>`).join("")}
        </ul>
      </article>`
      )
      .join("");
  }

  function initDistributionCharts() {
    if (typeof Chart === "undefined") return;
    if (!state.charts.distRaw) {
      const ctxRaw = document.getElementById("chart-dist-raw").getContext("2d");
      state.charts.distRaw = new Chart(ctxRaw, {
        type: "bar",
        data: {
          labels: RT_IOT_DATA.distributionBins.rawLabels,
          datasets: [
            {
              label: "連線樣本數 (Raw Bytes/s)",
              data: RT_IOT_DATA.distributionBins.rawCounts,
              backgroundColor: "rgba(251, 146, 60, 0.72)",
              borderColor: "#fb923c",
              borderWidth: 1,
              borderRadius: 6
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { title: { display: true, text: "payload_bytes_per_second (B/s)" }, grid: { display: false } },
            y: { title: { display: true, text: "樣本筆數" } }
          }
        }
      });
    }

    if (!state.charts.distLog) {
      const ctxLog = document.getElementById("chart-dist-log").getContext("2d");
      state.charts.distLog = new Chart(ctxLog, {
        type: "bar",
        data: {
          labels: RT_IOT_DATA.distributionBins.logLabels,
          datasets: [
            {
              label: "連線樣本數 (log1p)",
              data: RT_IOT_DATA.distributionBins.logCounts,
              backgroundColor: "rgba(52, 211, 153, 0.72)",
              borderColor: "#34d399",
              borderWidth: 1,
              borderRadius: 6
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { title: { display: true, text: "log(1 + payload_bytes_per_second)" }, grid: { display: false } },
            y: { title: { display: true, text: "樣本筆數" } }
          }
        }
      });
    }
  }

  function renderDatasetTable() {
    const attackFilter = document.getElementById("filter-attack").value;
    const protoFilter = document.getElementById("filter-proto").value;
    const tbody = document.getElementById("dataset-tbody");

    const filtered = RT_IOT_DATA.sampleRecords.filter((r) => {
      const matchAttack = attackFilter === "all" || r.attackType === attackFilter;
      const matchProto = protoFilter === "all" || r.proto === protoFilter;
      return matchAttack && matchProto;
    });

    tbody.innerHTML = filtered
      .map(
        (r) => `
      <tr>
        <td class="mono-text"><strong>${r.id}</strong></td>
        <td class="mono-text">${r.proto.toUpperCase()}</td>
        <td class="mono-text">${r.service}</td>
        <td><span class="badge ${r.status === "PI Alert" ? "badge-rose" : "badge-blue"}">${r.attackType}</span></td>
        <td class="mono-text">${r.flowDuration.toFixed(2)}</td>
        <td class="mono-text">${r.fwdPayload.toLocaleString()}</td>
        <td class="mono-text">${r.fwdPktsSec.toFixed(1)}</td>
        <td class="mono-text"><strong>${r.throughput.toLocaleString()}</strong></td>
        <td class="mono-text">${r.logY.toFixed(3)}</td>
        <td><span class="badge ${r.status === "PI Alert" ? "badge-rose" : "badge-green"}">${r.status === "PI Alert" ? "⚠️ 超出 95% PI" : "✅ 正常區間"}</span></td>
      </tr>`
      )
      .join("");
  }

  document.getElementById("filter-attack").addEventListener("change", renderDatasetTable);
  document.getElementById("filter-proto").addEventListener("change", renderDatasetTable);

  // --------------------------------------------------------------------------
  // 7. Tab 5: Kaggle Python Code Viewer, Copy & Download
  // --------------------------------------------------------------------------
  const codeBlock = document.getElementById("kaggle-code-block");
  codeBlock.textContent = RT_IOT_DATA.kaggleCode;

  document.getElementById("btn-copy-code").addEventListener("click", async () => {
    const btn = document.getElementById("btn-copy-code");
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(RT_IOT_DATA.kaggleCode);
      } else {
        const ta = document.createElement("textarea");
        ta.value = RT_IOT_DATA.kaggleCode;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
      }
      btn.textContent = "✅ 已複製程式碼！";
      setTimeout(() => {
        btn.textContent = "📋 複製完整程式碼";
      }, 2200);
    } catch {
      btn.textContent = "⚠️ 請手動選取複製";
    }
  });

  document.getElementById("btn-download-code").addEventListener("click", () => {
    const blob = new Blob([RT_IOT_DATA.kaggleCode], { type: "text/x-python;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "rt_iot2022_kaggle.py";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  });

  // --------------------------------------------------------------------------
  // Initial Render
  // --------------------------------------------------------------------------
  renderMethodPills();
  createComparisonCharts();
  createCiPiChart();
  renderModelComparisonTable();
  renderOlsTable();
  renderSimulatorPresets();
  updateSimulator();
  renderCrispDmCards();
  renderDatasetTable();
});
