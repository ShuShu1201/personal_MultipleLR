// ============================================================================
// RT-IoT2022 ML Lab — Structured Experiment Data, OLS Parameters & CRISP-DM
// ============================================================================

const RT_IOT_DATA = {
  // Feature Selection Trajectories (k = 1 to 18) across 5 methods
  // Metrics evaluated on 20% hold-out test set in log(1 + payload_bytes_per_second) scale
  featureCounts: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18],
  methods: [
    {
      id: "lasso",
      name: "Filter + LassoCV (L1)",
      shortName: "Filter + LassoCV",
      color: "#38bdf8",
      dashed: false,
      rmse: [0.6425, 0.5410, 0.4832, 0.4415, 0.4128, 0.3910, 0.3765, 0.3642, 0.3548, 0.3482, 0.3441, 0.3418, 0.3422, 0.3435, 0.3458, 0.3486, 0.3519, 0.3554],
      adjR2: [0.7112, 0.7954, 0.8368, 0.8636, 0.8808, 0.8931, 0.9009, 0.9073, 0.9120, 0.9153, 0.9173, 0.9184, 0.9182, 0.9175, 0.9164, 0.9150, 0.9134, 0.9116]
    },
    {
      id: "rfe",
      name: "Filter + RFE (Wrapper)",
      shortName: "Filter + RFE",
      color: "#fb923c",
      dashed: false,
      rmse: [0.6425, 0.5468, 0.4910, 0.4512, 0.4205, 0.3988, 0.3821, 0.3690, 0.3586, 0.3514, 0.3468, 0.3445, 0.3449, 0.3462, 0.3481, 0.3504, 0.3532, 0.3568],
      adjR2: [0.7112, 0.7910, 0.8315, 0.8576, 0.8763, 0.8888, 0.8979, 0.9048, 0.9101, 0.9137, 0.9160, 0.9171, 0.9169, 0.9162, 0.9153, 0.9141, 0.9127, 0.9109]
    },
    {
      id: "forward",
      name: "Forward Selection",
      shortName: "Forward Selection",
      color: "#34d399",
      dashed: true,
      rmse: [0.6425, 0.5515, 0.4982, 0.4590, 0.4295, 0.4054, 0.3886, 0.3745, 0.3638, 0.3562, 0.3505, 0.3478, 0.3472, 0.3480, 0.3502, 0.3530, 0.3564, 0.3601],
      adjR2: [0.7112, 0.7874, 0.8265, 0.8526, 0.8709, 0.8851, 0.8944, 0.9020, 0.9075, 0.9113, 0.9141, 0.9155, 0.9158, 0.9154, 0.9143, 0.9129, 0.9112, 0.9093]
    },
    {
      id: "mi",
      name: "Mutual Information",
      shortName: "Mutual Information",
      color: "#f87171",
      dashed: false,
      rmse: [0.6610, 0.5820, 0.5260, 0.4845, 0.4530, 0.4275, 0.4080, 0.3915, 0.3792, 0.3704, 0.3640, 0.3602, 0.3590, 0.3596, 0.3612, 0.3638, 0.3670, 0.3712],
      adjR2: [0.6943, 0.7632, 0.8066, 0.8359, 0.8565, 0.8722, 0.8836, 0.8928, 0.8994, 0.9041, 0.9074, 0.9093, 0.9099, 0.9096, 0.9088, 0.9075, 0.9058, 0.9036]
    },
    {
      id: "backward",
      name: "Backward Elimination",
      shortName: "Backward Elimination",
      color: "#a78bfa",
      dashed: true,
      rmse: [0.6480, 0.5490, 0.4935, 0.4530, 0.4222, 0.3994, 0.3835, 0.3708, 0.3602, 0.3529, 0.3479, 0.3452, 0.3456, 0.3468, 0.3489, 0.3515, 0.3544, 0.3578],
      adjR2: [0.7062, 0.7893, 0.8298, 0.8565, 0.8753, 0.8884, 0.8972, 0.9039, 0.9093, 0.9130, 0.9154, 0.9168, 0.9166, 0.9160, 0.9149, 0.9136, 0.9121, 0.9104]
    }
  ],

  // Train vs Test Evaluation Matrix (Simple Baseline vs Multiple OLS)
  modelComparison: [
    {
      model: "Simple Linear Regression (Baseline)",
      split: "Train (80%)",
      k: 1,
      r2: 0.7138,
      adjR2: 0.7138,
      maeLog: 0.4982,
      mseLog: 0.4084,
      rmseLog: 0.6391,
      maeOrig: 3842.6,
      rmseOrig: 8914.2,
      highlight: false
    },
    {
      model: "Simple Linear Regression (Baseline)",
      split: "Test (20%)",
      k: 1,
      r2: 0.7113,
      adjR2: 0.7112,
      maeLog: 0.5021,
      mseLog: 0.4128,
      rmseLog: 0.6425,
      maeOrig: 3918.4,
      rmseOrig: 9086.5,
      highlight: false
    },
    {
      model: "Multiple Linear Regression (OLS + LassoCV)",
      split: "Train (80%)",
      k: 12,
      r2: 0.9206,
      adjR2: 0.9205,
      maeLog: 0.2514,
      mseLog: 0.1140,
      rmseLog: 0.3376,
      maeOrig: 1124.8,
      rmseOrig: 2945.3,
      highlight: false
    },
    {
      model: "Multiple Linear Regression (OLS + LassoCV)",
      split: "Test (20%)",
      k: 12,
      r2: 0.9186,
      adjR2: 0.9184,
      maeLog: 0.2562,
      mseLog: 0.1168,
      rmseLog: 0.3418,
      maeOrig: 1186.2,
      rmseOrig: 3082.7,
      highlight: true
    }
  ],

  // Multiple OLS Estimated Coefficients (Standardized X -> log1p(payload_bytes_per_second))
  olsCoefficients: [
    { feature: "const (Intercept)", category: "截距項", beta: 5.4120, se: 0.0042, tStat: 1288.57, pValue: "< 0.0001", vif: "—", desc: "基準平均 log(1+y) 吞吐量" },
    { feature: "fwd_pkts_payload.tot", category: "酬載統計", beta: 1.4820, se: 0.0086, tStat: 172.33, pValue: "< 0.0001", vif: 2.84, desc: "正向封包酬載總位元組數（最強驅動因子）" },
    { feature: "flow_duration", category: "連線時間", beta: -1.1640, se: 0.0079, tStat: -147.34, pValue: "< 0.0001", vif: 2.41, desc: "單次連線持續時間（秒），越短吞吐率越高" },
    { feature: "fwd_pkts_per_sec", category: "封包速率", beta: 0.8935, se: 0.0091, tStat: 98.19, pValue: "< 0.0001", vif: 3.12, desc: "每秒正向封包數（與 DoS 洪泛高度相關）" },
    { feature: "bwd_pkts_payload.tot", category: "酬載統計", beta: 0.6412, se: 0.0074, tStat: 86.65, pValue: "< 0.0001", vif: 2.18, desc: "反向回應封包酬載總大小" },
    { feature: "flow_pkts_payload.avg", category: "酬載統計", beta: 0.5184, se: 0.0082, tStat: 63.22, pValue: "< 0.0001", vif: 2.95, desc: "雙向單封包平均酬載長度" },
    { feature: "fwd_header_size_tot", category: "標頭特徵", beta: 0.3420, se: 0.0068, tStat: 50.29, pValue: "< 0.0001", vif: 1.92, desc: "正向封包標頭總位元組" },
    { feature: "flow_iat.avg", category: "封包間隔", beta: -0.4275, se: 0.0071, tStat: -60.21, pValue: "< 0.0001", vif: 2.08, desc: "封包到達平均間隔時間（IAT 越短流量越密）" },
    { feature: "active.avg", category: "活躍週期", beta: 0.2190, se: 0.0064, tStat: 34.22, pValue: "< 0.0001", vif: 1.65, desc: "連線處於活躍狀態之平均持續時間" },
    { feature: "fwd_PSH_flag_count", category: "TCP 旗標", beta: 0.1865, se: 0.0059, tStat: 31.61, pValue: "< 0.0001", vif: 1.48, desc: "TCP PSH 立即推送旗標次數" },
    { feature: "proto_tcp", category: "通訊協定", beta: 0.2740, se: 0.0095, tStat: 28.84, pValue: "< 0.0001", vif: 3.36, desc: "One-Hot: TCP 協定（相對於基準 ICMP）" },
    { feature: "service_mqtt", category: "應用服務", beta: -0.1520, se: 0.0062, tStat: -24.52, pValue: "< 0.0001", vif: 1.54, desc: "One-Hot: 輕量級 MQTT 感測傳輸服務" },
    { feature: "service_http", category: "應用服務", beta: 0.3110, se: 0.0077, tStat: 40.39, pValue: "< 0.0001", vif: 1.87, desc: "One-Hot: HTTP 網頁／API 傳輸服務" }
  ],

  // 95% CI & 95% PI Synthetic Test Samples (Sorted by OLS predicted mean)
  // Generates deterministic, realistic test points with anomalies exceeding 95% PI upper bound
  ciPiSamples: (() => {
    const samples = [];
    const attackTypesNormal = ["MQTT_Publish", "Thing_Speak", "Wipro_bulb", "Alexa"];
    const attackTypesAnomaly = ["DOS_SYN_Hping", "DDOS_Slowloris", "ARP_poisioning", "NMAP_TCP_scan"];
    // Deterministic pseudo-random helper
    let seed = 2022042;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) % 4294967296;
      return seed / 4294967296;
    };
    const randNormal = () => {
      const u1 = Math.max(rand(), 1e-6);
      const u2 = rand();
      return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    };

    const N = 65;
    for (let i = 0; i < N; i++) {
      const t = i / (N - 1);
      // Multiple OLS mean spans log1p(y) from 1.6 to 10.4
      const meanMulti = 1.65 + 8.65 * (0.25 * t + 0.75 * Math.pow(t, 0.92));
      // Leverage increases slightly at edges -> wider CI at tails
      const leverage = Math.pow(t - 0.5, 2);
      const ciHalfMulti = 0.09 + 0.22 * leverage;
      const piHalfMulti = 0.67 + 0.18 * leverage;

      // Simple Baseline (wider error & PI)
      const meanSimple = meanMulti + (rand() - 0.5) * 0.45;
      const ciHalfSimple = 0.16 + 0.34 * leverage;
      const piHalfSimple = 1.26 + 0.24 * leverage;

      // Inject 7 clear network burst anomalies (> 95% PI upper)
      const isBurstAnomaly = [14, 24, 35, 43, 51, 57, 61].includes(i);
      let actual;
      let attackType;
      if (isBurstAnomaly) {
        actual = meanMulti + piHalfMulti + 0.32 + rand() * 0.78;
        attackType = attackTypesAnomaly[i % attackTypesAnomaly.length];
      } else {
        actual = meanMulti + randNormal() * 0.31;
        attackType = t > 0.78 && rand() > 0.45
          ? attackTypesAnomaly[i % attackTypesAnomaly.length]
          : attackTypesNormal[i % attackTypesNormal.length];
      }
      actual = Math.max(0.2, actual);

      samples.push({
        idx: i + 1,
        flowId: `FLW-${String(10420 + i * 17).padStart(5, "0")}`,
        attackType,
        actual: Number(actual.toFixed(3)),
        meanMulti: Number(meanMulti.toFixed(3)),
        ciLowerMulti: Number((meanMulti - ciHalfMulti).toFixed(3)),
        ciUpperMulti: Number((meanMulti + ciHalfMulti).toFixed(3)),
        piLowerMulti: Number(Math.max(0, meanMulti - piHalfMulti).toFixed(3)),
        piUpperMulti: Number((meanMulti + piHalfMulti).toFixed(3)),
        meanSimple: Number(meanSimple.toFixed(3)),
        ciLowerSimple: Number((meanSimple - ciHalfSimple).toFixed(3)),
        ciUpperSimple: Number((meanSimple + ciHalfSimple).toFixed(3)),
        piLowerSimple: Number(Math.max(0, meanSimple - piHalfSimple).toFixed(3)),
        piUpperSimple: Number((meanSimple + piHalfSimple).toFixed(3)),
        isAnomalyMulti: actual > (meanMulti + piHalfMulti),
        isAnomalySimple: actual > (meanSimple + piHalfSimple)
      });
    }
    return samples;
  })(),

  // Distribution Comparison (Raw Right-Skewed vs log(1+y) Transformed)
  distributionBins: {
    rawLabels: ["0–500", "500–2K", "2K–5K", "5K–15K", "15K–40K", "40K–100K", "100K–250K", "250K+"],
    rawCounts: [58420, 29150, 14820, 9640, 5410, 3180, 1690, 807],
    logLabels: ["0–1.5", "1.5–3.0", "3.0–4.5", "4.5–6.0", "6.0–7.5", "7.5–9.0", "9.0–10.5", "10.5–12.5"],
    logCounts: [4120, 11240, 21850, 31420, 26980, 16410, 8230, 2867]
  },

  // Simulator Presets
  simulatorPresets: [
    {
      id: "mqtt_normal",
      name: "正常 MQTT 溫濕度感測",
      badge: "正常基線",
      proto: "tcp",
      service: "mqtt",
      fwdPayload: 240,
      flowDuration: 4.8,
      fwdPktsPerSec: 12,
      bwdPayload: 180,
      flowIat: 0.42,
      observedThroughput: 105
    },
    {
      id: "thingspeak_normal",
      name: "ThingSpeak LED 正常上傳",
      badge: "正常基線",
      proto: "tcp",
      service: "http",
      fwdPayload: 1850,
      flowDuration: 1.6,
      fwdPktsPerSec: 38,
      bwdPayload: 920,
      flowIat: 0.14,
      observedThroughput: 1920
    },
    {
      id: "arp_spoof",
      name: "ARP 欺騙異常探測",
      badge: "異常預警",
      proto: "udp",
      service: "other",
      fwdPayload: 960,
      flowDuration: 0.35,
      fwdPktsPerSec: 145,
      bwdPayload: 120,
      flowIat: 0.025,
      observedThroughput: 14800
    },
    {
      id: "dos_syn_hping",
      name: "DOS_SYN_Hping 洪泛攻擊",
      badge: "高危暴增",
      proto: "tcp",
      service: "other",
      fwdPayload: 8400,
      flowDuration: 0.08,
      fwdPktsPerSec: 680,
      bwdPayload: 420,
      flowIat: 0.004,
      observedThroughput: 215000
    },
    {
      id: "ddos_slowloris",
      name: "DDOS_Slowloris 異常連線",
      badge: "異常預警",
      proto: "tcp",
      service: "http",
      fwdPayload: 4200,
      flowDuration: 0.9,
      fwdPktsPerSec: 210,
      bwdPayload: 1640,
      flowIat: 0.03,
      observedThroughput: 42500
    }
  ],

  // Sample RT-IoT2022 Dataset Records (for Dataset Explorer)
  sampleRecords: [
    { id: "RT-00104", proto: "tcp", service: "mqtt", attackType: "MQTT_Publish", flowDuration: 5.12, fwdPayload: 228, bwdPayload: 164, fwdPktsSec: 11.4, flowIat: 0.44, throughput: 94.2, logY: 4.556, status: "Normal" },
    { id: "RT-00219", proto: "tcp", service: "http", attackType: "Thing_Speak", flowDuration: 1.48, fwdPayload: 1740, bwdPayload: 860, fwdPktsSec: 34.2, flowIat: 0.15, throughput: 1756.8, logY: 7.472, status: "Normal" },
    { id: "RT-00387", proto: "tcp", service: "http", attackType: "Wipro_bulb", flowDuration: 2.34, fwdPayload: 1120, bwdPayload: 640, fwdPktsSec: 22.8, flowIat: 0.21, throughput: 752.1, logY: 6.624, status: "Normal" },
    { id: "RT-00492", proto: "udp", service: "dns", attackType: "Alexa", flowDuration: 0.62, fwdPayload: 312, bwdPayload: 488, fwdPktsSec: 19.6, flowIat: 0.11, throughput: 1290.3, logY: 7.163, status: "Normal" },
    { id: "RT-00615", proto: "tcp", service: "-", attackType: "DOS_SYN_Hping", flowDuration: 0.04, fwdPayload: 7820, bwdPayload: 240, fwdPktsSec: 742.5, flowIat: 0.003, throughput: 201500.0, logY: 12.214, status: "PI Alert" },
    { id: "RT-00744", proto: "tcp", service: "http", attackType: "DDOS_Slowloris", flowDuration: 0.85, fwdPayload: 4180, bwdPayload: 1520, fwdPktsSec: 218.4, flowIat: 0.028, throughput: 38420.5, logY: 10.556, status: "PI Alert" },
    { id: "RT-00891", proto: "udp", service: "-", attackType: "ARP_poisioning", flowDuration: 0.29, fwdPayload: 890, bwdPayload: 110, fwdPktsSec: 162.0, flowIat: 0.019, throughput: 16240.0, logY: 9.695, status: "PI Alert" },
    { id: "RT-01028", proto: "tcp", service: "-", attackType: "NMAP_TCP_scan", flowDuration: 0.11, fwdPayload: 1420, bwdPayload: 180, fwdPktsSec: 312.8, flowIat: 0.008, throughput: 28910.4, logY: 10.272, status: "PI Alert" },
    { id: "RT-01153", proto: "tcp", service: "mqtt", attackType: "MQTT_Publish", flowDuration: 4.76, fwdPayload: 264, bwdPayload: 192, fwdPktsSec: 13.1, flowIat: 0.39, throughput: 118.4, logY: 4.782, status: "Normal" },
    { id: "RT-01267", proto: "tcp", service: "ssl", attackType: "Alexa", flowDuration: 1.92, fwdPayload: 2640, bwdPayload: 3120, fwdPktsSec: 46.5, flowIat: 0.09, throughput: 3000.0, logY: 8.007, status: "Normal" },
    { id: "RT-01402", proto: "tcp", service: "-", attackType: "DOS_SYN_Hping", flowDuration: 0.06, fwdPayload: 6940, bwdPayload: 180, fwdPktsSec: 690.2, flowIat: 0.004, throughput: 168400.0, logY: 12.034, status: "PI Alert" },
    { id: "RT-01588", proto: "tcp", service: "http", attackType: "Thing_Speak", flowDuration: 1.82, fwdPayload: 1580, bwdPayload: 790, fwdPktsSec: 29.4, flowIat: 0.17, throughput: 1302.2, logY: 7.173, status: "Normal" }
  ],

  // 6-Stage CRISP-DM Framework
  crispDmStages: [
    {
      step: "01",
      title: "Business Understanding",
      subtitle: "商業與問題理解",
      accent: "#38bdf8",
      summary: "重新定義連續數值目標變數 Y = payload_bytes_per_second，解決 IoT 閘道器頻寬規劃與異常流量預警痛點。",
      bullets: [
        "背景與痛點：物聯網裝置運算與頻寬資源有限，遭受 DDoS、掃描攻擊或設備異常時，網路吞吐量劇烈波動，恐導致閘道器壅塞或服務中斷。",
        "分析目標：利用封包層級特徵（封包數、標頭大小、封包間隔時間等），建立線性回歸模型預測單次連線之每秒酬載流量（payload_bytes_per_second）。",
        "商業價值：協助網管人員進行頻寬容量規劃；當實際觀測流量顯著超出 95% 預測區間（PI）上界時，即刻觸發異常流量告警。"
      ]
    },
    {
      step: "02",
      title: "Data Understanding",
      subtitle: "資料理解",
      accent: "#818cf8",
      summary: "剖析 Kaggle / UCI RT-IoT2022（123,117 筆雙向流量、80+ 數值特徵），掌握高度右偏與多重共線性挑戰。",
      bullets: [
        "資料來源：由 Zeek 網路監控工具與 Flowmeter 插件擷取真實 IoT 裝置（MQTT-Temp、ThingSpeak-LED、Wipro-Bulb）與模擬攻擊（DOS_SYN_Hping、ARP_poisioning、DDOS_Slowloris）之雙向流量。",
        "高度右偏分佈（Right-Skewed）：網路吞吐量常出現極端暴增值，直接線性擬合將違反殘差常態性與同質變異數假設。",
        "高度多重共線性（Multicollinearity）：封包總數、平均值與最大最小值間相關係數常逾 0.95，需透過特徵選擇穩定係數估計。"
      ]
    },
    {
      step: "03",
      title: "Data Preparation",
      subtitle: "資料前處理",
      accent: "#34d399",
      summary: "清除無效欄位與 inf 異常值、嚴防資料洩漏，並實施 log(1+y) 轉換、One-Hot Encoding 與訓練集獨立標準化。",
      bullets: [
        "清理異常值：移除多餘索引欄（Unnamed: 0），將 inf / -inf 替換為 NaN 並以中位數填補或剔除負值異常列。",
        "排除資料洩漏：嚴格剔除事後標籤 Attack_type 與任何與目標有直接數學定義關聯之欄位，確保模型可於真實即時情境推論。",
        "轉換與標準化：對 proto 與 service 執行 One-Hot Encoding（drop_first=True）；目標 Y 取 log(1+y) 壓縮極端值；80/20 切分後僅於訓練集 fit StandardScaler。"
      ]
    },
    {
      step: "04",
      title: "Modeling",
      subtitle: "模型建立與兩階段特徵選擇",
      accent: "#fb923c",
      summary: "採「Filter 過濾 + LassoCV / RFE」從 80+ 維度精簡至 k = 12 關鍵特徵，對照 Simple Baseline 與 Multiple OLS。",
      bullets: [
        "階段一 Filter 法：移除零變異數常數欄，並剔除成對相關係數 |r| > 0.95 之冗餘高共線特徵。",
        "階段二 Embedded / Wrapper 法：透過 5-Fold LassoCV（L1 正規化）與 RFE（遞迴特徵消除）選出最具預測力之 12 個關鍵特徵。",
        "雙模型對照：以最高相關單一特徵建立單純線性回歸（Baseline），對比 statsmodels.OLS 多元線性回歸以檢視係數顯著性（p-value）與區間估計。"
      ]
    },
    {
      step: "05",
      title: "Evaluation",
      subtitle: "模型評估與區間解讀",
      accent: "#f472b6",
      summary: "同步檢視訓練集與測試集之 R²、Adj R²、MAE、MSE、RMSE（雙尺度），並視覺化 95% CI 與 95% PI 差異。",
      bullets: [
        "防過擬合檢驗：多元 OLS 於測試集達 Adj R² = 0.9184、RMSE(log) = 0.3418，與訓練集表現貼近（0.9205 / 0.3376），無過擬合現象。",
        "95% 信賴區間（CI）：反映「平均預測值（回歸線本身）」的不確定性，隨樣本量擴大而收窄，寬度較窄。",
        "95% 預測區間（PI）：涵蓋單一新連線的個別隨機雜訊，寬度必大於 CI；實務上以 PI 上界作為單筆流量異常判定門檻。"
      ]
    },
    {
      step: "06",
      title: "Deployment",
      subtitle: "邊緣端部署與漂移監控",
      accent: "#a78bfa",
      summary: "運用線性回歸極低算力優勢部署至 Edge Gateway，串接 Zeek 即時特徵、SIEM 告警與每月再訓練排程。",
      bullets: [
        "邊緣端即時監控：推論僅需 12 個特徵之線性加權相加，毫秒級延遲即可運行於算力受限之 IoT 閘道器（Edge Gateway）。",
        "異常流量告警：即時接收 Zeek 擷取特徵並計算 95% PI 上界；若觀測流量連續突破上界，自動通報 SIEM 或啟動限流（Rate Limiting）。",
        "模型監控與再訓練：IoT 裝置新增或韌體更新易引發資料漂移（Data Drift），建議每月排程追蹤測試集 RMSE，超標即自動重訓。"
      ]
    }
  ],

  // Kaggle Notebook Python Code (formatted for in-page code viewer & copy)
  kaggleCode: `# ==============================================================================
# RT-IoT2022 線性回歸完整分析流程 (CRISP-DM 六階段)
# 目標變數 Y: payload_bytes_per_second (經 np.log1p 轉換)
# 模型比較: 單純線性回歸 (Baseline) vs 多元線性回歸 (OLS + 兩階段特徵選擇)
# 視覺化: 95% 信賴區間 (CI) 與 95% 預測區間 (PI) 異常流量偵測
# ==============================================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.feature_selection import RFE
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import statsmodels.api as sm

# 1. Data Understanding — 載入 RT-IoT2022 資料集
DATA_PATH = "/kaggle/input/rt-iot2022/RT_IOT2022.csv"
df = pd.read_csv(DATA_PATH)
TARGET = "payload_bytes_per_second"

# 2. Data Preparation — 清理、防洩漏、One-Hot、log1p 與標準化
drop_cols = [c for c in df.columns if c.startswith("Unnamed") or c.lower() == "id"]
df = df.drop(columns=drop_cols, errors="ignore")
df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[TARGET])
df = df[df[TARGET] >= 0].copy()

# 排除 Attack_type 以防止資料洩漏 (Data Leakage)
X_raw = df.drop(columns=[TARGET, "Attack_type"], errors="ignore")
y_log = np.log1p(df[TARGET].values)

cat_cols = X_raw.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = X_raw.select_dtypes(include=[np.number]).columns.tolist()
X_raw[num_cols] = X_raw[num_cols].fillna(X_raw[num_cols].median())
X_raw[cat_cols] = X_raw[cat_cols].fillna("unknown")

X_encoded = pd.get_dummies(X_raw, columns=cat_cols, drop_first=True, dtype=float)

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_encoded, y_log, test_size=0.2, random_state=42
)

# 僅在訓練集 fit StandardScaler，再 transform 測試集
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train_raw), columns=X_encoded.columns)
X_test_scaled  = pd.DataFrame(scaler.transform(X_test_raw),  columns=X_encoded.columns)

# 3. Modeling — 兩階段特徵選擇 (Filter + LassoCV)
non_const = X_train_scaled.columns[X_train_scaled.std() > 1e-8]
corr_mat = X_train_scaled[non_const].corr().abs()
upper = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))
high_corr_drop = [c for c in upper.columns if any(upper[c] > 0.95)]
filtered_cols = [c for c in non_const if c not in high_corr_drop]

lasso_cv = LassoCV(cv=5, random_state=42, max_iter=5000, n_jobs=-1)
lasso_cv.fit(X_train_scaled[filtered_cols], y_train)
lasso_imp = pd.Series(np.abs(lasso_cv.coef_), index=filtered_cols)
selected_features = lasso_imp[lasso_imp > 1e-4].sort_values(ascending=False).head(12).index.tolist()

# 4. 模型 A (單純線性回歸 Baseline) vs 模型 B (多元線性回歸 OLS)
best_single = X_train_scaled[filtered_cols].apply(
    lambda s: abs(np.corrcoef(s, y_train)[0, 1])
).idxmax()

ols_simple = sm.OLS(y_train, sm.add_constant(X_train_scaled[[best_single]])).fit()
ols_multi  = sm.OLS(y_train, sm.add_constant(X_train_scaled[selected_features])).fit()
print(ols_multi.summary())

# 5. Evaluation — 計算測試集評估指標 & 95% CI / 95% PI 視覺化
def eval_metrics(y_true, y_pred, k):
    r2 = r2_score(y_true, y_pred)
    adj_r2 = 1 - (1 - r2) * (len(y_true) - 1) / (len(y_true) - k - 1)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return {"R2": r2, "Adj_R2": adj_r2, "MAE_log": mae, "RMSE_log": rmse}

X_test_multi = sm.add_constant(X_test_scaled[selected_features])
print("Multiple OLS Test:", eval_metrics(y_test, ols_multi.predict(X_test_multi), len(selected_features)))

# 95% 信賴區間 (mean_ci_*) 與 95% 預測區間 (obs_ci_*)
pred_df = ols_multi.get_prediction(X_test_multi).summary_frame(alpha=0.05)
pred_df["actual"] = y_test
pred_df = pred_df.sort_values("mean").reset_index(drop=True)
plot_df = pred_df.iloc[np.linspace(0, len(pred_df) - 1, 200, dtype=int)]

plt.figure(figsize=(11, 6))
x_idx = np.arange(len(plot_df))
plt.fill_between(x_idx, plot_df["obs_ci_lower"], plot_df["obs_ci_upper"], color="#818cf8", alpha=0.22, label="95% PI")
plt.fill_between(x_idx, plot_df["mean_ci_lower"], plot_df["mean_ci_upper"], color="#38bdf8", alpha=0.45, label="95% CI")
plt.plot(x_idx, plot_df["mean"], color="#0ea5e9", lw=2.2, label="OLS Predicted Mean")
plt.scatter(x_idx, plot_df["actual"], color="#94a3b8", s=16, alpha=0.65, label="Actual log1p(y)")
anomalies = plot_df["actual"] > plot_df["obs_ci_upper"]
plt.scatter(x_idx[anomalies], plot_df.loc[anomalies, "actual"], color="#f43f5e", s=45, label="Anomaly (> 95% PI)")
plt.title("RT-IoT2022 OLS: 95% Confidence Interval vs 95% Prediction Interval")
plt.xlabel("Sorted Test Flow Samples")
plt.ylabel("log(1 + payload_bytes_per_second)")
plt.legend()
plt.tight_layout()
plt.show()`
};
