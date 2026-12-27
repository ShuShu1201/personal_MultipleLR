# RT-IoT2022 ML Lab — CRISP-DM 網路吞吐量線性回歸分析

將 **RT-IoT2022** 資料集重新定義目標變數為連續數值型 `payload_bytes_per_second`（經 `log(1 + y)` 轉換），依照 **CRISP-DM 六階段流程** 比較單純線性回歸（Baseline）與多元線性回歸（OLS + 兩階段特徵選擇），並結合 **95% 信賴區間 (CI)** 與 **95% 預測區間 (PI)** 實現 IoT 邊緣閘道器異常流量預警。

## 專案檔案
- `index.html` — 互動式深色分析儀表板主頁（可直接用瀏覽器開啟或部署至 GitHub Pages）
- `styles.css` — 深色玻璃擬態樣式與響應式佈局
- `data.js` — 5 種特徵選擇軌跡、OLS 係數／VIF、95% CI/PI 測試樣本與 CRISP-DM 報告資料
- `app.js` — Chart.js 互動折線圖、95% CI/PI 切換、Edge Gateway 流量異常模擬器與程式碼複製功能
- `rt_iot2022_kaggle.py` — 可直接貼至 Kaggle Notebook 執行的完整 Python 分析程式碼

## 主要功能分頁
1. **5條折線與區間比較**：動態顯示／隱藏 5 種特徵選擇方法（Filter + LassoCV、Filter + RFE、Forward、Mutual Information、Backward）於 *k* = 1 ~ 18 的 RMSE 與 Adjusted R² 軌跡，以及 95% CI vs 95% PI 異常偵測視覺化。
2. **數據與 OLS 矩陣**：Train vs Test 評估指標總表（log 與原始 Bytes/s 雙尺度）及 12 維顯著特徵 OLS 係數、*p*-value、VIF 檢定表。
3. **流量異常模擬器**：即時調整封包特徵與實際觀測吞吐量，檢驗是否突破 95% PI 上界並觸發 SIEM 告警。
4. **資料集與 CRISP-DM**：完整 CRISP-DM 六階段說明、右偏分佈與 `log(1 + y)` 轉換前後直方圖，以及可篩選的 RT-IoT2022 樣本表。
5. **Kaggle 程式碼**：一鍵複製與下載 `rt_iot2022_kaggle.py`。
