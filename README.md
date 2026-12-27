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

## CRISP-DM 流程說明
1. **Business Understanding（商業與問題理解）**
   - **背景與痛點**：物聯網（IoT）裝置運算與頻寬資源有限，當遭受 DDoS、掃描攻擊或設備異常時，網路流量吞吐量會劇烈波動，導致閘道器壅塞或服務中斷。
   - **分析目標**：利用網路封包層級的特徵（如封包數、標頭大小、封包間隔時間等），建立線性回歸模型預測單次連線的 每秒酬載流量（payload_bytes_per_second）。
   - **商業價值**：協助網管人員進行頻寬容量規劃；當實際觀測流量大幅超出模型的 95% 預測區間（Prediction Interval） 時，即可作為即時異常流量的預警依據。
2. **Data Understanding（資料理解）**
   - **資料來源**：Kaggle / UCI RT-IoT2022，由 Zeek 網路監控工具與 Flowmeter 插件擷取真實 IoT 裝置（如 MQTT-Temp、ThingSpeak-LED、Wipro-Bulb）與模擬攻擊
     （如 DOS_SYN_Hping、ARP_poisioning、DDOS_Slowloris 等）之雙向流量。
   - **資料規模與型態**：包含超過 80 個數值型流量特徵（封包統計、酬載大小、TCP Flag 計數、時間間隔 IAT 等）與 3 個類別欄位（proto、service、Attack_type）。
   - **初步探索重點（EDA）**：高度右偏分佈（Right-Skewed）：網路流量指標常有極端大值，直接線性擬合會違反殘差常態性假設。
   - **高度多重共線性（Multicollinearity）**：例如封包總數、平均數、最大最小值之間高度相關，若不進行特徵選擇，回歸係數會不穩定。
3. **Data Preparation（資料前處理）**
   - **清理無效欄位與異常值**：移除多餘的索引欄（如 Unnamed: 0）、將無限值（inf / -inf）替換為 NaN 並清除或填補。
   - **排除資料洩漏（Data Leakage）**：避免將與目標變數有直接數學定義關聯或非預測情境下可得的欄位（如標籤 Attack_type）納入自變數 $X$。
   - **類別特徵編碼**：對通訊協定 proto 與服務 service 進行 One-Hot Encoding（設定 drop_first=True 避免虛擬變數陷阱）。
   - **目標變數轉換**：對 payload_bytes_per_second 取 $\log(1 + y)$（np.log1p），壓縮極端值並讓殘差分佈更接近常態。
   - **資料切分與標準化**：以 80% 訓練集、20% 測試集切分，並對數值特徵進行 StandardScaler 標準化（僅在訓練集 fit，再 transform 測試集，防止資訊洩漏）。
4. **Modeling（模型建立與特徵選擇）**
   - **特徵選擇（Feature Selection）**：採用兩階段策略，從 80+ 維度精簡至約 10～15 個關鍵特徵：
     **Filter 法（相關係數過濾）**：移除變異數為 0 的常數欄位，以及彼此相關係數大於 0.95 的高度共線特徵。
     **Embedded / Wrapper 法（LassoCV 或 RFE）**：透過 LassoCV（L1 正規化自動壓縮不重要特徵係數為 0）或 RFE（遞迴特徵消除）選出最具預測力的特徵子集。
   - **模型建立與比較**：
     **模型 A — 單純線性回歸（Simple Linear Regression）**：僅使用與目標變數相關性最高的單一特徵作為 Baseline。
     **模型 B — 多元線性回歸（Multiple Linear Regression, OLS）**：使用特徵選擇後的最佳特徵組合，並透過 statsmodels.OLS 估計係數、檢視 $p$-value 顯著性，
       以及計算精確的信賴區間與預測區間。
5. **Evaluation（模型評估）**
   - **定量評估指標**：同時比較訓練集與測試集的以下指標，確認無過擬合（Overfitting）：
     **$R^2$ 與 Adjusted $R^2$（調整後判定係數）**：衡量模型解釋變異的能力，Adjusted $R^2$ 會懲罰多餘特徵。
     **MAE（平均絕對誤差）、MSE（均方誤差） 與 RMSE（均方根誤差）**：衡量預測誤差幅度（需同時檢視 log 尺度與還原回原始尺度之誤差）。
   - **視覺化與區間解讀**：繪製預測圖並加上 **95% 信賴區間（CI）** 與 **95% 預測區間（PI）**：
      **信賴區間（Confidence Interval, CI）**：反映「平均預測值（回歸線本身）」的不確定性，範圍較窄。
      **預測區間（Prediction Interval, PI）**：反映「單一筆新流量資料」實際落點的範圍，因為包含了個別資料的隨機雜訊，範圍一定比 CI 寬。
6. **Deployment（部署與應用）**
   - **邊緣端即時監控**：線性回歸計算量極低（僅需特徵加權相加），非常適合部署於運算資源受限的 IoT 閘道器或邊緣伺服器（Edge Gateway）。
   - **異常流量告警機制**：即時接收 Zeek 擷取的連線特徵，計算預測流量與 95% 預測區間；若實際流量連續超出 PI 上界，自動通知 SIEM 資安系統或觸發限流（Rate Limiting）。
   - **模型監控與再訓練**：IoT 裝置新增或韌體更新可能造成資料漂移（Data Drift），建議設定每月排程監控測試集 RMSE，當誤差超過門檻時重新執行資料前處理與模型訓練。
