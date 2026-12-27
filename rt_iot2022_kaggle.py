# ==============================================================================
# RT-IoT2022 線性回歸完整分析流程 (CRISP-DM 六階段)
# 目標變數 Y: payload_bytes_per_second (經 np.log1p 轉換)
# 模型比較: 單純線性回歸 (Baseline) vs 多元線性回歸 (OLS + 兩階段特徵選擇)
# 視覺化: 95% 信賴區間 (CI) 與 95% 預測區間 (PI) 異常流量偵測
# 可直接貼至 Kaggle Notebook 執行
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

# 設定繪圖風格
plt.rcParams["figure.dpi"] = 120
sns.set_theme(style="darkgrid")

# ------------------------------------------------------------------------------
# 1. Data Understanding (資料載入與探索)
# ------------------------------------------------------------------------------
# Kaggle 常見路徑，請依實際掛載路徑微調
DATA_PATH = "/kaggle/input/rt-iot2022/RT_IOT2022.csv"
df = pd.read_csv(DATA_PATH)
print(f"原始資料維度: {df.shape}")
print("前 5 筆資料:\n", df.head())

TARGET = "payload_bytes_per_second"
assert TARGET in df.columns, f"找不到目標欄位 {TARGET}"

# ------------------------------------------------------------------------------
# 2. Data Preparation (資料前處理)
# ------------------------------------------------------------------------------
# 2.1 移除無效索引欄與異常 inf 值
drop_cols = [c for c in df.columns if c.startswith("Unnamed") or c.lower() == "id"]
df = df.drop(columns=drop_cols, errors="ignore")
df = df.replace([np.inf, -np.inf], np.nan)

# 移除目標變數缺失或為負值的異常列
df = df.dropna(subset=[TARGET])
df = df[df[TARGET] >= 0].copy()

# 2.2 排除資料洩漏欄位 (Attack_type 為事後分類標籤，不應作為預測特徵)
leakage_cols = ["Attack_type"]
# 若有其他直接由 payload_bytes_per_second 衍生之欄位也可於此排除
X_raw = df.drop(columns=[TARGET] + [c for c in leakage_cols if c in df.columns])
y_raw = df[TARGET].values

# 2.3 目標變數對數轉換 log(1 + y) 以改善高度右偏分佈
y_log = np.log1p(y_raw)

# 2.4 數值缺值以中位數填補，類別欄位 One-Hot Encoding (drop_first=True)
cat_cols = X_raw.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = X_raw.select_dtypes(include=[np.number]).columns.tolist()

for col in num_cols:
    if X_raw[col].isna().any():
        X_raw[col] = X_raw[col].fillna(X_raw[col].median())

for col in cat_cols:
    X_raw[col] = X_raw[col].fillna("unknown")

X_encoded = pd.get_dummies(X_raw, columns=cat_cols, drop_first=True, dtype=float)
print(f"編碼後特徵維度: {X_encoded.shape}")

# 2.5 切分訓練集 (80%) 與測試集 (20%)
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_encoded, y_log, test_size=0.2, random_state=42
)

# 2.6 標準化 (僅在訓練集 fit，避免資料洩漏)
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train_raw),
    columns=X_encoded.columns,
    index=X_train_raw.index,
)
X_test_scaled = pd.DataFrame(
    scaler.transform(X_test_raw),
    columns=X_encoded.columns,
    index=X_test_raw.index,
)

# ------------------------------------------------------------------------------
# 3. Modeling — 兩階段特徵選擇 (Filter + Embedded LassoCV / Wrapper RFE)
# ------------------------------------------------------------------------------
# 階段一：Filter 法 — 移除零變異數常數欄位 & 高度共線特徵 (|r| > 0.95)
non_const_cols = X_train_scaled.columns[X_train_scaled.std() > 1e-8]
X_train_f1 = X_train_scaled[non_const_cols]

corr_matrix = X_train_f1.corr().abs()
upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
high_corr_drop = [col for col in upper_tri.columns if any(upper_tri[col] > 0.95)]

filtered_cols = [c for c in non_const_cols if c not in high_corr_drop]
print(f"階段一 Filter 後剩餘特徵數: {len(filtered_cols)} (移除 {len(high_corr_drop)} 個高共線欄位)")

# 階段二：LassoCV (L1 正規化) 搭配 RFE 精選前 12 個關鍵特徵
lasso_cv = LassoCV(cv=5, random_state=42, max_iter=5000, n_jobs=-1)
lasso_cv.fit(X_train_scaled[filtered_cols], y_train)

lasso_coef = pd.Series(np.abs(lasso_cv.coef_), index=filtered_cols)
selected_features = lasso_coef[lasso_coef > 1e-4].sort_values(ascending=False).head(12).index.tolist()
print(f"階段二 LassoCV 精選 {len(selected_features)} 個特徵:\n", selected_features)

# 同時示範 RFE 作為對照
rfe = RFE(estimator=LinearRegression(), n_features_to_select=min(12, len(filtered_cols)))
rfe.fit(X_train_scaled[filtered_cols], y_train)
rfe_features = [f for f, keep in zip(filtered_cols, rfe.support_) if keep]
print(f"RFE 精選特徵 (對照):\n", rfe_features)

# ------------------------------------------------------------------------------
# 4. 建立並比較 模型 A (單純線性回歸) vs 模型 B (多元線性回歸 OLS)
# ------------------------------------------------------------------------------
def evaluate_regression(y_true_log, y_pred_log, n_features, label=""):
    n = len(y_true_log)
    r2 = r2_score(y_true_log, y_pred_log)
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - n_features - 1)
    mae_log = mean_absolute_error(y_true_log, y_pred_log)
    mse_log = mean_squared_error(y_true_log, y_pred_log)
    rmse_log = np.sqrt(mse_log)

    # 還原回原始尺度 (Bytes/s)，避免極端溢位加上安全上限
    y_true_orig = np.expm1(y_true_log)
    y_pred_orig = np.expm1(np.clip(y_pred_log, a_min=0, a_max=20))
    mae_orig = mean_absolute_error(y_true_orig, y_pred_orig)
    rmse_orig = np.sqrt(mean_squared_error(y_true_orig, y_pred_orig))

    return {
        "Model": label,
        "R2": round(r2, 4),
        "Adj_R2": round(adj_r2, 4),
        "MAE_log": round(mae_log, 4),
        "MSE_log": round(mse_log, 4),
        "RMSE_log": round(rmse_log, 4),
        "MAE_orig (B/s)": round(mae_orig, 2),
        "RMSE_orig (B/s)": round(rmse_orig, 2),
    }

# 模型 A: 單純線性回歸 (選與 y 相關係數最高之單一特徵)
corrs_with_y = X_train_scaled[filtered_cols].apply(lambda col: np.corrcoef(col, y_train)[0, 1]).abs()
best_single_feat = corrs_with_y.idxmax()
print(f"\n單純線性回歸最佳單一特徵: {best_single_feat} (|r| = {corrs_with_y[best_single_feat]:.4f})")

X_train_simple = sm.add_constant(X_train_scaled[[best_single_feat]])
X_test_simple = sm.add_constant(X_test_scaled[[best_single_feat]])
ols_simple = sm.OLS(y_train, X_train_simple).fit()

# 模型 B: 多元線性回歸 (OLS)
X_train_multi = sm.add_constant(X_train_scaled[selected_features])
X_test_multi = sm.add_constant(X_test_scaled[selected_features])
ols_multi = sm.OLS(y_train, X_train_multi).fit()
print("\n=== 多元線性回歸 OLS 摘要 ===")
print(ols_multi.summary())

# ------------------------------------------------------------------------------
# 5. Evaluation (評估指標比較與 95% CI / 95% PI 視覺化)
# ------------------------------------------------------------------------------
results = pd.DataFrame([
    evaluate_regression(y_train, ols_simple.predict(X_train_simple), 1, "Simple LR (Train)"),
    evaluate_regression(y_test,  ols_simple.predict(X_test_simple),  1, "Simple LR (Test)"),
    evaluate_regression(y_train, ols_multi.predict(X_train_multi), len(selected_features), "Multiple OLS (Train)"),
    evaluate_regression(y_test,  ols_multi.predict(X_test_multi),  len(selected_features), "Multiple OLS (Test)"),
])
print("\n=== 模型評估總表 ===")
print(results.to_string(index=False))

# 計算測試集 95% 信賴區間 (CI) 與 95% 預測區間 (PI)
pred_summary = ols_multi.get_prediction(X_test_multi).summary_frame(alpha=0.05)
pred_summary["actual"] = y_test
pred_summary = pred_summary.sort_values("mean").reset_index(drop=True)

# 為了視覺化清晰，等距抽樣 200 筆排序後的測試樣本繪圖
sample_idx = np.linspace(0, len(pred_summary) - 1, 200, dtype=int)
plot_df = pred_summary.iloc[sample_idx]

anomalies = plot_df[plot_df["actual"] > plot_df["obs_ci_upper"]]
print(f"\n抽樣測試集中超出 95% 預測區間上界之異常流量筆數: {len(anomalies)} / {len(plot_df)}")

plt.figure(figsize=(11, 6))
x_axis = np.arange(len(plot_df))

# 繪製 95% 預測區間 (PI - 較寬) 與 95% 信賴區間 (CI - 較窄)
plt.fill_between(
    x_axis, plot_df["obs_ci_lower"], plot_df["obs_ci_upper"],
    color="#818cf8", alpha=0.22, label="95% Prediction Interval (PI)"
)
plt.fill_between(
    x_axis, plot_df["mean_ci_lower"], plot_df["mean_ci_upper"],
    color="#38bdf8", alpha=0.45, label="95% Confidence Interval (CI)"
)
plt.plot(x_axis, plot_df["mean"], color="#0ea5e9", linewidth=2.2, label="OLS Regression Mean")
plt.scatter(x_axis, plot_df["actual"], color="#94a3b8", s=16, alpha=0.65, label="Actual log1p(y)")
plt.scatter(
    anomalies.index.map(lambda idx: np.where(plot_df.index == idx)[0][0]),
    anomalies["actual"],
    color="#f43f5e", s=45, zorder=5, label="Anomaly (> 95% PI Upper)"
)

plt.title("RT-IoT2022 Multiple Linear Regression: 95% CI vs 95% PI", fontsize=13, fontweight="bold")
plt.xlabel("Sorted Test Flow Samples")
plt.ylabel("log(1 + payload_bytes_per_second)")
plt.legend(loc="upper left")
plt.tight_layout()
plt.show()
