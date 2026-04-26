import pandas as pd
import numpy as np

# -----------------------------
# 1. LOAD DATA
# -----------------------------
df = pd.read_parquet("data/final_dataset.parquet")

print(f"Loaded shape: {df.shape}")

# -----------------------------
# 2. BASIC PREPROCESSING
# -----------------------------
# Convert datetime columns
df["created_at"] = pd.to_datetime(df["created_at"])
df["registration_date"] = pd.to_datetime(df["registration_date"])
df["last_topup_at"] = pd.to_datetime(df["last_topup_at"])
df["last_transaction_at"] = pd.to_datetime(df["last_transaction_at"])

# Filter completed transactions
df["is_success"] = df["status"].str.lower().isin(["success", "completed"])
df["is_failed"] = df["status"].str.lower().isin(["failed", "reversed"])

# Extract time features
df["txn_month"] = df["created_at"].dt.to_period("M")
df["txn_date"] = df["created_at"].dt.date
df["txn_hour"] = df["created_at"].dt.hour

# -----------------------------
# 3. BASE AGGREGATION
# -----------------------------
grp = df.groupby("user_id")

# -----------------------------
# 4. FEATURE ENGINEERING
# -----------------------------

# 1. Transaction Frequency (per month)
txn_freq = (
    df[df["is_success"]]
    .groupby(["user_id", "txn_month"])
    .size()
    .groupby("user_id")
    .mean()
    .rename("txn_freq_per_month")
)

# 2. Average Transaction Value
avg_txn_value = (
    df[df["is_success"]]
    .groupby("user_id")["amount"]
    .mean()
    .rename("avg_txn_value")
)

# 3. Recency (days since last transaction)
reference_date = df["created_at"].max()

recency = (
    reference_date - grp["created_at"].max()
).dt.days.rename("recency_days")

# 4. Active Days Per Month
active_days = (
    df[df["is_success"]]
    .groupby(["user_id", "txn_month"])["txn_date"]
    .nunique()
    .groupby("user_id")
    .mean()
    .rename("active_days_per_month")
)

# 5. Feature Adoption Score
feature_adoption = (
    df.groupby("user_id")["txn_type"]
    .nunique()
    .rename("feature_adoption_score")
)

# 6. Spend-to-Load Ratio
spend = df[df["txn_type"].isin(["MERCHANT_PAY", "P2P_TRANSFER"])] \
    .groupby("user_id")["amount"].sum()

load = df[df["txn_type"] == "TOPUP"] \
    .groupby("user_id")["amount"].sum()

spend_to_load = (spend / load).replace([np.inf, -np.inf], 0).fillna(0)
spend_to_load.name = "spend_to_load_ratio"

# 7. Average Wallet Balance (last 3 months)
df["month"] = df["created_at"].dt.to_period("M")
last_3_months = df["month"].max() - 2

balance_3m = df[df["month"] >= last_3_months] \
    .groupby("user_id")["balance"] \
    .mean() \
    .rename("avg_balance_3m")

# 8. Top-up Frequency
topup_freq = (
    df[df["txn_type"] == "TOPUP"]
    .groupby(["user_id", "txn_month"])
    .size()
    .groupby("user_id")
    .mean()
    .rename("topup_freq_per_month")
)

# 9. New Payee Rate
df = df.sort_values(["user_id", "created_at"])

df["is_new_payee"] = (
    df.groupby("user_id")["receiver_user_id"]
    .transform(lambda x: ~x.duplicated())
)

new_payee_rate = (
    df[df["txn_type"] == "P2P_TRANSFER"]
    .groupby("user_id")["is_new_payee"]
    .mean()
    .rename("new_payee_rate")
)

# 10. Failed Transaction Rate
failed_rate = (
    grp["is_failed"].mean().rename("failed_txn_rate")
)

# 11. Transaction Time Spread
time_spread = (
    df.groupby("user_id")["txn_hour"]
    .std()
    .fillna(0)
    .rename("txn_time_std")
)

# 12. Monthly Spend Trend
monthly_spend = (
    df[df["is_success"]]
    .groupby(["user_id", "txn_month"])["amount"]
    .sum()
    .reset_index()
)

# keep last 3 months
monthly_spend = monthly_spend.sort_values(["user_id", "txn_month"])

def compute_trend(group):
    last3 = group.tail(3)["amount"].values
    if len(last3) < 3:
        return 0  # insufficient data
    
    if last3[-1] > last3[0]:
        return 1   # growing
    elif last3[-1] < last3[0]:
        return -1  # declining
    else:
        return 0   # stable

trend = (
    monthly_spend.groupby("user_id")
    .apply(compute_trend)
    .rename("monthly_spend_trend")
)

# -----------------------------
# 5. MERGE ALL FEATURES
# -----------------------------
features = pd.concat([
    txn_freq,
    avg_txn_value,
    recency,
    active_days,
    feature_adoption,
    spend_to_load,
    balance_3m,
    topup_freq,
    new_payee_rate,
    failed_rate,
    time_spread,
    trend
], axis=1)

# Fill missing values
features = features.fillna(0)

print("\nFinal feature shape:", features.shape)
print("\nFinal feature shape:", features.describe().T)



#keep user_id column at first position
features = features.reset_index()
cols = ["user_id"] + [c for c in features.columns if c != "user_id"]
features = features[cols]


# -----------------------------
# 6. SAVE OUTPUT
# -----------------------------
features.to_parquet("data/engineered_features_v2.parquet")
features.to_csv("engineered_features_v2.csv", index=False)

print("Saved: engineered_features_v2.parquet / csv")