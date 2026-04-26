import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

pd.options.display.max_columns = 100

# -----------------------------------------------
# LOAD DATA
# -----------------------------------------------
df = pd.read_parquet("data/cleaned_data.parquet")
df_feat = df.copy()

# -----------------------------------------------
# TIME FEATURES    "these are helpers and groupers"
# -----------------------------------------------
df_feat["month"] = df_feat["created_at"].dt.to_period("M")
df_feat["day"] = df_feat["created_at"].dt.date
df_feat["hour"] = df_feat["created_at"].dt.hour
latest_date = df_feat["created_at"].max()
df_feat["is_topup"] = (df_feat["txn_type"] == "TOPUP").astype(int)

# -----------------------------------------------
# GROUPING
# -----------------------------------------------
grp = df_feat.groupby("user_id")
grp_month = df_feat.groupby(["user_id", "month"])





user_behavior_yearly = grp.agg(
    total_txn_count=("txn_id", "count"),
    active_days=("day", "nunique"),
    total_spend=("amount", "sum"), 
    avg_txn_value=("amount", "mean"),
    max_txn_value=("amount", "max"),
    last_txn=("created_at", "max"),    #helper column for recency
    first_reg = ("registration_date","min"),  #helper column for account age
    unique_channels_used=("channel", "nunique"),
    unique_receivers=("receiver_user_id", "nunique"), 
    unique_merchants=("merchant_id", "nunique"),
    total_load=("amount", lambda x: x[df_feat.loc[x.index, "is_topup"] == 1].sum()),
    actual_spend=("amount", lambda x: x[df_feat.loc[x.index, "is_topup"] == 0].sum()),
    std_txn_value=("amount", "std"),
    max_txns_in_single_day=("day", lambda x: x.value_counts().max()),
    failed_txn_count=("status", lambda x: (x == "FAILED").sum()), 
    success_txn_count=("status", lambda x: (x == "SUCCESS").sum()),
    last_topup_date=("created_at", lambda x: x[df_feat.loc[x.index, "is_topup"] == 1].max())
)


user_behavior_yearly["recency_days"] = (latest_date - user_behavior_yearly["last_txn"]).dt.days
user_behavior_yearly["account_age_days"] = (latest_date - user_behavior_yearly["first_reg"]).dt.days   #optional feature
user_behavior_yearly["active_ratio"] = np.where( user_behavior_yearly["account_age_days"] > 0, 
                                                user_behavior_yearly["active_days"] / user_behavior_yearly["account_age_days"],
                                                  0
                                                )       #optional feature
user_behavior_yearly['receiver_diversity'] = user_behavior_yearly['unique_receivers'] / user_behavior_yearly['total_txn_count']
user_behavior_yearly["spend_to_load_ratio"] = np.where(user_behavior_yearly["total_load"] > 0,
                                                       user_behavior_yearly["actual_spend"] / user_behavior_yearly["total_load"],
                                                       0
                                                       )
user_behavior_yearly["balance_volatility_score"] = np.where(user_behavior_yearly["avg_txn_value"] > 0,
                                                            user_behavior_yearly["std_txn_value"] / user_behavior_yearly["avg_txn_value"],
                                                            0
                                                        )
user_behavior_yearly["txn_per_active_day"] = np.where(
    user_behavior_yearly["active_days"] > 0,
    user_behavior_yearly["total_txn_count"] / user_behavior_yearly["active_days"],
    0
)
user_behavior_yearly["failed_txn_ratio"] = user_behavior_yearly["failed_txn_count"] / user_behavior_yearly["total_txn_count"]
user_behavior_yearly["success_txn_ratio"] = user_behavior_yearly["success_txn_count"] / user_behavior_yearly["total_txn_count"]
user_behavior_yearly["days_since_last_topup"] = (
    latest_date - user_behavior_yearly["last_topup_date"]
).dt.days

# handle users with no topup
user_behavior_yearly["days_since_last_topup"] = user_behavior_yearly["days_since_last_topup"].fillna(-1)


# TRANSACTION TYPES RATIOS (cashout,topup,p2p,merchant pay)
txn_type_counts = df_feat.pivot_table(
    index="user_id",
    columns="txn_type",
    values="txn_id",
    aggfunc="count",
    fill_value=0
)

txn_type_ratio = txn_type_counts.div(txn_type_counts.sum(axis=1), axis=0)
txn_type_ratio = txn_type_ratio.add_prefix("txn_type_").add_suffix("_ratio")
user_behavior_yearly = user_behavior_yearly.merge(
    txn_type_ratio, 
    left_index=True, 
    right_index=True, 
    how="left"
)



#==================Monthlty features==================

# Calculate stats per user per month
user_behavior_monthly = grp_month.agg(
    txn_count=("txn_id", "count"),
    hour_dispersion=("hour", "std") # Standard deviation of the hour (0 = same hour every time)
)


user_behavior_monthly["txn_count_zscore"] = (
    user_behavior_monthly.groupby("user_id")["txn_count"]
    .transform(lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0)
)

#merging monthly features back to yearly
user_behavior_yearly["avg_monthly_txn_freq"] = user_behavior_monthly.groupby("user_id")["txn_count"].mean()
user_behavior_yearly["time_dispersion_index"] = user_behavior_monthly.groupby("user_id")["hour_dispersion"].mean()
user_behavior_yearly["max_monthly_spike_zscore"] = user_behavior_monthly.groupby("user_id")["txn_count_zscore"].max()
user_behavior_yearly["velocity_spike_index"] = np.where(
    user_behavior_yearly["avg_monthly_txn_freq"] > 0,
    user_behavior_yearly["max_txns_in_single_day"] / user_behavior_yearly["avg_monthly_txn_freq"],
    0
)


# right before CLEANUP & SCALING section
user_clv_df = user_behavior_yearly.copy()
user_clv_df.to_parquet("clv_dataset.parquet", index=False)


#============CLEANUP & SCALING==================

# List of helper/date columns to remove
drop_cols = ["last_txn", "first_reg", "last_topup_date"]
user_df = user_behavior_yearly.drop(columns=drop_cols)

# 1. Fill NaNs (important for the ratios and z-scores)
user_df = user_df.fillna(0)

# 2. Replace Inf (caused by divisions) with a high cap or 0
user_df = user_df.replace([np.inf, -np.inf], 0)

# 3. Log Transform skewed features
log_cols = [
    "total_spend", "avg_txn_value", "max_txn_value", 
    "total_load", "actual_spend", "total_txn_count",
    "avg_monthly_txn_freq", "recency_days", "account_age_days"
]

for col in log_cols:
    # Use log1p to handle 0 values safely
    user_df[col] = np.log1p(user_df[col])

# 4. Clip Ratios (prevents 1 or 2 extreme errors from ruining the scaling)
ratio_cols = [c for c in user_df.columns if "ratio" in c]
for col in ratio_cols:
    user_df[col] = user_df[col].clip(0, 1)

# Reset index to keep user_id safe
user_df = user_df.reset_index()

# Separate features from ID to do scaling
X = user_df.drop(columns=["user_id"])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Convert back to DataFrame
X_final = pd.DataFrame(X_scaled, columns=X.columns)
X_final["user_id"] = user_df["user_id"]      #merging user_id back

def validate_data(df):
    print(f"Shape: {df.shape}")
    print(f"Nulls found: {df.isnull().sum().sum()}")
    print(f"Infs found: {np.isinf(df.select_dtypes(include='number')).sum().sum()}")
    # Check if scaling worked (mean should be ~0, std should be ~1)
    print(f"Average Mean: {df.select_dtypes(include='number').mean().mean():.4f}")
    
validate_data(X_final)

# Downcast to float32 to save 50% memory
for col in X_final.select_dtypes(include="float64").columns:
    X_final[col] = X_final[col].astype("float32")

X_final.to_parquet("data/featured_dataset.parquet", index=False)

X_final.to_csv("featured_dataset.csv", index=False)
