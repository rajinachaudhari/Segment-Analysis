# import pandas as pd
# import numpy as np

# pd.set_option("display.max_columns", 100)

# # -----------------------------------------------
# # LOAD DATA (your intermediate file)
# # -----------------------------------------------
# df = pd.read_parquet("clv_dataset.parquet")

# print("Loaded shape:", df.shape)

# # -----------------------------------------------
# # CLV CALCULATION
# # -----------------------------------------------
# # Use actual_spend (more meaningful than total_spend)
# df["CLV"] = df["actual_spend"] / (df["account_age_days"] + 1)
# # Optional: normalize CLV (monthly basis)
# df["CLV_monthly"] = np.where(
#     df["account_age_days"] > 0,
#     df["CLV"] / (df["account_age_days"] / 30),
#     0
# )

# # -----------------------------------------------
# # CLV SEGMENTATION (Quantile-based)
# # -----------------------------------------------
# # df["clv_segment"] = pd.qcut(
# #     df["CLV"],
# #     q=4,
# #     labels=["Low Value", "Mid Value", "High Value", "Premium"]
# # )
# q1 = df["CLV_monthly"].quantile(0.25)
# q2 = df["CLV_monthly"].quantile(0.50)
# q3 = df["CLV_monthly"].quantile(0.75)

# bins = [0, q1, q2, q3, df["CLV_monthly"].max()]
# labels = ["Low", "Mid", "High", "Premium"]

# df["clv_segment"] = pd.cut(df["CLV"], bins=bins, labels=labels)
# # -----------------------------------------------
# # BASIC VALIDATION
# # -----------------------------------------------
# print("\nCLV Summary:")
# print(df["CLV"].describe())

# print("\nSegment Distribution:")
# print(df["clv_segment"].value_counts())

# # -----------------------------------------------
# # SAVE OUTPUT
# # -----------------------------------------------
# df.to_parquet("data/clv_scored.parquet", index=False)
# # df.to_csv("data/clv_scored.csv", index=False)

# print("\nSaved: clv_scored.parquet / csv")


#NOTE:This clv is Accounting-style CLV (backward-looking) but our clustering algorithm is based on forward-looking features. 
# This mismatch can lead to weak correlations between CLV and cluster assignments, as they capture different aspects of customer behavior.
#  To improve alignment, we should consider using a forward-looking CLV model that incorporates predictive features used in clustering, such as transaction frequency, average transaction value, and recency.

import pandas as pd
import numpy as np

pd.set_option("display.max_columns", 100)

# -----------------------------------------------
# LOAD DATA
# -----------------------------------------------
df = pd.read_parquet("data/engineered_features_v2.parquet")

print("Loaded shape:", df.shape)
print("\nColumns in dataset:")
print(df.columns.tolist())
# -----------------------------------------------
# CLV CALCULATION (BEHAVIORAL VERSION)
# -----------------------------------------------

# Monthly spend proxy
df["estimated_monthly_spend"] = (
    df["txn_freq_per_month"] * df["avg_txn_value"]
)

# Engagement factor (recency decay)
df["engagement_score"] = 1 / (df["recency_days"] + 1)

# Final CLV (monthly behavioral CLV)
df["CLV_monthly"] = (
    df["estimated_monthly_spend"] * df["engagement_score"]
)

# Optional: log transform (handles skewness)
df["CLV_log"] = np.log1p(df["CLV_monthly"])

# -----------------------------------------------
# CLV SEGMENTATION 
# -----------------------------------------------
q1 = df["CLV_log"].quantile(0.25)
q2 = df["CLV_log"].quantile(0.50)
q3 = df["CLV_log"].quantile(0.75)

bins=np.linspace(df["CLV_log"].min(), df["CLV_log"].max(), 5)
labels = ["Low Value", "Mid Value", "High Value", "Premium"]

df["clv_segment"] = pd.cut(
    df["CLV_log"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

# -----------------------------------------------
# BASIC VALIDATION
# -----------------------------------------------

print("\nCLV Summary:")
print(df["CLV_monthly"].describe())

print("\nSegment Distribution:")
print(df["clv_segment"].value_counts())

# -----------------------------------------------
# SAVE OUTPUT
# -----------------------------------------------
df = df[[
    "user_id",
    "CLV_monthly",
    "CLV_log",
    "clv_segment"
]]
df.to_parquet("data/clv_scored.parquet", index=False)

print("\nSaved: clv_scored.parquet / csv")