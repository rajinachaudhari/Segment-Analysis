# # ============================================================
# # SEGMENT PROFILING (HDBSCAN + GMM REFINED) — FIXED
# # ============================================================

# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# import os

# pd.set_option("display.max_columns", 100)

# # ============================================================
# # LOAD DATA (IMPORTANT FIX)
# # ============================================================

# df = pd.read_parquet("data/hdbscan_gmm_final_results.parquet")

# print("Loaded shape:", df.shape)

# # DEBUG: check columns
# print("\nColumns in dataset:")
# print(df.columns.tolist())

# # ============================================================
# # OPTIONAL: LOAD CLV
# # ============================================================

# try:
#     clv_df = pd.read_parquet("data/clv_scored.parquet")
#     df = df.merge(
#         clv_df[["user_id", "CLV_monthly", "clv_segment"]],
#         on="user_id",
#         how="left"
#     )
# except:
#     print("CLV file not found, skipping...")

# # ============================================================
# # SAFE FEATURE DETECTION (AUTO FIX)
# # ============================================================

# EXPECTED_FEATURES = [
#     "txn_freq_per_month",
#     "avg_txn_value",
#     "recency_days",
#     "active_days_per_month",
#     "avg_balance_3m",
#     "topup_freq_per_month",
#     "failed_txn_rate",
#     "spend_to_load_ratio"
# ]

# # Handle _x / _y issue automatically
# fixed_features = []

# for col in EXPECTED_FEATURES:
#     if col in df.columns:
#         fixed_features.append(col)
#     elif f"{col}_x" in df.columns:
#         df[col] = df[f"{col}_x"]
#         fixed_features.append(col)
#     elif f"{col}_y" in df.columns:
#         df[col] = df[f"{col}_y"]
#         fixed_features.append(col)

# print("\nFinal Features Used:", fixed_features)

# # ============================================================
# # OUTPUT DIR
# # ============================================================

# OUTPUT_DIR = "visuals/final_segments"
# os.makedirs(OUTPUT_DIR, exist_ok=True)

# # ============================================================
# # RAW CLUSTER PROFILE VISUALS
# # ============================================================

# raw_profile = df.groupby("refined_cluster")[fixed_features].mean()
# raw_profile["user_count"] = df["refined_cluster"].value_counts()

# raw_profile_reset = raw_profile[fixed_features].reset_index().melt(
#     id_vars="refined_cluster",
#     var_name="feature",
#     value_name="mean_value"
# )

# plt.figure(figsize=(max(14, len(fixed_features) * 1.4), 7))
# sns.barplot(
#     data=raw_profile_reset,
#     x="refined_cluster",
#     y="mean_value",
#     hue="feature"
# )
# plt.title("Mean Feature Values by Cluster")
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.savefig(f"{OUTPUT_DIR}/01_cluster_feature_means_bar.png")
# plt.show()

# table_values = raw_profile[fixed_features].round(2)
# fig_height = max(2.5, 0.5 * len(table_values) + 1)
# fig_width = max(12, 1.2 * len(fixed_features) + 4)

# fig, ax = plt.subplots(figsize=(fig_width, fig_height))
# ax.axis("off")
# table = ax.table(
#     cellText=table_values.values,
#     rowLabels=table_values.index.astype(str),
#     colLabels=table_values.columns,
#     cellLoc="center",
#     loc="center"
# )
# table.auto_set_font_size(False)
# table.set_fontsize(9)
# table.scale(1, 1.4)
# plt.title("Cluster Feature Mean Table", pad=20)
# plt.tight_layout()
# plt.savefig(f"{OUTPUT_DIR}/02_cluster_feature_table.png", bbox_inches="tight")
# plt.show()

# overall_feature_means = df[fixed_features].mean()
# relative_profile = raw_profile[fixed_features].subtract(overall_feature_means, axis="columns")

# relative_sign = relative_profile.applymap(
#     lambda value: 1 if value > 0 else (-1 if value < 0 else 0)
# )

# relative_labels = relative_sign.replace({
#     -1: "Below Avg",
#     0: "Avg",
#     1: "Above Avg"
# })

# fig_height = max(2.5, 0.5 * len(relative_labels) + 1)
# fig_width = max(12, 1.2 * len(fixed_features) + 4)

# fig, ax = plt.subplots(figsize=(fig_width, fig_height))
# ax.axis("off")
# table = ax.table(
#     cellText=relative_labels.values,
#     rowLabels=relative_labels.index.astype(str),
#     colLabels=relative_labels.columns,
#     cellLoc="center",
#     loc="center"
# )
# table.auto_set_font_size(False)
# table.set_fontsize(9)
# table.scale(1, 1.4)
# plt.title("Cluster Feature Position vs Overall Average", pad=20)
# plt.tight_layout()
# plt.savefig(f"{OUTPUT_DIR}/03_cluster_feature_relative_table.png", bbox_inches="tight")
# plt.show()

# # ============================================================
# # CREATE FINAL SEGMENT
# # ============================================================

# df["segment_name"] = df["refined_cluster"].astype(str)
# df.loc[df["cluster_id"] == -1, "segment_name"] = "Noise"

# segment_map = {
#     "-1": "Noise/Irregular Users",
#     "0": "Low Activity Users",
#     "1": "Low Value Users",
#     "2": "Risky Users",
#     "3": "Potential Churn Users",

#     "4_0": "Spending-Focused Users",
#     "4_1": "Power Users",
#     "4_2": "Stable High Value Users",
#     "4_3": "Active Users",
#     "4_4": "High Balance Elite"
# }

# df["segment_name"] = df["segment_name"].replace(segment_map)

# # ============================================================
# # SEGMENT DISTRIBUTION
# # ============================================================

# print("\nSegment Distribution:")
# print(df["segment_name"].value_counts())

# plt.figure(figsize=(10,6))
# df["segment_name"].value_counts().plot(kind="bar")
# plt.title("Segment Distribution")
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.savefig(f"{OUTPUT_DIR}/01_segment_distribution.png")
# plt.show()

# # ============================================================
# # SEGMENT PROFILE
# # ============================================================

# profile = df.groupby("segment_name")[fixed_features].mean()
# profile["user_count"] = df["segment_name"].value_counts()

# print("\nSegment Profile:")
# print(profile)

# # ============================================================
# # SEGMENT BAR CHART (DBSCAN-STYLE)
# # ============================================================

# segment_bar_chart = profile[fixed_features].copy()

# plt.figure(figsize=(12, 6))
# segment_bar_chart.plot(kind="bar")
# plt.title("Average Feature Values by Segment")
# plt.xlabel("Segment")
# plt.ylabel("Mean Value")
# plt.xticks(rotation=30)
# plt.tight_layout()
# plt.savefig(f"{OUTPUT_DIR}/segment_bar_chart.png")
# plt.show()

# # ============================================================
# # CLV ANALYSIS
# # ============================================================

# if "CLV_monthly" in df.columns:
#     print("\nCLV by Segment:")
#     clv_profile = df.groupby("segment_name")["CLV_monthly"].mean()
#     print(clv_profile.sort_values(ascending=False))

#     plt.figure(figsize=(10,6))
#     sns.barplot(x=df["segment_name"], y=df["CLV_monthly"])
#     plt.xticks(rotation=45)
#     plt.title("CLV by Segment")
#     plt.tight_layout()
#     plt.savefig(f"{OUTPUT_DIR}/02_clv.png")
#     plt.show()

# # ============================================================
# # HEATMAP
# # ============================================================

# profile_norm = (profile[fixed_features] - profile[fixed_features].min()) / (
#     profile[fixed_features].max() - profile[fixed_features].min()
# )

# plt.figure(figsize=(12,7))
# sns.heatmap(profile_norm, cmap="coolwarm")
# plt.title("Segment Heatmap")
# plt.tight_layout()
# plt.savefig(f"{OUTPUT_DIR}/03_heatmap.png")
# plt.show()

# # ============================================================
# # BOXPLOTS
# # ============================================================

# plt.figure(figsize=(14,8))

# for i, col in enumerate(fixed_features[:4]):
#     plt.subplot(2,2,i+1)
#     sns.boxplot(data=df, x="segment_name", y=col)
#     plt.xticks(rotation=45)
#     plt.title(col)

# plt.tight_layout()
# plt.savefig(f"{OUTPUT_DIR}/04_boxplots.png")
# plt.show()

# # ============================================================
# # AUTO INTERPRETATION
# # ============================================================

# def interpret(row):
#     if row["txn_freq_per_month"] > 2.5 and row["recency_days"] < 15:
#         return "Highly Engaged"
#     elif row["avg_balance_3m"] > 30000:
#         return "High Net Worth"
#     elif row["failed_txn_rate"] > 0.1:
#         return "Risky"
#     elif row["recency_days"] > 100:
#         return "Churn Risk"
#     else:
#         return "Regular"

# profile["behavior_tag"] = profile.apply(interpret, axis=1)

# print("\nBehavior Tags:")
# print(profile[["behavior_tag", "user_count"]])

# # ============================================================
# # SAVE
# # ============================================================

# profile.to_csv("segment_profile.csv")
# df.to_parquet("data/final_segmented_users.parquet", index=False)

# print("\n Segmentation Profiling Complete!")





# ============================================================
# SEGMENT PROFILING (FINAL IMPROVED VERSION)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

pd.set_option("display.max_columns", 100)

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_parquet("data/hdbscan_and_gmm_final_results.parquet")

print("Loaded shape:", df.shape)

# ============================================================
# LOAD CLV
# ============================================================

try:
    clv_df = pd.read_parquet("data/clv_scored.parquet")
    df = df.merge(
        clv_df[["user_id", "CLV_monthly", "clv_segment"]],
        on="user_id",
        how="left"
    )
except:
    print("CLV file not found")

# ============================================================
# FEATURES
# ============================================================

FEATURES = [
    "txn_freq_per_month",
    "avg_txn_value",
    "recency_days",
    "active_days_per_month",
    "avg_balance_3m",
    "topup_freq_per_month",
    "failed_txn_rate",
    "spend_to_load_ratio",
    "new_payee_rate"
]

# ============================================================
# SEGMENT CREATION
# ============================================================

df["segment_name"] = "Unknown"

# --- HDBSCAN LEVEL ---
df.loc[df["cluster_id"] == 0, "segment_name"] = "Dormant Users"
df.loc[df["cluster_id"] == 1, "segment_name"] = "Casual Users"
df.loc[df["cluster_id"] == -1, "segment_name"] = "Noise"

# --- POWER USERS SPLIT (GMM INSIDE CLUSTER 2) ---
mask_power = df["cluster_id"] == 2

df.loc[mask_power & (df["gmm_cluster"] == 3), "segment_name"] = "Active Users"
df.loc[mask_power & (df["gmm_cluster"] == 2), "segment_name"] = "Steady Performers"
df.loc[mask_power & (df["gmm_cluster"] == 4), "segment_name"] = "Big Spenders"
df.loc[mask_power & (df["gmm_cluster"] == 0), "segment_name"] = "Potential Growers"
df.loc[mask_power & (df["gmm_cluster"] == 1), "segment_name"] = "Risk-Prone Users"

# ============================================================
# RISK SEGMENT
# ============================================================

df["risk_label"] = "Normal"

df.loc[df["failed_txn_rate"] > 0.1, "risk_label"] = "Risky"

df.loc[
    (df["failed_txn_rate"] > 0.1) &
    (df["CLV_monthly"] > df["CLV_monthly"].quantile(0.75)),
    "risk_label"
] = "High Value Risk"

# ============================================================
# OUTPUT DIR
# ============================================================

OUTPUT_DIR = "visuals/final_segments"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# SEGMENT DISTRIBUTION
# ============================================================

plt.figure(figsize=(10,6))
df["segment_name"].value_counts().plot(kind="bar")
plt.title("Final Segment Distribution")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/segment_distribution.png")
plt.show()

# ============================================================
# SEGMENT PROFILE
# ============================================================

profile = df.groupby("segment_name")[FEATURES].mean()
print("\nSegment Profile:")
print(profile)
profile_norm = (profile - profile.min()) / (profile.max() - profile.min())
# ============================================================
# RADAR CHART (BEST FOR SEGMENTS)
# ============================================================

def radar_plot(data, title):
    labels = data.columns
    angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False)

    fig = plt.figure(figsize=(8,8))
    ax = fig.add_subplot(111, polar=True)

    for i, row in data.iterrows():
        values = row.values
        values = np.append(values, values[0])
        ax.plot(np.append(angles, angles[0]), values, label=i)

    ax.set_xticks(angles)
    ax.set_xticklabels(labels)
    plt.title(title)
    plt.legend(bbox_to_anchor=(1.3, 1))
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/radar.png")
    plt.show()

radar_plot(profile_norm, "Segment Behavioral Comparison")



# ============================================================
# HEATMAP (BETTER NORMALIZED)
# ============================================================

profile_norm = (profile - profile.min()) / (profile.max() - profile.min())

plt.figure(figsize=(12,7))
sns.heatmap(profile_norm, annot=True, cmap="coolwarm")
plt.title("Segment Heatmap (Normalized)")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/heatmap.png")
plt.show()

# ============================================================
# SAVE
# ============================================================

# df.to_parquet("data/final_segmented_users.parquet", index=False)
# profile.to_csv("segment_profile.csv")

print("\n Segmentation Profiling Complete!")