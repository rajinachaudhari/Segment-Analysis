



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