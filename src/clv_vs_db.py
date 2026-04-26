

import pandas as pd
import numpy as np
from scipy.stats import f_oneway

pd.set_option("display.max_columns", 100)

# ============================================================
# LOAD DATA
# ============================================================

# Load precomputed CLV dataset (single source of truth)
df = pd.read_parquet("data/clv_scored.parquet")

# Load clustering results
df_cluster = pd.read_parquet("data/dbscan_and_gmm_final_results.parquet")

print("CLV Data shape:", df.shape)
print("Cluster Data shape:", df_cluster.shape)

# ============================================================
# MERGE CLV WITH CLUSTERS
# ============================================================

df = df.merge(
    df_cluster[["user_id", "cluster_id"]],
    on="user_id",
    how="left"
)

print("\nAfter merge shape:", df.shape)

# Check missing clusters
missing_clusters = df["cluster_id"].isna().sum()
print(f"Missing cluster assignments: {missing_clusters}")

# ============================================================
# CLV ANALYSIS BY CLUSTER
# ============================================================

print("\n Average CLV per Cluster:")
clv_by_cluster = df.groupby("cluster_id")["CLV_monthly"].mean().sort_values(ascending=False)
print(clv_by_cluster)

# ============================================================
# SEGMENT DISTRIBUTION PER CLUSTER
# ============================================================

print("\n CLV Segment vs Cluster:")
segment_table = pd.crosstab(df["cluster_id"], df["clv_segment"])
print(segment_table)

# Optional: normalize (percentage view)
print("\nCLV Segment % Distribution per Cluster:")
segment_pct = pd.crosstab(
    df["cluster_id"],
    df["clv_segment"],
    normalize="index"
) * 100
print(segment_pct.round(2))

# ============================================================
# STATISTICAL TEST (ANOVA)
# ============================================================

# Drop missing clusters (important)
df_valid = df.dropna(subset=["cluster_id"])

groups = [
    group["CLV_monthly"].values
    for _, group in df_valid.groupby("cluster_id")
]

# Run ANOVA only if multiple groups exist
if len(groups) > 1:
    f_stat, p_val = f_oneway(*groups)
    print("\n ANOVA Test:")
    print(f"F-statistic: {f_stat:.4f}")
    print(f"p-value: {p_val:.6f}")

    if p_val < 0.05:
        print(" Significant difference in CLV across clusters")
    else:
        print(" No significant difference in CLV across clusters")
else:
    print("\n Not enough clusters for ANOVA")

# ============================================================
# OPTIONAL: SAVE ANALYSIS OUTPUT
# ============================================================

# Save merged dataset (recommended for Power BI / dashboarding)
# df.to_parquet("data/clv_with_clusters.parquet", index=False)

print("\n Saved: data/clv_with_clusters.parquet")

# ============================================================
# DONE
# ============================================================

print("\n CLV vs DBSCAN Analysis Complete")