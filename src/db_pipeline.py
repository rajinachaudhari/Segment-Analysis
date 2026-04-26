# # ============================================================
# # FULL PIPELINE: EDA → PREPROCESS → DBSCAN → VISUALIZATION
# # ============================================================

# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns

# from sklearn.preprocessing import RobustScaler
# from sklearn.cluster import DBSCAN
# from sklearn.metrics import silhouette_score
# from sklearn.decomposition import PCA
# from sklearn.neighbors import NearestNeighbors

# import joblib

# pd.options.display.max_columns = 100

# # ============================================================
# # LOAD DATA
# # ============================================================
# df = pd.read_parquet("data/featured_dataset.parquet")

# # Keep user_id first
# cols = ["user_id"] + [c for c in df.columns if c != "user_id"]
# df = df[cols]

# df_model = df.copy().reset_index(drop=True)

# # ============================================================
# # FEATURE SELECTION (IMPORTANT: REDUCE DIMENSION)
# # ============================================================

# # CLUSTER_FEATURES = [
# #     "total_txn_count",
# #     "avg_monthly_txn_freq",
# #     "active_days",
# #     "txn_per_active_day",

# #     "total_spend",
# #     "avg_txn_value",
# #     "std_txn_value",
# #     "max_txn_value",

# #     "recency_days",
# #     "days_since_last_topup",

# #     "failed_txn_ratio",
# #     "success_txn_ratio",

# #     "txn_type_CASHOUT_ratio",
# #     "txn_type_MERCHANT_PAY_ratio",
# #     "txn_type_P2P_TRANSFER_ratio",
# #     "txn_type_TOPUP_ratio",

# #     "unique_channels_used",
# #     "unique_receivers",

# #     "spend_to_load_ratio",
# #     "balance_volatility_score",
   

# #     "unique_merchants",
# #     "total_load",
# #     "actual_spend",
# #     "max_txns_in_single_day",
# #     "failed_txn_count",
# #     "success_txn_count",
# #     "account_age_days",
# #     "active_ratio",
# #     "receiver_diversity",
# #     "time_dispersion_index",
# #     "max_monthly_spike_zscore",
# #     "velocity_spike_index"
# # ]    #all these feature are not needed and multicollinear features are removed 

# CLUSTER_FEATURES = [
#     # Activity
#     "total_txn_count",
#     "txn_per_active_day",

#     # Monetary
#     "total_spend",
#     "avg_txn_value",
#     "std_txn_value",

#     # Time
#     "recency_days",
#     "days_since_last_topup",
#     "time_dispersion_index",

#     # Risk
#     "failed_txn_ratio",

#     # Behavior distribution (3 only)
#     "txn_type_CASHOUT_ratio",
#     "txn_type_MERCHANT_PAY_ratio",
#     "txn_type_P2P_TRANSFER_ratio",

#     # Diversity
#     "unique_channels_used",
#     "unique_merchants",
#     "receiver_diversity",

#     # Wallet behavior
#     "spend_to_load_ratio",
#     "balance_volatility_score",

#     # Velocity / anomaly
#     "velocity_spike_index",
#     "max_monthly_spike_zscore",

#     # Account
#     "account_age_days",
#     "active_ratio"
# ]

# X = df_model[CLUSTER_FEATURES].copy()

# # ============================================================
# # -------------------- EDA -----------------------------
# # ============================================================

# print("\nRunning EDA...")

# # DISTRIBUTION
# X.hist(figsize=(16, 12), bins=40)
# plt.tight_layout()
# plt.savefig("visuals/dbscan/01_distributions.png", dpi=150)
# plt.show()

# # CORRELATION
# plt.figure(figsize=(12, 10))
# sns.heatmap(X.corr(), cmap="coolwarm", center=0)
# plt.title("Correlation Heatmap")
# plt.savefig("visuals/dbscan/02_correlation.png", dpi=150)
# plt.show()

# # ============================================================
# # PREPROCESSING
# # ============================================================

# # Replace inf first
# X = X.replace([np.inf, -np.inf], np.nan)

# # Fill missing
# X = X.fillna(X.median())

# # Log transform (IMPORTANT)
# log_cols = [
#     "total_txn_count",        # heavy right tail
#     "total_spend",            # strong skew
#     "avg_txn_value",          # skewed
#     "std_txn_value",          # skewed
#     "velocity_spike_index"    # long tail
# ]

# for col in log_cols:
#     X[col] = np.log1p(X[col])

# # Drop low variance
# X = X.loc[:, X.nunique() > 1]

# # Scale

# scaler = RobustScaler()
# X_scaled = scaler.fit_transform(X)

# # ============================================================
# # FIND EPS (VERY IMPORTANT STEP)
# # ============================================================

# print("\nFinding optimal eps using k-distance graph...")

# neighbors = NearestNeighbors(n_neighbors=5)
# neighbors_fit = neighbors.fit(X_scaled)

# distances, indices = neighbors_fit.kneighbors(X_scaled)

# # Sort distances
# distances = np.sort(distances[:, 4])  # 5th nearest neighbor

# plt.figure(figsize=(8,5))
# plt.plot(distances)
# plt.title("K-distance Graph (Find Elbow)")
# plt.xlabel("Points sorted")
# plt.ylabel("Distance")
# plt.savefig("visuals/dbscan/03_k_distance.png", dpi=150)
# plt.show()

# #  Manually inspect graph
# EPS = 2.7   # <-- ADJUST based on elbow
# MIN_SAMPLES = 10

# print(f"Using eps={EPS}, min_samples={MIN_SAMPLES}")



# #-----------pca before dbscan---------
# from sklearn.decomposition import PCA

# pca = PCA(n_components=8)
# X_reduced = pca.fit_transform(X_scaled)

# dbscan = DBSCAN(eps=1.5, min_samples=10)
# labels = dbscan.fit_predict(X_reduced)

# # ============================================================
# # DBSCAN MODEL
# # ============================================================

# dbscan = DBSCAN(eps=EPS, min_samples=MIN_SAMPLES)

# labels = dbscan.fit_predict(X_scaled)
# df_model["cluster_id"] = labels

# joblib.dump(dbscan, "data/dbscan_model.pkl")

# # ============================================================
# # CLUSTER ANALYSIS
# # ============================================================

# print("\nCluster Distribution:")
# print(df_model["cluster_id"].value_counts())

# # Noise points
# noise_ratio = (labels == -1).mean()
# print(f"\nNoise %: {noise_ratio:.2%}")

# # Silhouette (only if >1 cluster exists)
# if len(set(labels)) > 1 and -1 not in set(labels):
#     score = silhouette_score(X_scaled, labels)
#     print(f"Silhouette Score: {score:.3f}")
# else:
#     print("Silhouette not valid (DBSCAN includes noise or single cluster)")

# # ============================================================
# # CLUSTER PROFILE
# # ============================================================

# cluster_profile = df_model[df_model["cluster_id"] != -1] \
#     .groupby("cluster_id")[CLUSTER_FEATURES].mean()

# cluster_profile["user_count"] = df_model.groupby("cluster_id")["user_id"].count()

# print("\nCluster Profiles:")
# print(cluster_profile.T)

# # ============================================================
# # PCA VISUALIZATION
# # ============================================================

# pca = PCA(n_components=2, random_state=42)
# X_pca = pca.fit_transform(X_scaled)

# plt.figure(figsize=(10, 7))

# unique_clusters = np.unique(labels)

# for cluster in unique_clusters:
#     mask = labels == cluster
#     if cluster == -1:
#         plt.scatter(X_pca[mask, 0], X_pca[mask, 1],
#                     label="Noise", alpha=0.3)
#     else:
#         plt.scatter(X_pca[mask, 0], X_pca[mask, 1],
#                     label=f"Cluster {cluster}", alpha=0.6)

# plt.title("DBSCAN Clusters (PCA View)")
# plt.legend()
# plt.tight_layout()
# plt.savefig("visuals/dbscan/04_pca_clusters.png", dpi=150)
# plt.show()

# # ============================================================
# # SAVE OUTPUT
# # ============================================================

# # df_model.to_parquet("data/dbscan_clustered_users.parquet", index=False)

# print("\nDBSCAN Pipeline Complete ")




# ============================================================
# FULL PIPELINE: EDA → PREPROCESS → DBSCAN → VISUALIZATION
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import RobustScaler
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

pd.options.display.max_columns = 100

# ============================================================
# LOAD DATA
# ============================================================
df = pd.read_parquet("data/engineered_features_v2.parquet")

# Keep user_id first
# cols = ["user_id"] + [c for c in df.columns if c != "user_id"]
# df = df[cols]

df_model = df.copy().reset_index(drop=True)

# ============================================================
# FEATURE SELECTION
# ============================================================

# CLUSTER_FEATURES = [
#     # "total_txn_count",
#     "txn_per_active_day",

#     # "total_spend",
#     "avg_txn_value",
#     "std_txn_value",

#     "recency_days",
#     "days_since_last_topup",

#     "failed_txn_ratio",

#     "txn_type_MERCHANT_PAY_ratio",
#     "txn_type_P2P_TRANSFER_ratio",

#     "unique_merchants",
#     "receiver_diversity",

#     # "spend_to_load_ratio",
#     "balance_volatility_score",

#     "velocity_spike_index",
#     "max_monthly_spike_zscore",

#     "account_age_days",
#     "active_ratio"
# ]


CLUSTER_FEATURES = [c for c in df.columns if c != "user_id"]
X = df_model[CLUSTER_FEATURES].copy()

# ============================================================
# -------------------- EDA -----------------------------
# ============================================================

print("\nRunning EDA...")

X.hist(figsize=(16, 12), bins=40)
plt.tight_layout()
plt.savefig("visuals/dbscan/01_distributions.png", dpi=150)
plt.show()

plt.figure(figsize=(12, 10))
sns.heatmap(X.corr(), cmap="coolwarm", center=0)
plt.title("Correlation Heatmap")
plt.savefig("visuals/dbscan/02_correlation.png", dpi=150)
plt.show()

# ============================================================
# PREPROCESSING (FIXED)
# ============================================================

# Replace inf
X = X.replace([np.inf, -np.inf], np.nan)

# Fill missing BEFORE log
X = X.fillna(X.median())

# ----------------------------
# LOG TRANSFORM (SAFE)
# ----------------------------
# log_cols = [
#     "total_txn_count",
#     "total_spend",
#     "avg_txn_value",
#     "std_txn_value",
#     "velocity_spike_index"
# ]

# for col in log_cols:
#     if col in X.columns:
#         X[col] = X[col].clip(lower=0)   
#         X[col] = np.log1p(X[col])
# ----------------------------
# DROP BAD FEATURES
# ----------------------------
# drop_cols = [
#     "feature_adoption_score",
#     "new_payee_rate",
#     "txn_time_std"
# ]

# X = X.drop(columns=[c for c in drop_cols if c in X.columns])

# ----------------------------
# CLIP EXTREME FEATURES
# ----------------------------
if "spend_to_load_ratio" in X.columns:
    X["spend_to_load_ratio"] = X["spend_to_load_ratio"].clip(0, 5)

# ----------------------------
# LOG TRANSFORM
# ----------------------------
log_cols = [
    "avg_txn_value",
    "recency_days",
    "avg_balance_3m",
    "topup_freq_per_month",
    "failed_txn_rate"
]

for col in log_cols:
    if col in X.columns:
        X[col] = X[col].clip(lower=0)
        X[col] = np.log1p(X[col])

# ----------------------------
# CLEAN AGAIN AFTER LOG
# ----------------------------
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median())

# ----------------------------
# DROP LOW VARIANCE FEATURES
# ----------------------------
low_var_cols = [c for c in X.columns if X[c].nunique() <= 1]
if low_var_cols:
    print("Dropping low variance columns:", low_var_cols)
    X = X.drop(columns=low_var_cols)


# Drop near-constant features
low_var_cols = []

for col in X.columns:
    if X[col].nunique() <= 5:   # threshold
        low_var_cols.append(col)

print("Dropping low variance features:", low_var_cols)

X = X.drop(columns=low_var_cols)

# ----------------------------
# FINAL CHECK
# ----------------------------
print("NaNs after preprocessing:", X.isnull().sum().sum())

# ----------------------------
# SCALING
# ----------------------------
scaler = RobustScaler()
X_scaled = scaler.fit_transform(X)

# ============================================================
# FIND EPS (K-DISTANCE GRAPH)
# ============================================================

print("\nFinding optimal eps using k-distance graph...")

neighbors = NearestNeighbors(n_neighbors=5)
neighbors_fit = neighbors.fit(X_scaled)

distances, _ = neighbors_fit.kneighbors(X_scaled)

# Sort distances
distances = np.sort(distances[:, 4])

plt.figure(figsize=(8, 5))
plt.plot(distances)
plt.title("K-distance Graph (Find Elbow)")
plt.xlabel("Points sorted")
plt.ylabel("Distance")
plt.savefig("visuals/dbscan/03_k_distance.png", dpi=150)
plt.show()

# Adjust manually after seeing graph
EPS = 1.05
MIN_SAMPLES = 15

print(f"Using eps={EPS}, min_samples={MIN_SAMPLES}")

# ============================================================
# DBSCAN MODEL
# ============================================================

dbscan = DBSCAN(eps=EPS, min_samples=MIN_SAMPLES)
labels = dbscan.fit_predict(X_scaled)

df_model["cluster_id"] = labels

# ============================================================
# CLUSTER ANALYSIS
# ============================================================

print("\nCluster Distribution:")
print(df_model["cluster_id"].value_counts())

noise_ratio = (labels == -1).mean()
print(f"\nNoise %: {noise_ratio:.2%}")

# Silhouette check
if len(set(labels)) > 1 and -1 not in set(labels):
    score = silhouette_score(X_scaled, labels)
    print(f"Silhouette Score: {score:.3f}")
else:
    print("Silhouette not valid (DBSCAN includes noise or single cluster)")

# ============================================================
# CLUSTER PROFILE
# ============================================================

cluster_profile = df_model[df_model["cluster_id"] != -1] \
    .groupby("cluster_id")[X.columns].mean()

cluster_profile["user_count"] = df_model.groupby("cluster_id")["user_id"].count()

print("\nCluster Profiles:")
print(cluster_profile.T)

# ============================================================
# PCA VISUALIZATION
# ============================================================

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(10, 7))

unique_clusters = np.unique(labels)

for cluster in unique_clusters:
    mask = labels == cluster
    if cluster == -1:
        plt.scatter(X_pca[mask, 0], X_pca[mask, 1],
                    label="Noise", alpha=0.3)
    else:
        plt.scatter(X_pca[mask, 0], X_pca[mask, 1],
                    label=f"Cluster {cluster}", alpha=0.6)

plt.title("DBSCAN Clusters (PCA View)")
plt.legend()
plt.tight_layout()
plt.savefig("visuals/dbscan/04_pca_clusters.png", dpi=150)
plt.show()

# ============================================================
# SAVE OUTPUT (OPTIONAL)
# ============================================================

#df_model.to_parquet("data/dbscan_clustered_users.parquet", index=False)

print("\nDBSCAN Pipeline Complete")


#==========================================
#GMM MODEL 
#==========================================

from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA


print("\nRunning GMM on Cluster 0...")

core_mask = df_model["cluster_id"] == 0
X_core = X_scaled[core_mask]
df_core = df_model[core_mask].copy()



#dimension reduction for GMM 
pca_gmm = PCA(n_components=5, random_state=42)
X_core_pca = pca_gmm.fit_transform(X_core)

print("GMM PCA explained variance:", pca_gmm.explained_variance_ratio_.sum())
print("\nFinding optimal clusters using BIC...")

n_components_range = range(2, 8)
bic_scores = []

for n in n_components_range:
    gmm = GaussianMixture(
        n_components=n,
        covariance_type='full',
        random_state=42
    )
    gmm.fit(X_core_pca)
    bic_scores.append(gmm.bic(X_core_pca))

# Plot BIC
plt.figure(figsize=(6, 4))
plt.plot(n_components_range, bic_scores, marker='o')
plt.xlabel("Number of clusters")
plt.ylabel("BIC Score")
plt.title("GMM Model Selection (Lower is Better)")
plt.savefig("visuals/dbscan/gmm_bic.png", dpi=150)
plt.show()

best_k = 5  #from BIC graph    #n_components_range[np.argmin(bic_scores)]
print(f"Optimal clusters (GMM): {best_k}")


gmm = GaussianMixture(
    n_components=best_k,
    covariance_type='full',
    random_state=42
)

gmm_labels = gmm.fit_predict(X_core_pca)

df_core["gmm_cluster"] = gmm_labels

df_model["gmm_cluster"] = -1
df_model.loc[core_mask, "gmm_cluster"] = df_core["gmm_cluster"]



print("\nGMM Cluster Distribution (within Cluster 0):")
print(df_core["gmm_cluster"].value_counts())

#############gmm cluster profile################

# 1. Generate Raw Mean Profiles
gmm_profile = df_core.groupby("gmm_cluster")[X.columns].mean()
gmm_profile["user_count"] = df_core.groupby("gmm_cluster")["user_id"].count()


print("\nGMM Cluster Profiles:")
print(gmm_profile.T)

# 2. Normalize features (0-1 scale) for the bar chart and table
# We only normalize the features (X.columns), not the user_count
gmm_profile_norm = (gmm_profile[X.columns] - gmm_profile[X.columns].min()) / \
                   (gmm_profile[X.columns].max() - gmm_profile[X.columns].min())

# ============================================================
# GMM NORMALIZED BAR CHART
# ============================================================
plt.figure(figsize=(12, 6))
gmm_profile_norm.plot(kind="bar", figsize=(12, 6))
plt.title("Normalized Average Feature Values by GMM Sub-cluster (0-1 Scale)")
plt.xlabel("GMM Cluster")
plt.ylabel("Normalized Mean Value")
plt.xticks(rotation=0)
plt.legend(title="Features", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig("visuals/dbscan/gmm_cluster_segment_bar_chart.png", dpi=150)
plt.show()

# ============================================================
# GMM NORMALIZED TABLE IMAGE
# ============================================================
# Prepare data for table (Transposed for readability)
table_data = gmm_profile_norm.round(3).T

fig, ax = plt.subplots(figsize=(10, len(table_data) * 0.8))
ax.axis('off')
ax.axis('tight')

gmm_table = ax.table(
    cellText=table_data.values,
    rowLabels=table_data.index,
    colLabels=table_data.columns,
    cellLoc='center',
    loc='center',
    colColours=["#e6f2ff"] * len(table_data.columns)
)

gmm_table.auto_set_font_size(False)
gmm_table.set_fontsize(11)
gmm_table.scale(1.2, 2.5)

plt.title("GMM Normalized Feature Table", fontsize=14, pad=20)
plt.savefig("visuals/dbscan/gmm_cluster_mean_table.png", bbox_inches='tight', dpi=300)
plt.show()


# PCA 2D for visualization
pca_2d_core = PCA(n_components=2, random_state=42)
X_core_2d = pca_2d_core.fit_transform(X_core)

plt.figure(figsize=(10, 7))

for cluster in np.unique(gmm_labels):
    mask = gmm_labels == cluster
    plt.scatter(
        X_core_2d[mask, 0],
        X_core_2d[mask, 1],
        label=f"GMM {cluster}",
        alpha=0.6
    )

plt.title("GMM Sub-clusters within Cluster 0")
plt.legend()
plt.tight_layout()
plt.savefig("visuals/dbscan/gmm_pca.png", dpi=150)
plt.show()

probs = gmm.predict_proba(X_core_pca)
df_core["confidence"] = probs.max(axis=1)



#++++save the final output 



# MERGE GMM CONFIDENCE & FINALIZE

# Initialize confidence column with 1.0 for non-GMM clusters 
# (or 0.0 if you prefer to only track GMM confidence)
df_model["gmm_confidence"] = np.nan
df_model.loc[core_mask, "gmm_confidence"] = df_core["confidence"].values


# Create a final 'refined_cluster' column that combines HDBSCAN and GMM
# Format: "4_0", "4_1" for GMM sub-clusters, and "0", "1", etc., for others
df_model["refined_cluster"] = df_model["cluster_id"].astype(str)

df_model.loc[core_mask, "refined_cluster"] = (
    df_model.loc[core_mask, "cluster_id"].astype(str)
    + "_"
    + df_model.loc[core_mask, "gmm_cluster"].astype(str)
)


output_path = "data/dbscan_and_gmm_final_results.parquet"

# Save the full dataframe including original features, labels, and confidence
df_model.to_parquet(output_path, index=False)

print(f"\nPipeline Complete. Final output saved to: {output_path}")

