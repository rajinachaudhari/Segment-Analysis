

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
import hdbscan
import os

pd.options.display.max_columns = 100

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_parquet("data/engineered_features_v2.parquet")

df_model = df.copy().reset_index(drop=True)

os.makedirs("visuals/hdbscan", exist_ok=True)

CLUSTER_FEATURES = [c for c in df.columns if c != "user_id"]
X = df_model[CLUSTER_FEATURES].copy()

# ============================================================
# CLEANING
# ============================================================

# Replace inf
X = X.replace([np.inf, -np.inf], np.nan)

# Fill missing BEFORE log
X = X.fillna(X.median())

# Clip extreme ratio
if "spend_to_load_ratio" in X.columns:
    X["spend_to_load_ratio"] = X["spend_to_load_ratio"].clip(0, 5)

# ============================================================
# LOG TRANSFORM
# ============================================================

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

# ============================================================
# CLEAN AGAIN
# ============================================================

X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median())

# ============================================================
# DROP LOW VARIANCE
# ============================================================

low_var_cols = [c for c in X.columns if X[c].nunique() <= 1]

if low_var_cols:
    print("Dropping constant columns:", low_var_cols)
    X = X.drop(columns=low_var_cols)

# Near-constant
low_var_cols = [c for c in X.columns if X[c].nunique() <= 5]

print("Dropping low variance columns:", low_var_cols)
X = X.drop(columns=low_var_cols)

print("NaNs after preprocessing:", X.isnull().sum().sum())

# ============================================================
# SCALING
# ============================================================

scaler = RobustScaler()
X_scaled = scaler.fit_transform(X)

# ============================================================
# PCA for dimension reduction. (IMPORTANT for HDBSCAN)
# ============================================================

pca = PCA(n_components=5, random_state=42)
X_reduced = pca.fit_transform(X_scaled)

print("Explained variance:", pca.explained_variance_ratio_.sum())

# ============================================================
# HDBSCAN MODEL
# ============================================================

print("\nRunning HDBSCAN...")

clusterer = hdbscan.HDBSCAN(
    min_cluster_size=150,     # adjust
    min_samples=15,           # adjust
    metric='euclidean',
    cluster_selection_method='eom',
    # cluster_selection_method='leaf'
)

labels = clusterer.fit_predict(X_reduced)

df_model["cluster_id"] = labels

# ============================================================
# CLUSTER DISTRIBUTION
# ============================================================

print("\nCluster Distribution:")
print(df_model["cluster_id"].value_counts())

noise_ratio = (labels == -1).mean()
print(f"\nNoise %: {noise_ratio:.2%}")

# ============================================================
# CLUSTER PROFILE
# ============================================================

cluster_profile = df_model[df_model["cluster_id"] != -1] \
    .groupby("cluster_id")[X.columns].mean()

cluster_profile["user_count"] = df_model.groupby("cluster_id")["user_id"].count()

print("\nCluster Profiles:")
print(cluster_profile.T)


#===================
#CLUSTER BARS AND TABLE
#===================


# 1. Generate mean profiles (excluding noise cluster -1)
# Replace 'features' with your list of feature column names (e.g., X.columns)
features = X.columns
profile = df_model[df_model["cluster_id"] != -1].groupby("cluster_id")[features].mean()

# 2. Normalize values (0–1 scale) for fair visual comparison
profile_norm = (profile - profile.min()) / (profile.max() - profile.min())

# 3. Visualization
profile_norm.plot(
    kind="bar", 
    figsize=(12, 6),
    edgecolor='white'
)

plt.title("Normalized Average Feature Values by Segment (0-1 Scale)")
plt.xlabel("Cluster ID")
plt.ylabel("Normalized Mean Value")
plt.xticks(rotation=30)
plt.legend(title="Features", bbox_to_anchor=(1.05, 1), loc='upper left') # Moves legend outside
plt.tight_layout()
plt.savefig("visuals/hdbscan/hdb_cluster_segment_bar_chart.png")
plt.show()


#table visualization
table_data = profile_norm.round(3).T 

# 1. Set up the figure
fig, ax = plt.subplots(figsize=(10, len(table_data) * 0.8)) 
ax.axis('off')
ax.axis('tight')

# 2. Create the table
the_table = ax.table(
    cellText=table_data.values,
    rowLabels=table_data.index,
    colLabels=table_data.columns,
    cellLoc='center',
    loc='center',
    colColours=["#f2f2f2"] * len(table_data.columns) # Light grey headers
)

# 3. Style the table
the_table.auto_set_font_size(False)
the_table.set_fontsize(12)
the_table.scale(1.2, 2.5) # Adjusting cell padding/height

plt.title("Normalized Feature Values by Segment", fontsize=14, pad=20)
plt.savefig("visuals/hdbscan/hdb_cluster_mean_table.png", bbox_inches='tight', dpi=300)
plt.show()


# ============================================================
# PCA VISUALIZATION
# ============================================================

pca_2d = PCA(n_components=2, random_state=42)
X_pca = pca_2d.fit_transform(X_scaled)

plt.figure(figsize=(10, 7))

unique_clusters = np.unique(labels)

for cluster in unique_clusters:
    mask = labels == cluster

    if cluster == -1:
        plt.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            label="Noise",
            alpha=0.3
        )
    else:
        plt.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            label=f"Cluster {cluster}",
            alpha=0.6
        )

plt.title("HDBSCAN Clusters (PCA View)")
plt.legend()
plt.tight_layout()
plt.savefig("visuals/hdbscan/hdbscan_pca.png", dpi=150)
plt.show()

# ============================================================
# OPTIONAL: SAVE OUTPUT
# ============================================================

# df_model.to_parquet("data/hdbscan_clustered_users.parquet", index=False)

print("\nHDBSCAN Pipeline Complete")


#==========================================
#GMM MODEL 
#==========================================

from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA


print("\nRunning GMM on Cluster 2...")

core_mask = df_model["cluster_id"] == 2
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
plt.savefig("visuals/hdbscan/gmm_bic.png", dpi=150)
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



print("\nGMM Cluster Distribution (within Cluster 2):")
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
plt.savefig("visuals/hdbscan/gmm_cluster_segment_bar_chart.png", dpi=150)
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
plt.savefig("visuals/hdbscan/gmm_cluster_mean_table.png", bbox_inches='tight', dpi=300)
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

plt.title("GMM Sub-clusters within Cluster 2")
plt.legend()
plt.tight_layout()
plt.savefig("visuals/hdbscan/gmm_pca.png", dpi=150)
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


output_path = "data/hdbscan_and_gmm_final_results.parquet"

# Save the full dataframe including original features, labels, and confidence
df_model.to_parquet(output_path, index=False)

print(f"\nPipeline Complete. Final output saved to: {output_path}")

