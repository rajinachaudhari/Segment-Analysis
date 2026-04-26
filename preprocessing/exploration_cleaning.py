

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# -----------------------------------------------
# LOAD DATA
# -----------------------------------------------
df = pd.read_parquet("data/final_dataset.parquet")

pd.options.display.max_columns = 100

print(df.head())
print(df.info())
print(df.isnull().sum())
print(df.shape)
print(df.describe())

print("\nFAILED TXNS:", df["status"].value_counts().get("FAILED", 0))

# -----------------------------------------------
# DATA CHECKS
# -----------------------------------------------
dup_count = df["txn_id"].duplicated().sum()
print("\nDuplicate txn_id:", dup_count)

neg_amount = (df["amount"] < 0).sum()
print("Negative transactions:", neg_amount)

# -----------------------------------------------
# VISUALIZATION SETUP
# -----------------------------------------------
output_dir = Path("visuals")
raw_dir = output_dir / "raw_data_visuals"
raw_dir.mkdir(parents=True, exist_ok=True)

numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()

categorical_cols = [
    "kyc_level",
    "account_type",
    "txn_type",
    "status",
    "channel",
    "is_frozen"
]

print("\nNumeric columns:", numeric_cols)
print("Categorical columns:", categorical_cols)

# -----------------------------------------------
# SUBPLOT FUNCTION
# -----------------------------------------------
def create_subplot_grid(total_plots, max_cols=3, figsize_per_plot=(6, 4)):
    cols = min(max_cols, max(1, total_plots))
    rows = int(np.ceil(total_plots / cols))
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(figsize_per_plot[0] * cols, figsize_per_plot[1] * rows),
    )
    axes = np.array(axes).reshape(-1)
    return fig, axes

# -----------------------------------------------
# NUMERIC VISUALS
# -----------------------------------------------
if numeric_cols:
    fig, axes = create_subplot_grid(len(numeric_cols))
    fig.suptitle("Boxplots for Numeric Columns", fontsize=18)

    for ax, col in zip(axes, numeric_cols):
        ax.boxplot(df[col])
        ax.set_title(col)

    for ax in axes[len(numeric_cols):]:
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(raw_dir / "boxplot_dashboard.png", dpi=150)
    plt.show()

    fig, axes = create_subplot_grid(len(numeric_cols))
    fig.suptitle("Histograms for Numeric Columns", fontsize=18)

    for ax, col in zip(axes, numeric_cols):
        ax.hist(df[col], bins=30)
        ax.set_title(col)

    for ax in axes[len(numeric_cols):]:
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(raw_dir / "histogram_dashboard.png", dpi=150)
    plt.show()

# -----------------------------------------------
# CATEGORICAL VISUALS
# -----------------------------------------------
if categorical_cols:
    fig, axes = create_subplot_grid(len(categorical_cols), max_cols=2)
    fig.suptitle("Categorical Distributions", fontsize=18)

    for ax, col in zip(axes, categorical_cols):
        top_values = df[col].value_counts().head(10)
        ax.bar(top_values.index.astype(str), top_values.values)
        ax.set_title(col)
        ax.tick_params(axis="x", rotation=45)

    for ax in axes[len(categorical_cols):]:
        ax.axis("off")

    plt.tight_layout()
    fig.savefig(raw_dir / "categorical_bar_dashboard.png")
    plt.show()

# -----------------------------------------------
# CLEANING
# -----------------------------------------------

# Convert to datetime
df["registration_date"] = pd.to_datetime(df["registration_date"])

# Drop columns (wallet_id is unwanted)
cols_to_drop = [ "wallet_id"]
df = df.drop(columns=cols_to_drop)

# Sort
df = df.sort_values("created_at")

#memory optimization

start_mem = df.memory_usage(deep=True).sum() / 1024**2

for col in df.columns:
    col_type = df[col].dtype

    if col_type == "float64":
        df[col] = pd.to_numeric(df[col], downcast="float")

    elif col_type == "int64":
        df[col] = pd.to_numeric(df[col], downcast="integer")

end_mem = df.memory_usage(deep=True).sum() / 1024**2

print(f"\nMemory usage reduced from {start_mem:.2f} MB to {end_mem:.2f} MB")

categorical_cols = [
    "kyc_level",
    "account_type",
    "txn_type",
    "status",
    "channel",
    "is_frozen"
]

for col in categorical_cols:
    df[col] = df[col].astype("category")

# -----------------------------------------------
# SAVE CLEAN DATA
# -----------------------------------------------
df.to_parquet("data/cleaned_data.parquet", index=False)
df.to_csv("cleaned_data.csv", index=False)

# -----------------------------------------------
# FINAL INFO
# -----------------------------------------------
print("\nFinal dataset info:")
df.info()

