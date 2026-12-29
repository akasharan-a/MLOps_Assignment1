"""
Exploratory Data Analysis (EDA) script for the Heart Disease UCI dataset.
Generates and saves plots in reports/figures/.
"""

import os

import matplotlib

matplotlib.use("Agg")  # Use non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_preprocessing import (
    NUMERIC_COLUMNS,
    clean_data,
    load_raw_data,
    save_clean_data,
)

FIGURES_DIR = os.path.join("reports", "figures")


def plot_missing_values(raw_df, output_dir=FIGURES_DIR):
    """Plot missing value counts in the raw dataset before cleaning."""
    missing = raw_df.isnull().sum()
    missing = missing[missing > 0]

    plt.figure(figsize=(6, 4))
    if len(missing) > 0:
        missing.sort_values(ascending=False).plot(kind="bar", color="#e07a5f")
        plt.title("Missing Values per Column (Before Cleaning)")
        plt.ylabel("Count of Missing Values")
        plt.xlabel("Feature")
        plt.xticks(rotation=0)
    else:
        plt.text(0.5, 0.5, "No Missing Values Found", ha="center", va="center")
        plt.title("Missing Values per Column")
    plt.tight_layout()
    path = os.path.join(output_dir, "missing_values.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_class_balance(df, output_dir=FIGURES_DIR):
    """Plot distribution of the binary target variable."""
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(x="target", data=df, hue="target", palette="Set2", legend=False)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No Disease (0)", "Heart Disease (1)"])
    plt.title("Target Class Distribution")
    plt.xlabel("Heart Disease Status")
    plt.ylabel("Number of Patients")

    for p in ax.patches:
        height = p.get_height()
        ax.annotate(
            f"{int(height)}",
            (p.get_x() + p.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            fontsize=10,
        )

    plt.tight_layout()
    path = os.path.join(output_dir, "class_balance.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_histograms(df, output_dir=FIGURES_DIR):
    """Plot histograms for numeric features."""
    df[NUMERIC_COLUMNS].hist(
        bins=20, figsize=(12, 8), color="#457b9d", edgecolor="white"
    )
    plt.suptitle("Distribution of Numeric Features", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    path = os.path.join(output_dir, "feature_histograms.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_correlation_heatmap(df, output_dir=FIGURES_DIR):
    """Plot correlation heatmap across all features."""
    plt.figure(figsize=(11, 9))
    corr = df.corr()
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
    )
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    path = os.path.join(output_dir, "correlation_heatmap.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_feature_relationships(df, output_dir=FIGURES_DIR):
    """Plot boxplots comparing numeric features across target classes."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    for idx, col in enumerate(NUMERIC_COLUMNS):
        sns.boxplot(
            x="target",
            y=col,
            data=df,
            hue="target",
            palette="Set2",
            legend=False,
            ax=axes[idx],
        )
        axes[idx].set_xticks([0, 1])
        axes[idx].set_xticklabels(["No Disease", "Disease"])
        axes[idx].set_title(f"{col} vs Target")

    # Hide unused 6th subplot
    axes[-1].axis("off")
    plt.suptitle("Numeric Feature Relationships with Heart Disease", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(output_dir, "feature_relationships.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def run_eda():
    """Run the full EDA workflow and save all plots."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    sns.set_theme(style="darkgrid")  # Set a consistent style for all plots

    raw_df = load_raw_data()
    print("Raw dataset shape:", raw_df.shape)
    print("\nMissing values before cleaning:")
    print(raw_df.isnull().sum()[raw_df.isnull().sum() > 0])

    # Plot missing values before cleaning
    plot_missing_values(raw_df)

    # Clean and save processed dataset
    clean_df = clean_data(raw_df)
    save_clean_data(clean_df)

    print("\nSummary statistics (cleaned dataset):")
    print(clean_df.describe().round(2))

    print("\nClass distribution:")
    print(clean_df["target"].value_counts())

    # Generate remaining EDA plots
    plot_class_balance(clean_df)
    plot_histograms(clean_df)
    plot_correlation_heatmap(clean_df)
    plot_feature_relationships(clean_df)
    print("\nEDA complete! All plots saved to:", FIGURES_DIR)


if __name__ == "__main__":
    run_eda()
