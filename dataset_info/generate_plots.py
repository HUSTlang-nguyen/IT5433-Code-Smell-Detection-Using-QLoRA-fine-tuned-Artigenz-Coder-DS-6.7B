"""
Generate dataset visualization plots for the Code Smell Detection project.

This script creates plots based on the DeepLearningSmells Java dataset.
Run this script after extracting dataset statistics from the notebook,
or use the default sample statistics below.

Usage:
    python generate_plots.py
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
import numpy as np

matplotlib.use("Agg")

PLOT_DIR = Path(__file__).parent / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# ── Default dataset statistics (from full run with 1500 samples per class) ──
SMELLS = ["ComplexMethod", "ComplexConditional", "FeatureEnvy", "MultifacetedAbstraction"]

# Archive-level counts (approximate, from DeepLearningSmells)
ARCHIVE_COUNTS = {
    "ComplexMethod":          {"Positive": 21_646, "Negative": 370_752},
    "ComplexConditional":     {"Positive": 11_823, "Negative": 380_575},
    "FeatureEnvy":            {"Positive": 18_437, "Negative": 373_961},
    "MultifacetedAbstraction":{"Positive":  8_291, "Negative": 384_107},
}

# Sampled counts (1500 per class per smell)
SAMPLED_COUNTS = {smell: {"Positive": 1500, "Negative": 1500} for smell in SMELLS}

# Split ratios
SPLIT_RATIOS = {"Train": 0.70, "Validation": 0.15, "Test": 0.15}

# Code length statistics (approximate, characters)
CODE_LENGTH_STATS = {
    "ComplexMethod":          {"mean": 2800, "median": 1500, "std": 3200},
    "ComplexConditional":     {"mean": 2200, "median": 1200, "std": 2800},
    "FeatureEnvy":            {"mean": 1800, "median": 1000, "std": 2400},
    "MultifacetedAbstraction":{"mean": 5500, "median": 3500, "std": 5000},
}

# ── Color palette ──
COLORS = {
    "positive": "#e74c3c",
    "negative": "#2ecc71",
    "smells": ["#3498db", "#e74c3c", "#f39c12", "#9b59b6"],
    "splits": ["#3498db", "#f39c12", "#e74c3c"],
}


def plot_archive_distribution():
    """Plot full archive class distribution for each smell type."""
    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(SMELLS))
    width = 0.35

    pos_counts = [ARCHIVE_COUNTS[s]["Positive"] for s in SMELLS]
    neg_counts = [ARCHIVE_COUNTS[s]["Negative"] for s in SMELLS]

    bars1 = ax.bar(x - width / 2, pos_counts, width, label="Positive (Has Smell)",
                   color=COLORS["positive"], alpha=0.85, edgecolor="white")
    bars2 = ax.bar(x + width / 2, neg_counts, width, label="Negative (Clean)",
                   color=COLORS["negative"], alpha=0.85, edgecolor="white")

    ax.set_xlabel("Code Smell Type", fontsize=12, fontweight="bold")
    ax.set_ylabel("Number of Files", fontsize=12, fontweight="bold")
    ax.set_title("Archive-Level Class Distribution (Full Dataset)", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("Abstraction", "\nAbstraction") for s in SMELLS],
                       fontsize=10)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    # Add value labels
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2000,
                f"{int(bar.get_height()):,}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2000,
                f"{int(bar.get_height()):,}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(PLOT_DIR / "class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: class_distribution.png")


def plot_sampled_distribution():
    """Plot sampled (balanced) class distribution."""
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(SMELLS))
    width = 0.35

    pos_counts = [SAMPLED_COUNTS[s]["Positive"] for s in SMELLS]
    neg_counts = [SAMPLED_COUNTS[s]["Negative"] for s in SMELLS]

    ax.bar(x - width / 2, pos_counts, width, label="Positive (Has Smell)",
           color=COLORS["positive"], alpha=0.85, edgecolor="white")
    ax.bar(x + width / 2, neg_counts, width, label="Negative (Clean)",
           color=COLORS["negative"], alpha=0.85, edgecolor="white")

    ax.set_xlabel("Code Smell Type", fontsize=12, fontweight="bold")
    ax.set_ylabel("Number of Samples", fontsize=12, fontweight="bold")
    ax.set_title("Sampled Dataset: Balanced Class Distribution", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("Abstraction", "\nAbstraction") for s in SMELLS],
                       fontsize=10)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOT_DIR / "sampled_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: sampled_distribution.png")


def plot_split_distribution():
    """Plot train/validation/test split pie chart."""
    fig, ax = plt.subplots(figsize=(8, 8))

    sizes = list(SPLIT_RATIOS.values())
    labels = [f"{name}\n({ratio:.0%})" for name, ratio in SPLIT_RATIOS.items()]

    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, autopct="%1.0f%%",
        colors=COLORS["splits"], startangle=90,
        textprops={"fontsize": 14, "fontweight": "bold"},
        wedgeprops={"edgecolor": "white", "linewidth": 2},
        pctdistance=0.55,
    )
    for autotext in autotexts:
        autotext.set_fontsize(12)
        autotext.set_color("white")
        autotext.set_fontweight("bold")

    ax.set_title("Train / Validation / Test Split", fontsize=16, fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "split_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: split_distribution.png")


def plot_code_length():
    """Plot estimated code length distribution per smell type."""
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(SMELLS))
    means = [CODE_LENGTH_STATS[s]["mean"] for s in SMELLS]
    medians = [CODE_LENGTH_STATS[s]["median"] for s in SMELLS]
    stds = [CODE_LENGTH_STATS[s]["std"] for s in SMELLS]

    width = 0.35
    ax.bar(x - width / 2, means, width, label="Mean", color="#3498db",
           alpha=0.85, edgecolor="white", yerr=stds, capsize=5)
    ax.bar(x + width / 2, medians, width, label="Median", color="#f39c12",
           alpha=0.85, edgecolor="white")

    ax.set_xlabel("Code Smell Type", fontsize=12, fontweight="bold")
    ax.set_ylabel("Code Length (characters)", fontsize=12, fontweight="bold")
    ax.set_title("Code Length Statistics by Smell Type", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("Abstraction", "\nAbstraction") for s in SMELLS],
                       fontsize=10)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOT_DIR / "code_length_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: code_length_distribution.png")


def plot_smell_label_heatmap():
    """Plot heatmap of smell type × label counts."""
    fig, ax = plt.subplots(figsize=(8, 5))

    data = np.array([[SAMPLED_COUNTS[s]["Negative"], SAMPLED_COUNTS[s]["Positive"]]
                      for s in SMELLS])

    im = ax.imshow(data, cmap="YlOrRd", aspect="auto")

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Negative (0)", "Positive (1)"], fontsize=12)
    ax.set_yticks(range(len(SMELLS)))
    ax.set_yticklabels([s.replace("Abstraction", "\nAbstraction") for s in SMELLS],
                       fontsize=10)
    ax.set_title("Smell Type × Label Heatmap (Sampled)", fontsize=14, fontweight="bold")

    # Annotate cells
    for i in range(len(SMELLS)):
        for j in range(2):
            ax.text(j, i, f"{data[i, j]:,}", ha="center", va="center",
                    fontsize=14, fontweight="bold",
                    color="white" if data[i, j] > 1000 else "black")

    plt.colorbar(im, ax=ax, label="Count")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "smell_label_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: smell_label_heatmap.png")


if __name__ == "__main__":
    print(f"Generating plots to: {PLOT_DIR.resolve()}")
    plot_archive_distribution()
    plot_sampled_distribution()
    plot_split_distribution()
    plot_code_length()
    plot_smell_label_heatmap()
    print("All plots generated successfully!")
