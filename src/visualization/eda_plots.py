import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')


def plot_class_distribution(df, target_col='target', save_dir='reports/figures'):
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    counts = df[target_col].value_counts()
    colors = ['#3498db', '#e74c3c']
    labels = ['No Transaction (0)', 'Transaction (1)']

    # Bar plot
    bars = axes[0].bar(labels, counts.values, color=colors, edgecolor='black', width=0.5)
    for bar, count in zip(bars, counts.values):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
                     f'{count:,}\n({count/len(df)*100:.1f}%)',
                     ha='center', va='bottom', fontweight='bold')
    axes[0].set_title('Class Distribution', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Count')
    axes[0].grid(axis='y', alpha=0.3)

    # Pie chart
    axes[1].pie(counts.values, labels=labels, colors=colors,
                autopct='%1.1f%%', startangle=90, shadow=True,
                textprops={'fontsize': 11})
    axes[1].set_title('Class Proportion', fontsize=14, fontweight='bold')

    plt.suptitle('Target Variable Distribution — Class Imbalance Analysis',
                 fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/class_distribution.png', dpi=150)
    plt.close()
    print("Class distribution plot saved ✓")


def plot_feature_distributions(df, n_features=12, save_dir='reports/figures'):
    os.makedirs(save_dir, exist_ok=True)
    feature_cols = [c for c in df.columns if c.startswith('var_')][:n_features]

    fig, axes = plt.subplots(3, 4, figsize=(18, 12))
    axes = axes.flatten()

    for i, col in enumerate(feature_cols):
        if 'target' in df.columns:
            for cls, color in [(0, '#3498db'), (1, '#e74c3c')]:
                axes[i].hist(df[df['target'] == cls][col],
                             bins=50, alpha=0.6, color=color,
                             label=f'Class {cls}', density=True)
            axes[i].legend(fontsize=8)
        else:
            axes[i].hist(df[col], bins=50, color='#3498db', alpha=0.8)
        axes[i].set_title(col, fontsize=10, fontweight='bold')
        axes[i].set_xlabel('Value', fontsize=8)
        axes[i].grid(alpha=0.3)

    plt.suptitle('Feature Distributions by Class', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/feature_distributions.png', dpi=150)
    plt.close()
    print("Feature distributions plot saved ✓")


def plot_correlation_heatmap(df, n_features=30, save_dir='reports/figures'):
    os.makedirs(save_dir, exist_ok=True)
    feature_cols = [c for c in df.columns if c.startswith('var_')][:n_features]
    corr_matrix = df[feature_cols].corr()

    fig, ax = plt.subplots(figsize=(16, 14))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, cmap='RdBu_r',
                vmin=-1, vmax=1, center=0,
                square=True, linewidths=0.3, ax=ax,
                cbar_kws={'shrink': 0.8})
    ax.set_title(f'Feature Correlation Heatmap (Top {n_features} Features)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/correlation_heatmap.png', dpi=150)
    plt.close()
    print("Correlation heatmap saved ✓")


def plot_statistical_features(df, save_dir='reports/figures'):
    os.makedirs(save_dir, exist_ok=True)
    stat_cols = [c for c in df.columns if c.startswith('stat_')]
    if not stat_cols or 'target' not in df.columns:
        return

    n_cols = min(len(stat_cols), 6)
    stat_cols = stat_cols[:n_cols]
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for i, col in enumerate(stat_cols):
        for cls, color in [(0, '#3498db'), (1, '#e74c3c')]:
            data = df[df['target'] == cls][col].dropna()
            axes[i].hist(data, bins=40, alpha=0.6, color=color,
                         label=f'Class {cls}', density=True)
        axes[i].set_title(col, fontsize=11, fontweight='bold')
        axes[i].legend(fontsize=9)
        axes[i].grid(alpha=0.3)

    plt.suptitle('Statistical Features Distribution by Class',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/statistical_features.png', dpi=150)
    plt.close()
    print("Statistical features plot saved ✓")


def plot_imbalance_comparison(results_dict, save_dir='reports/figures'):
    os.makedirs(save_dir, exist_ok=True)
    methods = list(results_dict.keys())
    means = [results_dict[m]['mean_auc'] for m in methods]
    stds = [results_dict[m]['std_auc'] for m in methods]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#95a5a6', '#2ecc71', '#3498db'][:len(methods)]
    bars = ax.bar(methods, means, yerr=stds, color=colors,
                  edgecolor='black', capsize=5, alpha=0.85, width=0.5)

    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + std + 0.002,
                f'{mean:.4f}', ha='center', va='bottom',
                fontweight='bold', fontsize=11)

    ax.set_ylabel('AUC-ROC Score', fontsize=12)
    ax.set_title('Imbalance Handling Comparison', fontsize=14, fontweight='bold')
    ax.set_ylim(min(means) - 0.05, 1.0)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/imbalance_comparison.png', dpi=150)
    plt.close()
    print("Imbalance comparison plot saved ✓")
