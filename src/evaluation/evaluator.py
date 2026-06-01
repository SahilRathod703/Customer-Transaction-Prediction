import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, roc_curve, auc,
    precision_recall_curve, average_precision_score,
    confusion_matrix, classification_report,
    precision_score, recall_score, f1_score, accuracy_score
)
import os
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    def __init__(self, output_dir="reports/figures"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def evaluate_model(self, model, X_test, y_test, model_name, threshold=0.5):
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_pred_proba >= threshold).astype(int)

        metrics = {
            'Model': model_name,
            'AUC-ROC': roc_auc_score(y_test, y_pred_proba),
            'AUC-PR': average_precision_score(y_test, y_pred_proba),
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred, zero_division=0),
            'Recall': recall_score(y_test, y_pred, zero_division=0),
            'F1 Score': f1_score(y_test, y_pred, zero_division=0)
        }
        return metrics, y_pred_proba, y_pred

    def evaluate_all_models(self, models_dict, X_test, y_test):
        all_metrics = []
        predictions = {}

        for name, result in models_dict.items():
            model = result['model'] if isinstance(result, dict) else result
            try:
                metrics, y_pred_proba, y_pred = self.evaluate_model(
                    model, X_test, y_test, name
                )
                all_metrics.append(metrics)
                predictions[name] = {
                    'proba': y_pred_proba,
                    'pred': y_pred
                }
            except Exception as e:
                print(f"Error evaluating {name}: {e}")

        metrics_df = pd.DataFrame(all_metrics).sort_values('AUC-ROC', ascending=False)
        metrics_df = metrics_df.set_index('Model').round(4)
        return metrics_df, predictions

    def plot_roc_curves(self, models_dict, X_test, y_test, save=True):
        fig, ax = plt.subplots(figsize=(10, 8))
        colors = plt.cm.tab10(np.linspace(0, 1, len(models_dict)))

        for (name, result), color in zip(models_dict.items(), colors):
            model = result['model'] if isinstance(result, dict) else result
            try:
                y_proba = model.predict_proba(X_test)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, y_proba)
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, color=color, linewidth=2,
                        label=f'{name} (AUC = {roc_auc:.4f})')
            except Exception as e:
                print(f"ROC error for {name}: {e}")

        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curves — All Models', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=9)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        if save:
            plt.savefig(f'{self.output_dir}/roc_curves.png', dpi=150)
        plt.close()
        return fig

    def plot_pr_curves(self, models_dict, X_test, y_test, save=True):
        fig, ax = plt.subplots(figsize=(10, 8))
        colors = plt.cm.tab10(np.linspace(0, 1, len(models_dict)))

        for (name, result), color in zip(models_dict.items(), colors):
            model = result['model'] if isinstance(result, dict) else result
            try:
                y_proba = model.predict_proba(X_test)[:, 1]
                precision, recall, _ = precision_recall_curve(y_test, y_proba)
                ap = average_precision_score(y_test, y_proba)
                ax.plot(recall, precision, color=color, linewidth=2,
                        label=f'{name} (AP = {ap:.4f})')
            except Exception as e:
                print(f"PR error for {name}: {e}")

        baseline = y_test.mean()
        ax.axhline(y=baseline, color='k', linestyle='--',
                   linewidth=1, label=f'Baseline ({baseline:.3f})')
        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title('Precision-Recall Curves — All Models', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        if save:
            plt.savefig(f'{self.output_dir}/pr_curves.png', dpi=150)
        plt.close()
        return fig

    def plot_confusion_matrix(self, y_test, y_pred, model_name, save=True):
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['No Transaction', 'Transaction'],
                    yticklabels=['No Transaction', 'Transaction'])
        ax.set_title(f'Confusion Matrix — {model_name}', fontsize=14, fontweight='bold')
        ax.set_ylabel('True Label', fontsize=12)
        ax.set_xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        if save:
            safe_name = model_name.replace(' ', '_').lower()
            plt.savefig(f'{self.output_dir}/confusion_matrix_{safe_name}.png', dpi=150)
        plt.close()
        return fig

    def plot_model_comparison(self, metrics_df, save=True):
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        metrics_to_plot = ['AUC-ROC', 'F1 Score', 'Precision', 'Recall']

        # Bar chart
        metrics_df_reset = metrics_df.reset_index()
        x = np.arange(len(metrics_df_reset))
        width = 0.2
        colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12']

        for i, (metric, color) in enumerate(zip(metrics_to_plot, colors)):
            axes[0].bar(x + i * width, metrics_df_reset[metric],
                        width, label=metric, color=color, alpha=0.85, edgecolor='black')

        axes[0].set_xticks(x + width * 1.5)
        axes[0].set_xticklabels(metrics_df_reset['Model'], rotation=30, ha='right', fontsize=9)
        axes[0].set_ylabel('Score')
        axes[0].set_title('Model Comparison — All Metrics', fontsize=13, fontweight='bold')
        axes[0].legend(fontsize=9)
        axes[0].set_ylim(0, 1.1)
        axes[0].grid(axis='y', alpha=0.3)

        # AUC-ROC ranking
        colors_rank = ['#27ae60' if i == 0 else '#3498db'
                        for i in range(len(metrics_df))]
        axes[1].barh(metrics_df.index, metrics_df['AUC-ROC'],
                     color=colors_rank, edgecolor='black', alpha=0.85)
        for i, v in enumerate(metrics_df['AUC-ROC']):
            axes[1].text(v + 0.002, i, f'{v:.4f}', va='center', fontsize=9)
        axes[1].set_xlabel('AUC-ROC Score')
        axes[1].set_title('AUC-ROC Ranking', fontsize=13, fontweight='bold')
        axes[1].set_xlim(0, 1.1)
        axes[1].grid(axis='x', alpha=0.3)

        plt.tight_layout()
        if save:
            plt.savefig(f'{self.output_dir}/model_comparison.png', dpi=150)
        plt.close()
        return fig

    def generate_classification_report(self, y_test, y_pred, model_name):
        report = classification_report(
            y_test, y_pred,
            target_names=['No Transaction', 'Transaction'],
            output_dict=True
        )
        report_df = pd.DataFrame(report).transpose()
        print(f"\nClassification Report — {model_name}")
        print("="*55)
        print(classification_report(y_test, y_pred,
              target_names=['No Transaction', 'Transaction']))
        return report_df
