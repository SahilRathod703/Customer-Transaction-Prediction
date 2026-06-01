import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
import os
import warnings
warnings.filterwarnings('ignore')


class SHAPExplainer:
    def __init__(self, output_dir="reports/figures"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.explainer = None
        self.shap_values = None

    def create_explainer(self, model, X_background, model_name=""):
        print(f"\nCreating SHAP explainer for {model_name}...")
        try:
            if hasattr(model, 'predict_proba'):
                try:
                    self.explainer = shap.TreeExplainer(model)
                    print("Using TreeExplainer")
                except Exception:
                    background = shap.sample(X_background, min(100, len(X_background)))
                    self.explainer = shap.KernelExplainer(
                        model.predict_proba, background
                    )
                    print("Using KernelExplainer")
            return self.explainer
        except Exception as e:
            print(f"Error creating explainer: {e}")
            return None

    def compute_shap_values(self, X, sample_size=500):
        if self.explainer is None:
            print("No explainer available")
            return None
        X_sample = X[:min(sample_size, len(X))]
        print(f"Computing SHAP values for {len(X_sample)} samples...")
        try:
            self.shap_values = self.explainer.shap_values(X_sample)
            if isinstance(self.shap_values, list):
                self.shap_values = self.shap_values[1]
            print("SHAP values computed ✓")
            return self.shap_values, X_sample
        except Exception as e:
            print(f"Error computing SHAP values: {e}")
            return None

    def plot_summary(self, shap_values, X_sample, feature_names, save=True):
        try:
            if isinstance(X_sample, np.ndarray):
                X_df = pd.DataFrame(X_sample, columns=feature_names)
            else:
                X_df = X_sample

            fig, ax = plt.subplots(figsize=(10, 12))
            shap.summary_plot(shap_values, X_df, show=False, max_display=20)
            plt.title('SHAP Feature Importance', fontsize=14, fontweight='bold')
            plt.tight_layout()
            if save:
                plt.savefig(f'{self.output_dir}/shap_summary.png', dpi=150, bbox_inches='tight')
            plt.close()
            print("SHAP summary plot saved ✓")
        except Exception as e:
            print(f"Error plotting SHAP summary: {e}")

    def plot_feature_importance(self, shap_values, feature_names, top_n=20, save=True):
        try:
            mean_abs_shap = np.abs(shap_values).mean(axis=0)
            fi_df = pd.DataFrame({
                'Feature': feature_names,
                'SHAP Importance': mean_abs_shap
            }).sort_values('SHAP Importance', ascending=False).head(top_n)

            fig, ax = plt.subplots(figsize=(10, 8))
            colors = ['#e74c3c' if i == 0 else '#3498db' for i in range(len(fi_df))]
            ax.barh(fi_df['Feature'], fi_df['SHAP Importance'],
                    color=colors, edgecolor='black', alpha=0.85)
            ax.set_xlabel('Mean |SHAP Value|', fontsize=12)
            ax.set_title(f'Top {top_n} Features by SHAP Importance', fontsize=14, fontweight='bold')
            ax.invert_yaxis()
            ax.grid(axis='x', alpha=0.3)
            plt.tight_layout()
            if save:
                plt.savefig(f'{self.output_dir}/shap_feature_importance.png', dpi=150)
            plt.close()
            return fi_df
        except Exception as e:
            print(f"Error plotting SHAP importance: {e}")
            return None

    def get_business_interpretation(self, shap_values, feature_names, top_n=10):
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        top_features = pd.DataFrame({
            'Feature': feature_names,
            'Impact': mean_abs_shap
        }).sort_values('Impact', ascending=False).head(top_n)

        print("\n" + "="*55)
        print("BUSINESS INTERPRETATION — TOP PREDICTIVE FEATURES")
        print("="*55)
        for i, row in top_features.iterrows():
            print(f"  {row['Feature']:20s}: Impact Score = {row['Impact']:.4f}")
        print("\nInsight: Features with higher SHAP values have greater")
        print("influence on the model's transaction prediction.")
        return top_features
