import numpy as np
import pandas as pd
import joblib
import os
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import time
import warnings
warnings.filterwarnings('ignore')


class ModelTrainer:
    def __init__(self, model_dir="models/saved", random_state=42):
        self.model_dir = model_dir
        self.random_state = random_state
        self.results = {}
        os.makedirs(model_dir, exist_ok=True)

    def train_single(self, model, X_train, y_train, X_val, y_val, model_name):
        print(f"\nTraining {model_name}...")
        start = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - start

        y_pred_proba = model.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, y_pred_proba)

        print(f"  Time: {elapsed:.1f}s | Val AUC: {auc:.4f}")

        self.results[model_name] = {
            'model': model,
            'val_auc': auc,
            'train_time': elapsed
        }
        return model, auc

    def train_all(self, models_dict, X_train, y_train, X_val, y_val):
        all_results = {}
        for name, model in models_dict.items():
            try:
                trained_model, auc = self.train_single(
                    model, X_train, y_train, X_val, y_val, name
                )
                all_results[name] = {
                    'model': trained_model,
                    'val_auc': auc
                }
            except Exception as e:
                print(f"  Error training {name}: {e}")

        # Sort by AUC
        sorted_results = dict(sorted(
            all_results.items(),
            key=lambda x: x[1]['val_auc'],
            reverse=True
        ))

        print("\n" + "="*50)
        print("TRAINING RESULTS SUMMARY")
        print("="*50)
        for name, res in sorted_results.items():
            print(f"{name:25s}: AUC = {res['val_auc']:.4f}")

        return sorted_results

    def cross_validate_all(self, models_dict, X, y, cv=5):
        from sklearn.model_selection import cross_val_score
        cv_results = {}
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)

        print(f"\n{cv}-Fold Cross Validation Results:")
        print("="*55)
        for name, model in models_dict.items():
            try:
                scores = cross_val_score(model, X, y, cv=skf,
                                         scoring='roc_auc', n_jobs=-1)
                cv_results[name] = {
                    'mean': scores.mean(),
                    'std': scores.std(),
                    'scores': scores
                }
                print(f"{name:25s}: {scores.mean():.4f} ± {scores.std():.4f}")
            except Exception as e:
                print(f"{name:25s}: Error - {e}")

        return cv_results

    def save_model(self, model, model_name):
        path = os.path.join(self.model_dir, f"{model_name.replace(' ', '_').lower()}.pkl")
        joblib.dump(model, path)
        print(f"Saved: {path}")
        return path

    def load_model(self, model_name):
        path = os.path.join(self.model_dir, f"{model_name.replace(' ', '_').lower()}.pkl")
        if os.path.exists(path):
            return joblib.load(path)
        raise FileNotFoundError(f"Model not found: {path}")

    def save_best_model(self, results):
        best_name = max(results, key=lambda x: results[x]['val_auc'])
        best_model = results[best_name]['model']
        path = self.save_model(best_model, 'best_model')
        print(f"\nBest model: {best_name} (AUC={results[best_name]['val_auc']:.4f})")
        return best_name, best_model, path
