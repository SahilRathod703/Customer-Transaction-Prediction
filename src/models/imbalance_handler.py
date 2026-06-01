import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, ADASYN
import warnings
warnings.filterwarnings('ignore')


class ImbalanceHandler:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.methods = {
            'original': None,
            'smote': SMOTE(random_state=random_state, k_neighbors=5),
            'adasyn': ADASYN(random_state=random_state)
        }

    def apply(self, X, y, method='smote'):
        print(f"\nApplying {method.upper()}...")
        print(f"Before: Class 0={sum(y==0)}, Class 1={sum(y==1)}")

        if method == 'original':
            print("Using original data (no resampling)")
            return X, y

        resampler = self.methods.get(method)
        if resampler is None:
            print(f"Unknown method: {method}, using original")
            return X, y

        try:
            X_res, y_res = resampler.fit_resample(X, y)
            print(f"After:  Class 0={sum(y_res==0)}, Class 1={sum(y_res==1)}")
            return X_res, y_res
        except Exception as e:
            print(f"Error applying {method}: {e}. Using original data.")
            return X, y

    def compare_methods(self, X, y, model, methods=None):
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        if methods is None:
            methods = ['original', 'smote', 'adasyn']

        results = {}
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)

        for method in methods:
            X_res, y_res = self.apply(X, y, method)
            scores = cross_val_score(model, X_res, y_res,
                                     cv=skf, scoring='roc_auc', n_jobs=-1)
            results[method] = {
                'mean_auc': scores.mean(),
                'std_auc': scores.std(),
                'scores': scores
            }
            print(f"{method:10s}: AUC = {scores.mean():.4f} ± {scores.std():.4f}")

        return results
