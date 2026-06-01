import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                               StackingClassifier, VotingClassifier)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

try:
    from catboost import CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("CatBoost not available")


class ModelBuilder:
    def __init__(self, config=None, random_state=42):
        self.config = config
        self.random_state = random_state
        self.models = {}
        self._build_all_models()

    def _build_all_models(self):
        self.models['Logistic Regression'] = LogisticRegression(
            C=1.0, max_iter=1000, random_state=self.random_state,
            class_weight='balanced'
        )
        self.models['Random Forest'] = RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_split=5,
            random_state=self.random_state, n_jobs=-1,
            class_weight='balanced'
        )
        self.models['Extra Trees'] = ExtraTreesClassifier(
            n_estimators=200, max_depth=8,
            random_state=self.random_state, n_jobs=-1,
            class_weight='balanced'
        )
        self.models['XGBoost'] = xgb.XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=self.random_state,
            scale_pos_weight=9,
            eval_metric='auc', verbosity=0
        )
        self.models['LightGBM'] = lgb.LGBMClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.05,
            num_leaves=31, random_state=self.random_state,
            n_jobs=-1, verbose=-1,
            class_weight='balanced'
        )
        if CATBOOST_AVAILABLE:
            self.models['CatBoost'] = CatBoostClassifier(
                iterations=200, depth=6, learning_rate=0.05,
                random_state=self.random_state, verbose=0,
                auto_class_weights='Balanced'
            )

        # Stacking Classifier
        estimators = [
            ('xgb', xgb.XGBClassifier(n_estimators=100, max_depth=4,
                                        learning_rate=0.05, verbosity=0,
                                        random_state=self.random_state)),
            ('lgb', lgb.LGBMClassifier(n_estimators=100, max_depth=4,
                                         learning_rate=0.05, verbose=-1,
                                         random_state=self.random_state)),
            ('et', ExtraTreesClassifier(n_estimators=100, random_state=self.random_state))
        ]
        self.models['Stacking'] = StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(C=1.0, random_state=self.random_state),
            cv=3, n_jobs=-1
        )

        # Voting Classifier
        voting_estimators = [
            ('xgb', xgb.XGBClassifier(n_estimators=100, max_depth=4,
                                        learning_rate=0.05, verbosity=0,
                                        random_state=self.random_state)),
            ('lgb', lgb.LGBMClassifier(n_estimators=100, max_depth=4,
                                         learning_rate=0.05, verbose=-1,
                                         random_state=self.random_state)),
            ('rf', RandomForestClassifier(n_estimators=100,
                                           random_state=self.random_state))
        ]
        self.models['Voting'] = VotingClassifier(
            estimators=voting_estimators,
            voting='soft', n_jobs=-1
        )

        print(f"Built {len(self.models)} models: {list(self.models.keys())}")

    def get_model(self, name):
        return self.models.get(name)

    def get_all_models(self):
        return self.models

    def cross_validate_model(self, model, X, y, cv=5, scoring='roc_auc'):
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        scores = cross_val_score(model, X, y, cv=skf, scoring=scoring, n_jobs=-1)
        return scores

    def get_feature_importance(self, model, feature_names):
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
            fi_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importance
            }).sort_values('Importance', ascending=False)
            return fi_df
        elif hasattr(model, 'coef_'):
            importance = np.abs(model.coef_[0])
            fi_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importance
            }).sort_values('Importance', ascending=False)
            return fi_df
        return None
