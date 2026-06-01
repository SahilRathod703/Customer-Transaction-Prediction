import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.feature_selection import VarianceThreshold
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


class DataProcessor:
    def __init__(self, config=None):
        self.config = config
        self.scaler = None
        self.variance_selector = None
        self.selected_features = None
        self.feature_stats = {}

    def load_data(self, train_path, test_path=None):
        train_df = pd.read_csv(train_path)
        print(f"Train shape: {train_df.shape}")
        if test_path:
            test_df = pd.read_csv(test_path)
            print(f"Test shape: {test_df.shape}")
            return train_df, test_df
        return train_df

    def analyze_missing_values(self, df):
        missing = df.isnull().sum()
        missing_pct = (missing / len(df)) * 100
        missing_df = pd.DataFrame({
            'Missing Count': missing,
            'Missing %': missing_pct
        }).sort_values('Missing %', ascending=False)
        missing_df = missing_df[missing_df['Missing Count'] > 0]
        print(f"\nMissing Values Summary:")
        print(f"Total columns with missing values: {len(missing_df)}")
        if len(missing_df) > 0:
            print(missing_df.head(10))
        else:
            print("No missing values found!")
        return missing_df

    def analyze_outliers(self, df, method='iqr', threshold=3.0):
        feature_cols = [c for c in df.columns if c.startswith('var_')]
        outlier_counts = {}
        for col in feature_cols[:20]:  # Sample first 20
            if method == 'iqr':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                outliers = ((df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)).sum()
            else:
                z_scores = np.abs(stats.zscore(df[col].dropna()))
                outliers = (z_scores > threshold).sum()
            outlier_counts[col] = outliers
        outlier_df = pd.DataFrame.from_dict(
            outlier_counts, orient='index', columns=['Outlier Count']
        ).sort_values('Outlier Count', ascending=False)
        print(f"\nOutlier Analysis (top 10 features):")
        print(outlier_df.head(10))
        return outlier_df

    def analyze_correlation(self, df, threshold=0.95):
        feature_cols = [c for c in df.columns if c.startswith('var_')]
        corr_matrix = df[feature_cols[:50]].corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        high_corr = [(col, upper[col][upper[col] > threshold].index.tolist())
                     for col in upper.columns if any(upper[col] > threshold)]
        print(f"\nHigh Correlation Pairs (threshold={threshold}):")
        print(f"Found {len(high_corr)} features with high correlation")
        return corr_matrix, high_corr

    def analyze_class_distribution(self, df, target_col='target'):
        dist = df[target_col].value_counts()
        pct = df[target_col].value_counts(normalize=True) * 100
        print(f"\nClass Distribution:")
        print(f"Class 0 (No Transaction): {dist[0]} ({pct[0]:.1f}%)")
        print(f"Class 1 (Transaction):    {dist[1]} ({pct[1]:.1f}%)")
        print(f"Imbalance Ratio: {dist[0]/dist[1]:.1f}:1")
        return dist, pct

    def add_statistical_features(self, df):
        feature_cols = [c for c in df.columns if c.startswith('var_')]
        df = df.copy()
        df['stat_mean'] = df[feature_cols].mean(axis=1)
        df['stat_std'] = df[feature_cols].std(axis=1)
        df['stat_min'] = df[feature_cols].min(axis=1)
        df['stat_max'] = df[feature_cols].max(axis=1)
        df['stat_range'] = df['stat_max'] - df['stat_min']
        df['stat_median'] = df[feature_cols].median(axis=1)
        df['stat_skew'] = df[feature_cols].skew(axis=1)
        df['stat_kurtosis'] = df[feature_cols].kurtosis(axis=1)
        df['stat_q25'] = df[feature_cols].quantile(0.25, axis=1)
        df['stat_q75'] = df[feature_cols].quantile(0.75, axis=1)
        df['stat_iqr'] = df['stat_q75'] - df['stat_q25']
        df['stat_positive_count'] = (df[feature_cols] > 0).sum(axis=1)
        df['stat_negative_count'] = (df[feature_cols] < 0).sum(axis=1)
        df['stat_zero_count'] = (df[feature_cols] == 0).sum(axis=1)
        print(f"\nAdded 14 statistical features")
        return df

    def apply_variance_threshold(self, X_train, X_test=None, threshold=0.01):
        selector = VarianceThreshold(threshold=threshold)
        X_train_selected = selector.fit_transform(X_train)
        self.variance_selector = selector
        n_removed = X_train.shape[1] - X_train_selected.shape[1]
        print(f"\nVariance Threshold: Removed {n_removed} low-variance features")
        print(f"Remaining features: {X_train_selected.shape[1]}")
        if X_test is not None:
            X_test_selected = selector.transform(X_test)
            return X_train_selected, X_test_selected, selector
        return X_train_selected, selector

    def scale_features(self, X_train, X_test=None, method='standard'):
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        elif method == 'robust':
            scaler = RobustScaler()
        else:
            scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(X_train)
        self.scaler = scaler
        print(f"\nApplied {method} scaling")
        if X_test is not None:
            X_test_scaled = scaler.transform(X_test)
            return X_train_scaled, X_test_scaled, scaler
        return X_train_scaled, scaler

    def get_feature_summary(self, df):
        feature_cols = [c for c in df.columns if c.startswith('var_')]
        summary = df[feature_cols].describe().T
        summary['skewness'] = df[feature_cols].skew()
        summary['kurtosis'] = df[feature_cols].kurtosis()
        return summary
