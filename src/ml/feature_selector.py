"""
Feature Selection Module
Advanced feature selection techniques for time-series forecasting.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple, Union
import logging
from enum import Enum
import warnings
warnings.filterwarnings('ignore')

# ML imports
try:
    from sklearn.feature_selection import (
        SelectKBest, SelectPercentile, RFE, RFECV,
        f_regression, mutual_info_regression, chi2
    )
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LassoCV, RidgeCV
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import TimeSeriesSplit
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# Statistical imports
try:
    from scipy.stats import pearsonr, spearmanr
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

logger = logging.getLogger(__name__)

class SelectionMethod(Enum):
    """Feature selection methods."""
    CORRELATION = "correlation"
    MUTUAL_INFO = "mutual_info"
    F_REGRESSION = "f_regression"
    RFE = "rfe"
    RFECV = "rfecv"
    LASSO = "lasso"
    RIDGE = "ridge"
    RANDOM_FOREST = "random_forest"
    VARIANCE_THRESHOLD = "variance_threshold"
    UNIVARIATE = "univariate"

class FeatureSelector:
    """Advanced feature selection for time-series data."""
    
    def __init__(
        self,
        method: SelectionMethod = SelectionMethod.CORRELATION,
        max_features: Optional[int] = None,
        threshold: float = 0.1,
        cv_folds: int = 5,
        random_state: int = 42
    ):
        """Initialize feature selector."""
        self.method = method
        self.max_features = max_features
        self.threshold = threshold
        self.cv_folds = cv_folds
        self.random_state = random_state
        
        self.selected_features_: Optional[List[str]] = None
        self.feature_scores_: Optional[pd.DataFrame] = None
        self.selector_: Optional[Any] = None
        
        logger.info(f"FeatureSelector initialized with method: {method.value}")
    
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        feature_names: Optional[List[str]] = None
    ) -> 'FeatureSelector':
        """Fit the feature selector."""
        
        if feature_names is None:
            feature_names = list(X.columns)
        
        # Remove any non-numeric columns
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        X_numeric = X[numeric_cols]
        feature_names = [f for f in feature_names if f in numeric_cols]
        
        if self.method == SelectionMethod.CORRELATION:
            self._fit_correlation(X_numeric, y, feature_names)
        
        elif self.method == SelectionMethod.MUTUAL_INFO:
            self._fit_mutual_info(X_numeric, y, feature_names)
        
        elif self.method == SelectionMethod.F_REGRESSION:
            self._fit_f_regression(X_numeric, y, feature_names)
        
        elif self.method == SelectionMethod.RFE:
            self._fit_rfe(X_numeric, y, feature_names)
        
        elif self.method == SelectionMethod.RFECV:
            self._fit_rfecv(X_numeric, y, feature_names)
        
        elif self.method == SelectionMethod.LASSO:
            self._fit_lasso(X_numeric, y, feature_names)
        
        elif self.method == SelectionMethod.RIDGE:
            self._fit_ridge(X_numeric, y, feature_names)
        
        elif self.method == SelectionMethod.RANDOM_FOREST:
            self._fit_random_forest(X_numeric, y, feature_names)
        
        elif self.method == SelectionMethod.VARIANCE_THRESHOLD:
            self._fit_variance_threshold(X_numeric, y, feature_names)
        
        elif self.method == SelectionMethod.UNIVARIATE:
            self._fit_univariate(X_numeric, y, feature_names)
        
        else:
            raise ValueError(f"Unsupported selection method: {self.method}")
        
        return self
    
    def _fit_correlation(self, X: pd.DataFrame, y: pd.Series, feature_names: List[str]):
        """Correlation-based feature selection."""
        
        if not SCIPY_AVAILABLE:
            logger.warning("Scipy not available, using pandas correlation")
            correlations = X.corrwith(y).abs()
        else:
            correlations = {}
            for col in X.columns:
                try:
                    corr, _ = pearsonr(X[col].fillna(0), y.fillna(0))
                    correlations[col] = abs(corr)
                except:
                    correlations[col] = 0.0
            correlations = pd.Series(correlations)
        
        # Sort by correlation strength
        correlations = correlations.sort_values(ascending=False)
        
        # Select features above threshold
        selected = correlations[correlations >= self.threshold]
        
        # Limit to max_features if specified
        if self.max_features and len(selected) > self.max_features:
            selected = selected.head(self.max_features)
        
        self.selected_features_ = list(selected.index)
        self.feature_scores_ = pd.DataFrame({
            'feature': correlations.index,
            'score': correlations.values
        })
    
    def _fit_mutual_info(self, X: pd.DataFrame, y: pd.Series, feature_names: List[str]):
        """Mutual information-based feature selection."""
        
        if not SKLEARN_AVAILABLE:
            raise ImportError("Scikit-learn required for mutual information")
        
        # Handle missing values
        X_filled = X.fillna(0)
        y_filled = y.fillna(y.mean())
        
        # Calculate mutual information
        mi_scores = mutual_info_regression(X_filled, y_filled, random_state=self.random_state)
        
        # Create scores DataFrame
        scores_df = pd.DataFrame({
            'feature': feature_names,
            'score': mi_scores
        }).sort_values('score', ascending=False)
        
        # Select features above threshold
        selected = scores_df[scores_df['score'] >= self.threshold]
        
        # Limit to max_features if specified
        if self.max_features and len(selected) > self.max_features:
            selected = selected.head(self.max_features)
        
        self.selected_features_ = list(selected['feature'])
        self.feature_scores_ = scores_df
    
    def _fit_f_regression(self, X: pd.DataFrame, y: pd.Series, feature_names: List[str]):
        """F-regression based feature selection."""
        
        if not SKLEARN_AVAILABLE:
            raise ImportError("Scikit-learn required for F-regression")
        
        # Handle missing values
        X_filled = X.fillna(0)
        y_filled = y.fillna(y.mean())
        
        # Calculate F-scores
        f_scores, p_values = f_regression(X_filled, y_filled)
        
        # Create scores DataFrame
        scores_df = pd.DataFrame({
            'feature': feature_names,
            'f_score': f_scores,
            'p_value': p_values,
            'score': f_scores  # Use F-score as main score
        }).sort_values('score', ascending=False)
        
        # Select features with significant p-values and high F-scores
        selected = scores_df[
            (scores_df['p_value'] <= 0.05) & 
            (scores_df['score'] >= scores_df['score'].quantile(1 - self.threshold))
        ]
        
        # Limit to max_features if specified
        if self.max_features and len(selected) > self.max_features:
            selected = selected.head(self.max_features)
        
        self.selected_features_ = list(selected['feature'])
        self.feature_scores_ = scores_df
    
    def _fit_rfe(self, X: pd.DataFrame, y: pd.Series, feature_names: List[str]):
        """Recursive Feature Elimination."""
        
        if not SKLEARN_AVAILABLE:
            raise ImportError("Scikit-learn required for RFE")
        
        # Handle missing values
        X_filled = X.fillna(0)
        y_filled = y.fillna(y.mean())
        
        # Determine number of features to select
        n_features = self.max_features or max(1, int(len(feature_names) * (1 - self.threshold)))
        
        # Use RandomForest as base estimator
        estimator = RandomForestRegressor(
            n_estimators=50,
            random_state=self.random_state
        )
        
        # Perform RFE
        self.selector_ = RFE(estimator, n_features_to_select=n_features)
        self.selector_.fit(X_filled, y_filled)
        
        # Get selected features
        selected_mask = self.selector_.support_
        self.selected_features_ = [f for f, selected in zip(feature_names, selected_mask) if selected]
        
        # Create scores DataFrame
        rankings = self.selector_.ranking_
        self.feature_scores_ = pd.DataFrame({
            'feature': feature_names,
            'ranking': rankings,
            'selected': selected_mask,
            'score': 1.0 / rankings  # Convert ranking to score
        }).sort_values('score', ascending=False)
    
    def _fit_rfecv(self, X: pd.DataFrame, y: pd.Series, feature_names: List[str]):
        """Recursive Feature Elimination with Cross-Validation."""
        
        if not SKLEARN_AVAILABLE:
            raise ImportError("Scikit-learn required for RFECV")
        
        # Handle missing values
        X_filled = X.fillna(0)
        y_filled = y.fillna(y.mean())
        
        # Use RandomForest as base estimator
        estimator = RandomForestRegressor(
            n_estimators=50,
            random_state=self.random_state
        )
        
        # Setup cross-validation
        cv = TimeSeriesSplit(n_splits=self.cv_folds)
        
        # Perform RFECV
        self.selector_ = RFECV(
            estimator,
            cv=cv,
            scoring='neg_mean_squared_error',
            min_features_to_select=1
        )
        self.selector_.fit(X_filled, y_filled)
        
        # Get selected features
        selected_mask = self.selector_.support_
        self.selected_features_ = [f for f, selected in zip(feature_names, selected_mask) if selected]
        
        # Create scores DataFrame
        rankings = self.selector_.ranking_
        self.feature_scores_ = pd.DataFrame({
            'feature': feature_names,
            'ranking': rankings,
            'selected': selected_mask,
            'score': 1.0 / rankings
        }).sort_values('score', ascending=False)
    
    def _fit_lasso(self, X: pd.DataFrame, y: pd.Series, feature_names: List[str]):
        """LASSO regularization for feature selection."""
        
        if not SKLEARN_AVAILABLE:
            raise ImportError("Scikit-learn required for LASSO")
        
        # Handle missing values and scale data
        X_filled = X.fillna(0)
        y_filled = y.fillna(y.mean())
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_filled)
        
        # Setup cross-validation
        cv = TimeSeriesSplit(n_splits=self.cv_folds)
        
        # Fit LASSO with cross-validation
        self.selector_ = LassoCV(cv=cv, random_state=self.random_state)
        self.selector_.fit(X_scaled, y_filled)
        
        # Get coefficients
        coefficients = np.abs(self.selector_.coef_)
        
        # Select features with non-zero coefficients
        selected_mask = coefficients > self.threshold
        self.selected_features_ = [f for f, selected in zip(feature_names, selected_mask) if selected]
        
        # Create scores DataFrame
        self.feature_scores_ = pd.DataFrame({
            'feature': feature_names,
            'coefficient': self.selector_.coef_,
            'abs_coefficient': coefficients,
            'selected': selected_mask,
            'score': coefficients
        }).sort_values('score', ascending=False)
    
    def _fit_ridge(self, X: pd.DataFrame, y: pd.Series, feature_names: List[str]):
        """Ridge regularization for feature selection."""
        
        if not SKLEARN_AVAILABLE:
            raise ImportError("Scikit-learn required for Ridge")
        
        # Handle missing values and scale data
        X_filled = X.fillna(0)
        y_filled = y.fillna(y.mean())
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_filled)
        
        # Setup cross-validation
        cv = TimeSeriesSplit(n_splits=self.cv_folds)
        
        # Fit Ridge with cross-validation
        self.selector_ = RidgeCV(cv=cv)
        self.selector_.fit(X_scaled, y_filled)
        
        # Get coefficients
        coefficients = np.abs(self.selector_.coef_)
        
        # Select top features based on coefficient magnitude
        n_features = self.max_features or max(1, int(len(feature_names) * (1 - self.threshold)))
        
        # Get indices of top features
        top_indices = np.argsort(coefficients)[-n_features:]
        selected_mask = np.zeros(len(feature_names), dtype=bool)
        selected_mask[top_indices] = True
        
        self.selected_features_ = [f for f, selected in zip(feature_names, selected_mask) if selected]
        
        # Create scores DataFrame
        self.feature_scores_ = pd.DataFrame({
            'feature': feature_names,
            'coefficient': self.selector_.coef_,
            'abs_coefficient': coefficients,
            'selected': selected_mask,
            'score': coefficients
        }).sort_values('score', ascending=False)
    
    def _fit_random_forest(self, X: pd.DataFrame, y: pd.Series, feature_names: List[str]):
        """Random Forest feature importance."""
        
        if not SKLEARN_AVAILABLE:
            raise ImportError("Scikit-learn required for Random Forest")
        
        # Handle missing values
        X_filled = X.fillna(0)
        y_filled = y.fillna(y.mean())
        
        # Train Random Forest
        self.selector_ = RandomForestRegressor(
            n_estimators=100,
            random_state=self.random_state
        )
        self.selector_.fit(X_filled, y_filled)
        
        # Get feature importances
        importances = self.selector_.feature_importances_
        
        # Select features above threshold
        selected_mask = importances >= self.threshold
        
        # If max_features specified, select top features
        if self.max_features:
            top_indices = np.argsort(importances)[-self.max_features:]
            selected_mask = np.zeros(len(feature_names), dtype=bool)
            selected_mask[top_indices] = True
        
        self.selected_features_ = [f for f, selected in zip(feature_names, selected_mask) if selected]
        
        # Create scores DataFrame
        self.feature_scores_ = pd.DataFrame({
            'feature': feature_names,
            'importance': importances,
            'selected': selected_mask,
            'score': importances
        }).sort_values('score', ascending=False)
    
    def _fit_variance_threshold(self, X: pd.DataFrame, y: pd.Series, feature_names: List[str]):
        """Variance threshold feature selection."""
        
        if not SKLEARN_AVAILABLE:
            raise ImportError("Scikit-learn required for variance threshold")
        
        from sklearn.feature_selection import VarianceThreshold
        
        # Handle missing values
        X_filled = X.fillna(0)
        
        # Apply variance threshold
        self.selector_ = VarianceThreshold(threshold=self.threshold)
        X_selected = self.selector_.fit_transform(X_filled)
        
        # Get selected features
        selected_mask = self.selector_.get_support()
        self.selected_features_ = [f for f, selected in zip(feature_names, selected_mask) if selected]
        
        # Calculate variances
        variances = np.var(X_filled, axis=0)
        
        # Create scores DataFrame
        self.feature_scores_ = pd.DataFrame({
            'feature': feature_names,
            'variance': variances,
            'selected': selected_mask,
            'score': variances
        }).sort_values('score', ascending=False)
    
    def _fit_univariate(self, X: pd.DataFrame, y: pd.Series, feature_names: List[str]):
        """Univariate statistical feature selection."""
        
        if not SKLEARN_AVAILABLE:
            raise ImportError("Scikit-learn required for univariate selection")
        
        # Handle missing values
        X_filled = X.fillna(0)
        y_filled = y.fillna(y.mean())
        
        # Determine number of features to select
        k = self.max_features or max(1, int(len(feature_names) * (1 - self.threshold)))
        
        # Use SelectKBest with f_regression
        self.selector_ = SelectKBest(score_func=f_regression, k=k)
        X_selected = self.selector_.fit_transform(X_filled, y_filled)
        
        # Get selected features
        selected_mask = self.selector_.get_support()
        self.selected_features_ = [f for f, selected in zip(feature_names, selected_mask) if selected]
        
        # Get scores
        scores = self.selector_.scores_
        
        # Create scores DataFrame
        self.feature_scores_ = pd.DataFrame({
            'feature': feature_names,
            'f_score': scores,
            'selected': selected_mask,
            'score': scores
        }).sort_values('score', ascending=False)
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform data to selected features."""
        
        if self.selected_features_ is None:
            raise ValueError("FeatureSelector must be fitted before transform")
        
        return X[self.selected_features_]
    
    def fit_transform(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        feature_names: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Fit selector and transform data."""
        
        self.fit(X, y, feature_names)
        return self.transform(X)
    
    def get_feature_scores(self) -> pd.DataFrame:
        """Get feature scores DataFrame."""
        
        if self.feature_scores_ is None:
            raise ValueError("FeatureSelector must be fitted first")
        
        return self.feature_scores_.copy()
    
    def get_selected_features(self) -> List[str]:
        """Get list of selected features."""
        
        if self.selected_features_ is None:
            raise ValueError("FeatureSelector must be fitted first")
        
        return self.selected_features_.copy()


def create_feature_selector(
    method: SelectionMethod = SelectionMethod.CORRELATION,
    max_features: Optional[int] = None,
    threshold: float = 0.1,
    **kwargs
) -> FeatureSelector:
    """Create a feature selector with common settings."""
    
    return FeatureSelector(
        method=method,
        max_features=max_features,
        threshold=threshold,
        **kwargs
    )


def compare_feature_selection_methods(
    X: pd.DataFrame,
    y: pd.Series,
    methods: Optional[List[SelectionMethod]] = None,
    max_features: Optional[int] = None
) -> Dict[str, pd.DataFrame]:
    """Compare different feature selection methods."""
    
    if methods is None:
        methods = [
            SelectionMethod.CORRELATION,
            SelectionMethod.RANDOM_FOREST,
            SelectionMethod.LASSO
        ]
    
    results = {}
    
    for method in methods:
        try:
            selector = FeatureSelector(method=method, max_features=max_features)
            selector.fit(X, y)
            results[method.value] = selector.get_feature_scores()
            logger.info(f"✅ {method.value}: {len(selector.get_selected_features())} features selected")
        except Exception as e:
            logger.warning(f"❌ {method.value} failed: {e}")
            continue
    
    return results
