"""
Time-Series Feature Engineering for Weather Data
Extracts and generates features from weather time-series data for machine learning models.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from datetime import datetime, timedelta
from enum import Enum
import logging
from dataclasses import dataclass

from scipy import stats
from scipy.signal import savgol_filter
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class FeatureType(str, Enum):
    """Types of features that can be generated."""
    TEMPORAL = "temporal"
    STATISTICAL = "statistical"
    TREND = "trend"
    SEASONAL = "seasonal"
    LAG = "lag"
    ROLLING = "rolling"
    FOURIER = "fourier"
    INTERACTION = "interaction"
    ANOMALY = "anomaly"


@dataclass
class FeatureConfig:
    """Configuration for feature engineering."""
    lag_periods: List[int] = None
    rolling_windows: List[int] = None
    seasonal_periods: List[int] = None
    fourier_terms: int = 5
    include_interactions: bool = True
    anomaly_threshold: float = 3.0
    scaling_method: str = "standard"  # "standard", "minmax", "robust"
    
    def __post_init__(self):
        if self.lag_periods is None:
            self.lag_periods = [1, 2, 3, 6, 12, 24, 48, 168]  # 1h to 1 week
        if self.rolling_windows is None:
            self.rolling_windows = [3, 6, 12, 24, 48, 168]  # 3h to 1 week
        if self.seasonal_periods is None:
            self.seasonal_periods = [24, 168, 8760]  # Daily, weekly, yearly


class WeatherFeatureEngineer:
    """Advanced feature engineering for weather time-series data."""
    
    def __init__(self, config: FeatureConfig = None):
        """Initialize the feature engineer."""
        self.config = config or FeatureConfig()
        self.scalers = {}
        self.feature_names = []
        self.feature_importance = {}
        
        logger.info("Initialized WeatherFeatureEngineer")
    
    def engineer_features(
        self, 
        df: pd.DataFrame,
        target_column: str = "temperature",
        datetime_column: str = "timestamp"
    ) -> pd.DataFrame:
        """
        Engineer comprehensive features from weather time-series data.
        
        Args:
            df: Input DataFrame with weather data
            target_column: Primary target variable for analysis
            datetime_column: Name of datetime column
            
        Returns:
            DataFrame with engineered features
        """
        logger.info(f"Engineering features for {len(df)} records")
        
        # Prepare data
        df_features = df.copy()
        df_features[datetime_column] = pd.to_datetime(df_features[datetime_column])
        df_features = df_features.sort_values(datetime_column).reset_index(drop=True)
        
        # Generate different types of features
        feature_methods = {
            FeatureType.TEMPORAL: self._create_temporal_features,
            FeatureType.STATISTICAL: self._create_statistical_features,
            FeatureType.TREND: self._create_trend_features,
            FeatureType.SEASONAL: self._create_seasonal_features,
            FeatureType.LAG: self._create_lag_features,
            FeatureType.ROLLING: self._create_rolling_features,
            FeatureType.FOURIER: self._create_fourier_features,
            FeatureType.INTERACTION: self._create_interaction_features,
            FeatureType.ANOMALY: self._create_anomaly_features
        }
        
        # Apply each feature engineering method
        for feature_type, method in feature_methods.items():
            try:
                logger.debug(f"Creating {feature_type.value} features")
                df_features = method(df_features, target_column, datetime_column)
            except Exception as e:
                logger.error(f"Error creating {feature_type.value} features: {e}")
                continue
        
        # Store feature names
        original_columns = set(df.columns)
        self.feature_names = [col for col in df_features.columns if col not in original_columns]
        
        logger.info(f"Generated {len(self.feature_names)} new features")
        return df_features
    
    def _create_temporal_features(
        self, 
        df: pd.DataFrame, 
        target_col: str, 
        datetime_col: str
    ) -> pd.DataFrame:
        """Create time-based features."""
        df = df.copy()
        dt = df[datetime_col]
        
        # Basic temporal features
        df['hour'] = dt.dt.hour
        df['day_of_week'] = dt.dt.dayofweek
        df['day_of_month'] = dt.dt.day
        df['day_of_year'] = dt.dt.dayofyear
        df['week_of_year'] = dt.dt.isocalendar().week
        df['month'] = dt.dt.month
        df['quarter'] = dt.dt.quarter
        df['year'] = dt.dt.year
        
        # Cyclical encoding for better ML performance
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        df['day_of_year_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365.25)
        df['day_of_year_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365.25)
        
        # Time-based indicators
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_night'] = ((df['hour'] <= 6) | (df['hour'] >= 20)).astype(int)
        df['is_morning'] = ((df['hour'] >= 6) & (df['hour'] < 12)).astype(int)
        df['is_afternoon'] = ((df['hour'] >= 12) & (df['hour'] < 18)).astype(int)
        df['is_evening'] = ((df['hour'] >= 18) & (df['hour'] < 20)).astype(int)
        
        # Season indicators
        df['is_spring'] = df['month'].isin([3, 4, 5]).astype(int)
        df['is_summer'] = df['month'].isin([6, 7, 8]).astype(int)
        df['is_autumn'] = df['month'].isin([9, 10, 11]).astype(int)
        df['is_winter'] = df['month'].isin([12, 1, 2]).astype(int)
        
        return df
    
    def _create_statistical_features(
        self, 
        df: pd.DataFrame, 
        target_col: str, 
        datetime_col: str
    ) -> pd.DataFrame:
        """Create statistical features from target variable."""
        df = df.copy()
        
        if target_col not in df.columns:
            return df
        
        target_series = df[target_col].fillna(method='ffill').fillna(method='bfill')
        
        # Basic statistics over different windows
        for window in [24, 48, 168]:  # 1 day, 2 days, 1 week
            if len(df) >= window:
                # Rolling statistics
                df[f'{target_col}_mean_{window}h'] = target_series.rolling(window, min_periods=1).mean()
                df[f'{target_col}_std_{window}h'] = target_series.rolling(window, min_periods=1).std()
                df[f'{target_col}_min_{window}h'] = target_series.rolling(window, min_periods=1).min()
                df[f'{target_col}_max_{window}h'] = target_series.rolling(window, min_periods=1).max()
                df[f'{target_col}_median_{window}h'] = target_series.rolling(window, min_periods=1).median()
                df[f'{target_col}_skew_{window}h'] = target_series.rolling(window, min_periods=3).skew()
                df[f'{target_col}_kurt_{window}h'] = target_series.rolling(window, min_periods=4).kurtosis()
                
                # Quantiles
                df[f'{target_col}_q25_{window}h'] = target_series.rolling(window, min_periods=1).quantile(0.25)
                df[f'{target_col}_q75_{window}h'] = target_series.rolling(window, min_periods=1).quantile(0.75)
                df[f'{target_col}_iqr_{window}h'] = (
                    df[f'{target_col}_q75_{window}h'] - df[f'{target_col}_q25_{window}h']
                )
                
                # Range features
                df[f'{target_col}_range_{window}h'] = (
                    df[f'{target_col}_max_{window}h'] - df[f'{target_col}_min_{window}h']
                )
        
        return df
    
    def _create_trend_features(
        self, 
        df: pd.DataFrame, 
        target_col: str, 
        datetime_col: str
    ) -> pd.DataFrame:
        """Create trend-based features."""
        df = df.copy()
        
        if target_col not in df.columns or len(df) < 3:
            return df
        
        target_series = df[target_col].fillna(method='ffill').fillna(method='bfill')
        
        # Simple differences
        df[f'{target_col}_diff_1h'] = target_series.diff(1)
        df[f'{target_col}_diff_24h'] = target_series.diff(24) if len(df) >= 24 else np.nan
        df[f'{target_col}_diff_168h'] = target_series.diff(168) if len(df) >= 168 else np.nan
        
        # Percentage changes
        df[f'{target_col}_pct_change_1h'] = target_series.pct_change(1)
        df[f'{target_col}_pct_change_24h'] = target_series.pct_change(24) if len(df) >= 24 else np.nan
        
        # Trend indicators using linear regression slope
        for window in [12, 24, 48]:
            if len(df) >= window:
                slopes = []
                for i in range(len(df)):
                    start_idx = max(0, i - window + 1)
                    end_idx = i + 1
                    if end_idx - start_idx >= 3:
                        y = target_series.iloc[start_idx:end_idx].values
                        x = np.arange(len(y))
                        if not np.isnan(y).all():
                            slope, _, _, _, _ = stats.linregress(x, y)
                            slopes.append(slope)
                        else:
                            slopes.append(np.nan)
                    else:
                        slopes.append(np.nan)
                
                df[f'{target_col}_trend_slope_{window}h'] = slopes
        
        # Smooth trend using Savitzky-Golay filter
        if len(df) >= 25:  # Minimum window size for filter
            try:
                smoothed = savgol_filter(target_series.fillna(target_series.mean()), 
                                       window_length=min(25, len(df) // 4 * 2 + 1), 
                                       polyorder=3)
                df[f'{target_col}_smooth_trend'] = smoothed
                df[f'{target_col}_detrended'] = target_series - smoothed
            except Exception as e:
                logger.debug(f"Could not apply Savitzky-Golay filter: {e}")
        
        return df
    
    def _create_seasonal_features(
        self, 
        df: pd.DataFrame, 
        target_col: str, 
        datetime_col: str
    ) -> pd.DataFrame:
        """Create seasonal decomposition features."""
        df = df.copy()
        
        if target_col not in df.columns:
            return df
        
        # Seasonal differences
        for period in self.config.seasonal_periods:
            if len(df) >= period:
                df[f'{target_col}_seasonal_diff_{period}'] = df[target_col].diff(period)
        
        # Moving averages for seasonal patterns
        if len(df) >= 24:
            df[f'{target_col}_seasonal_ma_24h'] = df[target_col].rolling(24, center=True).mean()
        if len(df) >= 168:
            df[f'{target_col}_seasonal_ma_168h'] = df[target_col].rolling(168, center=True).mean()
        
        # Hour-of-day seasonal patterns
        hourly_means = df.groupby(df[datetime_col].dt.hour)[target_col].transform('mean')
        df[f'{target_col}_hourly_seasonal'] = hourly_means
        df[f'{target_col}_hourly_residual'] = df[target_col] - hourly_means
        
        # Day-of-week seasonal patterns
        daily_means = df.groupby(df[datetime_col].dt.dayofweek)[target_col].transform('mean')
        df[f'{target_col}_daily_seasonal'] = daily_means
        df[f'{target_col}_daily_residual'] = df[target_col] - daily_means
        
        return df
    
    def _create_lag_features(
        self, 
        df: pd.DataFrame, 
        target_col: str, 
        datetime_col: str
    ) -> pd.DataFrame:
        """Create lagged features."""
        df = df.copy()
        
        if target_col not in df.columns:
            return df
        
        # Create lag features
        for lag in self.config.lag_periods:
            if len(df) > lag:
                df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
        
        # Create lag features for other weather variables
        weather_cols = ['humidity', 'pressure', 'wind_speed', 'visibility']
        for col in weather_cols:
            if col in df.columns:
                for lag in [1, 6, 12, 24]:  # Shorter lags for other variables
                    if len(df) > lag:
                        df[f'{col}_lag_{lag}'] = df[col].shift(lag)
        
        return df
    
    def _create_rolling_features(
        self, 
        df: pd.DataFrame, 
        target_col: str, 
        datetime_col: str
    ) -> pd.DataFrame:
        """Create rolling window features."""
        df = df.copy()
        
        if target_col not in df.columns:
            return df
        
        target_series = df[target_col].fillna(method='ffill').fillna(method='bfill')
        
        for window in self.config.rolling_windows:
            if len(df) >= window:
                # Rolling aggregations
                rolling = target_series.rolling(window, min_periods=1)
                df[f'{target_col}_roll_mean_{window}'] = rolling.mean()
                df[f'{target_col}_roll_std_{window}'] = rolling.std()
                df[f'{target_col}_roll_min_{window}'] = rolling.min()
                df[f'{target_col}_roll_max_{window}'] = rolling.max()
                
                # Rolling z-score
                roll_mean = rolling.mean()
                roll_std = rolling.std()
                df[f'{target_col}_roll_zscore_{window}'] = (target_series - roll_mean) / roll_std
                
                # Expansion features (cumulative)
                expanding = target_series.expanding(min_periods=1)
                df[f'{target_col}_expanding_mean'] = expanding.mean()
                df[f'{target_col}_expanding_std'] = expanding.std()
        
        return df
    
    def _create_fourier_features(
        self, 
        df: pd.DataFrame, 
        target_col: str, 
        datetime_col: str
    ) -> pd.DataFrame:
        """Create Fourier transform features for periodicity."""
        df = df.copy()
        
        # Create Fourier features for different periods
        dt = df[datetime_col]
        
        # Daily periodicity (24 hours)
        for i in range(1, self.config.fourier_terms + 1):
            df[f'fourier_daily_sin_{i}'] = np.sin(2 * np.pi * i * dt.dt.hour / 24)
            df[f'fourier_daily_cos_{i}'] = np.cos(2 * np.pi * i * dt.dt.hour / 24)
        
        # Weekly periodicity (7 days)
        for i in range(1, min(4, self.config.fourier_terms + 1)):  # Fewer terms for weekly
            df[f'fourier_weekly_sin_{i}'] = np.sin(2 * np.pi * i * dt.dt.dayofweek / 7)
            df[f'fourier_weekly_cos_{i}'] = np.cos(2 * np.pi * i * dt.dt.dayofweek / 7)
        
        # Yearly periodicity (365.25 days)
        for i in range(1, min(3, self.config.fourier_terms + 1)):  # Fewer terms for yearly
            df[f'fourier_yearly_sin_{i}'] = np.sin(2 * np.pi * i * dt.dt.dayofyear / 365.25)
            df[f'fourier_yearly_cos_{i}'] = np.cos(2 * np.pi * i * dt.dt.dayofyear / 365.25)
        
        return df
    
    def _create_interaction_features(
        self, 
        df: pd.DataFrame, 
        target_col: str, 
        datetime_col: str
    ) -> pd.DataFrame:
        """Create interaction features between variables."""
        if not self.config.include_interactions:
            return df
        
        df = df.copy()
        
        # Weather variable interactions
        weather_vars = ['humidity', 'pressure', 'wind_speed', 'visibility']
        available_vars = [var for var in weather_vars if var in df.columns]
        
        # Create interactions between weather variables
        for i, var1 in enumerate(available_vars):
            for var2 in available_vars[i+1:]:
                # Multiplicative interaction
                df[f'{var1}_x_{var2}'] = df[var1] * df[var2]
                
                # Ratio interaction (avoid division by zero)
                df[f'{var1}_div_{var2}'] = df[var1] / (df[var2] + 1e-6)
        
        # Time-weather interactions
        if 'hour' in df.columns:
            for var in available_vars:
                if var in df.columns:
                    df[f'{var}_hour_interaction'] = df[var] * df['hour']
        
        # Seasonal-weather interactions
        seasons = ['is_spring', 'is_summer', 'is_autumn', 'is_winter']
        for season in seasons:
            if season in df.columns:
                for var in available_vars:
                    if var in df.columns:
                        df[f'{var}_{season}_interaction'] = df[var] * df[season]
        
        return df
    
    def _create_anomaly_features(
        self, 
        df: pd.DataFrame, 
        target_col: str, 
        datetime_col: str
    ) -> pd.DataFrame:
        """Create anomaly detection features."""
        df = df.copy()
        
        if target_col not in df.columns:
            return df
        
        target_series = df[target_col].fillna(method='ffill').fillna(method='bfill')
        
        # Z-score based anomalies
        for window in [24, 168]:  # Daily and weekly windows
            if len(df) >= window:
                rolling_mean = target_series.rolling(window, min_periods=1).mean()
                rolling_std = target_series.rolling(window, min_periods=1).std()
                z_scores = (target_series - rolling_mean) / (rolling_std + 1e-6)
                
                df[f'{target_col}_zscore_{window}h'] = z_scores
                df[f'{target_col}_anomaly_{window}h'] = (
                    np.abs(z_scores) > self.config.anomaly_threshold
                ).astype(int)
        
        # IQR-based anomalies
        for window in [24, 168]:
            if len(df) >= window:
                rolling_q25 = target_series.rolling(window, min_periods=1).quantile(0.25)
                rolling_q75 = target_series.rolling(window, min_periods=1).quantile(0.75)
                iqr = rolling_q75 - rolling_q25
                
                lower_bound = rolling_q25 - 1.5 * iqr
                upper_bound = rolling_q75 + 1.5 * iqr
                
                df[f'{target_col}_iqr_anomaly_{window}h'] = (
                    (target_series < lower_bound) | (target_series > upper_bound)
                ).astype(int)
        
        # Moving average deviation
        if len(df) >= 24:
            ma_24 = target_series.rolling(24, min_periods=1).mean()
            df[f'{target_col}_ma_deviation_24h'] = target_series - ma_24
            df[f'{target_col}_ma_deviation_pct_24h'] = (target_series - ma_24) / (ma_24 + 1e-6) * 100
        
        return df
    
    def scale_features(
        self, 
        df: pd.DataFrame, 
        feature_columns: List[str] = None,
        fit: bool = True
    ) -> pd.DataFrame:
        """Scale numerical features."""
        df_scaled = df.copy()
        
        if feature_columns is None:
            # Auto-detect numerical feature columns (exclude original weather data)
            feature_columns = [col for col in self.feature_names 
                             if df[col].dtype in ['int64', 'float64'] and not col.endswith('_anomaly')]
        
        if not feature_columns:
            return df_scaled
        
        # Choose scaler
        if self.config.scaling_method == "standard":
            scaler = StandardScaler()
        elif self.config.scaling_method == "minmax":
            scaler = MinMaxScaler()
        else:  # robust
            from sklearn.preprocessing import RobustScaler
            scaler = RobustScaler()
        
        # Fit and transform or just transform
        if fit:
            df_scaled[feature_columns] = scaler.fit_transform(df[feature_columns].fillna(0))
            self.scalers['features'] = scaler
        else:
            if 'features' in self.scalers:
                df_scaled[feature_columns] = self.scalers['features'].transform(df[feature_columns].fillna(0))
        
        return df_scaled
    
    def select_features(
        self, 
        df: pd.DataFrame, 
        target_col: str,
        method: str = "correlation",
        max_features: int = 50
    ) -> List[str]:
        """Select the most important features."""
        feature_cols = [col for col in self.feature_names if col in df.columns]
        
        if not feature_cols or target_col not in df.columns:
            return feature_cols
        
        # Remove highly correlated features first
        df_features = df[feature_cols].fillna(0)
        
        if method == "correlation":
            # Correlation with target
            correlations = df_features.corrwith(df[target_col]).abs().sort_values(ascending=False)
            selected_features = correlations.head(max_features).index.tolist()
            
        elif method == "variance":
            # Remove low variance features
            variances = df_features.var().sort_values(ascending=False)
            selected_features = variances.head(max_features).index.tolist()
            
        elif method == "mutual_info":
            # Mutual information (requires scikit-learn)
            try:
                from sklearn.feature_selection import mutual_info_regression
                mi_scores = mutual_info_regression(df_features.fillna(0), df[target_col])
                mi_df = pd.DataFrame({'feature': feature_cols, 'mi_score': mi_scores})
                selected_features = mi_df.nlargest(max_features, 'mi_score')['feature'].tolist()
            except ImportError:
                logger.warning("Scikit-learn not available, falling back to correlation")
                return self.select_features(df, target_col, "correlation", max_features)
        
        else:
            selected_features = feature_cols[:max_features]
        
        # Store feature importance
        if method == "correlation":
            importance_scores = df[selected_features].corrwith(df[target_col]).abs()
            self.feature_importance = importance_scores.to_dict()
        
        logger.info(f"Selected {len(selected_features)} features using {method} method")
        return selected_features
    
    def get_feature_summary(self) -> Dict:
        """Get summary of generated features."""
        return {
            "total_features": len(self.feature_names),
            "feature_types": {
                "temporal": len([f for f in self.feature_names if any(t in f for t in ['hour', 'day', 'month', 'season'])]),
                "statistical": len([f for f in self.feature_names if any(t in f for t in ['mean', 'std', 'min', 'max'])]),
                "trend": len([f for f in self.feature_names if any(t in f for t in ['diff', 'slope', 'trend'])]),
                "lag": len([f for f in self.feature_names if 'lag' in f]),
                "rolling": len([f for f in self.feature_names if 'roll' in f]),
                "fourier": len([f for f in self.feature_names if 'fourier' in f]),
                "interaction": len([f for f in self.feature_names if '_x_' in f or '_div_' in f]),
                "anomaly": len([f for f in self.feature_names if 'anomaly' in f or 'zscore' in f])
            },
            "feature_names": self.feature_names,
            "feature_importance": self.feature_importance,
            "config": self.config.__dict__
        }


class WeatherTimeSeriesAnalyzer:
    """Comprehensive time-series analysis for weather data."""
    
    def __init__(self):
        """Initialize the analyzer."""
        self.decomposition_results = {}
        self.stationarity_results = {}
        self.correlation_results = {}
        
        logger.info("Initialized WeatherTimeSeriesAnalyzer")
    
    def analyze_stationarity(
        self, 
        series: pd.Series, 
        method: str = "adf"
    ) -> Dict:
        """Test for stationarity in time series."""
        try:
            if method == "adf":
                from statsmodels.tsa.stattools import adfuller
                result = adfuller(series.dropna())
                
                return {
                    "test": "Augmented Dickey-Fuller",
                    "statistic": result[0],
                    "p_value": result[1],
                    "critical_values": result[4],
                    "is_stationary": result[1] < 0.05,
                    "interpretation": "Stationary" if result[1] < 0.05 else "Non-stationary"
                }
            
            elif method == "kpss":
                from statsmodels.tsa.stattools import kpss
                result = kpss(series.dropna())
                
                return {
                    "test": "KPSS",
                    "statistic": result[0],
                    "p_value": result[1],
                    "critical_values": result[3],
                    "is_stationary": result[1] > 0.05,
                    "interpretation": "Stationary" if result[1] > 0.05 else "Non-stationary"
                }
        
        except Exception as e:
            logger.error(f"Error in stationarity test: {e}")
            return {"error": str(e)}
    
    def decompose_series(
        self, 
        series: pd.Series, 
        period: int = None,
        model: str = "additive"
    ) -> Dict:
        """Perform time series decomposition."""
        try:
            from statsmodels.tsa.seasonal import seasonal_decompose
            
            # Auto-detect period if not provided
            if period is None:
                period = min(len(series) // 2, 24)  # Default to daily cycle
            
            decomposition = seasonal_decompose(
                series.dropna(), 
                model=model, 
                period=period,
                extrapolate_trend='freq'
            )
            
            return {
                "trend": decomposition.trend,
                "seasonal": decomposition.seasonal,
                "residual": decomposition.resid,
                "model": model,
                "period": period,
                "success": True
            }
            
        except Exception as e:
            logger.error(f"Error in decomposition: {e}")
            return {"error": str(e), "success": False}
    
    def analyze_autocorrelation(
        self, 
        series: pd.Series, 
        lags: int = 40
    ) -> Dict:
        """Analyze autocorrelation patterns."""
        try:
            from statsmodels.tsa.stattools import acf, pacf
            
            # Remove NaN values
            clean_series = series.dropna()
            
            if len(clean_series) < lags + 1:
                lags = len(clean_series) - 1
            
            # Calculate ACF and PACF
            acf_result = acf(clean_series, nlags=lags, alpha=0.05)
            pacf_result = pacf(clean_series, nlags=lags, alpha=0.05)
            
            return {
                "acf_values": acf_result[0],
                "acf_confidence": acf_result[1],
                "pacf_values": pacf_result[0],
                "pacf_confidence": pacf_result[1],
                "lags": lags,
                "success": True
            }
            
        except Exception as e:
            logger.error(f"Error in autocorrelation analysis: {e}")
            return {"error": str(e), "success": False}
    
    def detect_changepoints(
        self, 
        series: pd.Series,
        method: str = "pelt"
    ) -> Dict:
        """Detect structural breaks/changepoints in time series."""
        try:
            # Simple implementation using rolling statistics
            window = min(30, len(series) // 4)
            if window < 3:
                return {"error": "Series too short for changepoint detection"}
            
            # Calculate rolling mean and variance
            rolling_mean = series.rolling(window).mean()
            rolling_var = series.rolling(window).var()
            
            # Detect significant changes
            mean_changes = np.abs(rolling_mean.diff()) > 2 * rolling_mean.std()
            var_changes = np.abs(rolling_var.diff()) > 2 * rolling_var.std()
            
            changepoints = []
            for i, (mean_change, var_change) in enumerate(zip(mean_changes, var_changes)):
                if mean_change or var_change:
                    changepoints.append(i)
            
            return {
                "changepoints": changepoints,
                "method": "rolling_statistics",
                "window_size": window,
                "success": True
            }
            
        except Exception as e:
            logger.error(f"Error in changepoint detection: {e}")
            return {"error": str(e), "success": False}
    
    def analyze_seasonality(
        self, 
        series: pd.Series,
        periods: List[int] = None
    ) -> Dict:
        """Analyze seasonal patterns in the time series."""
        if periods is None:
            periods = [24, 168, 8760]  # hourly, daily, yearly cycles
        
        seasonality_results = {}
        
        for period in periods:
            if len(series) >= 2 * period:
                try:
                    # Seasonal decomposition for this period
                    decomp = self.decompose_series(series, period=period)
                    
                    if decomp.get("success"):
                        seasonal_component = decomp["seasonal"]
                        
                        # Calculate seasonal strength
                        seasonal_var = seasonal_component.var()
                        residual_var = decomp["residual"].var()
                        seasonal_strength = seasonal_var / (seasonal_var + residual_var)
                        
                        seasonality_results[f"period_{period}"] = {
                            "seasonal_strength": seasonal_strength,
                            "period": period,
                            "decomposition": decomp
                        }
                
                except Exception as e:
                    logger.debug(f"Could not analyze seasonality for period {period}: {e}")
        
        return seasonality_results
    
    def comprehensive_analysis(
        self, 
        df: pd.DataFrame,
        target_column: str = "temperature",
        datetime_column: str = "timestamp"
    ) -> Dict:
        """Perform comprehensive time-series analysis."""
        logger.info(f"Starting comprehensive analysis for {target_column}")
        
        if target_column not in df.columns:
            return {"error": f"Target column {target_column} not found"}
        
        series = df[target_column].copy()
        analysis_results = {
            "data_info": {
                "length": len(series),
                "missing_values": series.isnull().sum(),
                "start_date": df[datetime_column].min() if datetime_column in df.columns else None,
                "end_date": df[datetime_column].max() if datetime_column in df.columns else None
            }
        }
        
        # Basic statistics
        analysis_results["basic_stats"] = {
            "mean": series.mean(),
            "std": series.std(),
            "min": series.min(),
            "max": series.max(),
            "median": series.median(),
            "skewness": series.skew(),
            "kurtosis": series.kurtosis()
        }
        
        # Stationarity tests
        analysis_results["stationarity"] = {
            "adf": self.analyze_stationarity(series, "adf"),
            "kpss": self.analyze_stationarity(series, "kpss")
        }
        
        # Decomposition
        analysis_results["decomposition"] = self.decompose_series(series)
        
        # Autocorrelation
        analysis_results["autocorrelation"] = self.analyze_autocorrelation(series)
        
        # Seasonality
        analysis_results["seasonality"] = self.analyze_seasonality(series)
        
        # Changepoint detection
        analysis_results["changepoints"] = self.detect_changepoints(series)
        
        logger.info("Comprehensive analysis completed")
        return analysis_results


def create_feature_engineering_pipeline(
    config: FeatureConfig = None
) -> WeatherFeatureEngineer:
    """Create a configured feature engineering pipeline."""
    return WeatherFeatureEngineer(config or FeatureConfig())


def create_time_series_analyzer() -> WeatherTimeSeriesAnalyzer:
    """Create a time-series analyzer."""
    return WeatherTimeSeriesAnalyzer()
