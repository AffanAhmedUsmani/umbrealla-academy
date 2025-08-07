"""
Statistical Analysis for Weather Time-Series Data
Provides comprehensive statistical tools for analyzing weather patterns and trends.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union, Any
from datetime import datetime, timedelta
import logging
from dataclasses import dataclass
from enum import Enum
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class StatisticalTest(str, Enum):
    """Types of statistical tests."""
    ADF = "adf"  # Augmented Dickey-Fuller
    KPSS = "kpss"  # Kwiatkowski-Phillips-Schmidt-Shin
    PP = "pp"  # Phillips-Perron
    LJUNG_BOX = "ljung_box"  # Ljung-Box
    JARQUE_BERA = "jarque_bera"  # Jarque-Bera
    SHAPIRO_WILK = "shapiro_wilk"  # Shapiro-Wilk
    GRANGER_CAUSALITY = "granger_causality"  # Granger Causality


@dataclass
class StatisticalTestResult:
    """Result of a statistical test."""
    test_name: str
    statistic: float
    p_value: float
    critical_values: Optional[Dict[str, float]] = None
    is_significant: bool = False
    interpretation: str = ""
    
    def __post_init__(self):
        """Post-initialization processing."""
        if self.p_value < 0.05:
            self.is_significant = True


class WeatherStatistics:
    """Comprehensive statistical analysis for weather data."""
    
    def __init__(self, significance_level: float = 0.05):
        """Initialize the statistical analyzer."""
        self.significance_level = significance_level
        self.test_results = {}
        
    def descriptive_statistics(self, data: pd.DataFrame, columns: List[str] = None) -> pd.DataFrame:
        """Calculate comprehensive descriptive statistics."""
        if columns is None:
            columns = data.select_dtypes(include=[np.number]).columns.tolist()
        
        stats_dict = {}
        
        for col in columns:
            if col in data.columns:
                series = data[col].dropna()
                
                if len(series) == 0:
                    continue
                
                stats_dict[col] = {
                    'count': len(series),
                    'mean': series.mean(),
                    'median': series.median(),
                    'mode': series.mode().iloc[0] if len(series.mode()) > 0 else np.nan,
                    'std': series.std(),
                    'var': series.var(),
                    'min': series.min(),
                    'max': series.max(),
                    'range': series.max() - series.min(),
                    'q25': series.quantile(0.25),
                    'q75': series.quantile(0.75),
                    'iqr': series.quantile(0.75) - series.quantile(0.25),
                    'skewness': series.skew(),
                    'kurtosis': series.kurtosis(),
                    'coefficient_of_variation': series.std() / series.mean() if series.mean() != 0 else np.inf,
                    'missing_values': data[col].isna().sum(),
                    'missing_percentage': (data[col].isna().sum() / len(data)) * 100
                }
        
        return pd.DataFrame(stats_dict).T
    
    def stationarity_tests(self, series: pd.Series) -> Dict[str, StatisticalTestResult]:
        """Perform multiple stationarity tests."""
        results = {}
        
        # Augmented Dickey-Fuller Test
        try:
            from statsmodels.tsa.stattools import adfuller
            
            adf_result = adfuller(series.dropna(), autolag='AIC')
            
            results['adf'] = StatisticalTestResult(
                test_name="Augmented Dickey-Fuller",
                statistic=adf_result[0],
                p_value=adf_result[1],
                critical_values=adf_result[4],
                interpretation="Reject null hypothesis: Series is stationary" if adf_result[1] < self.significance_level 
                              else "Fail to reject null hypothesis: Series is non-stationary"
            )
            
        except ImportError:
            logger.warning("statsmodels not available for ADF test")
        except Exception as e:
            logger.warning(f"ADF test failed: {e}")
        
        # KPSS Test
        try:
            from statsmodels.tsa.stattools import kpss
            
            kpss_result = kpss(series.dropna(), regression='c')
            
            results['kpss'] = StatisticalTestResult(
                test_name="KPSS",
                statistic=kpss_result[0],
                p_value=kpss_result[1],
                critical_values=kpss_result[3],
                interpretation="Reject null hypothesis: Series is non-stationary" if kpss_result[1] < self.significance_level 
                              else "Fail to reject null hypothesis: Series is stationary"
            )
            
        except ImportError:
            logger.warning("statsmodels not available for KPSS test")
        except Exception as e:
            logger.warning(f"KPSS test failed: {e}")
        
        return results
    
    def normality_tests(self, series: pd.Series) -> Dict[str, StatisticalTestResult]:
        """Perform normality tests."""
        results = {}
        clean_series = series.dropna()
        
        if len(clean_series) < 3:
            logger.warning("Not enough data for normality tests")
            return results
        
        # Jarque-Bera Test
        try:
            from scipy.stats import jarque_bera
            
            jb_stat, jb_p = jarque_bera(clean_series)
            
            results['jarque_bera'] = StatisticalTestResult(
                test_name="Jarque-Bera",
                statistic=jb_stat,
                p_value=jb_p,
                interpretation="Reject null hypothesis: Data is not normally distributed" if jb_p < self.significance_level 
                              else "Fail to reject null hypothesis: Data appears normally distributed"
            )
            
        except ImportError:
            logger.warning("scipy not available for Jarque-Bera test")
        except Exception as e:
            logger.warning(f"Jarque-Bera test failed: {e}")
        
        # Shapiro-Wilk Test (for smaller samples)
        if len(clean_series) <= 5000:
            try:
                from scipy.stats import shapiro
                
                sw_stat, sw_p = shapiro(clean_series)
                
                results['shapiro_wilk'] = StatisticalTestResult(
                    test_name="Shapiro-Wilk",
                    statistic=sw_stat,
                    p_value=sw_p,
                    interpretation="Reject null hypothesis: Data is not normally distributed" if sw_p < self.significance_level 
                                  else "Fail to reject null hypothesis: Data appears normally distributed"
                )
                
            except ImportError:
                logger.warning("scipy not available for Shapiro-Wilk test")
            except Exception as e:
                logger.warning(f"Shapiro-Wilk test failed: {e}")
        
        return results
    
    def autocorrelation_analysis(self, series: pd.Series, lags: int = 40) -> Dict[str, Any]:
        """Perform autocorrelation analysis."""
        try:
            from statsmodels.tsa.stattools import acf, pacf
            from statsmodels.stats.diagnostic import acorr_ljungbox
            
            clean_series = series.dropna()
            
            if len(clean_series) < lags + 1:
                lags = len(clean_series) - 1
            
            # Autocorrelation Function
            acf_values, acf_confint = acf(clean_series, nlags=lags, alpha=self.significance_level)
            
            # Partial Autocorrelation Function
            pacf_values, pacf_confint = pacf(clean_series, nlags=lags, alpha=self.significance_level)
            
            # Ljung-Box Test for autocorrelation
            ljung_box_result = acorr_ljungbox(clean_series, lags=min(10, lags), return_df=True)
            
            return {
                'acf_values': acf_values,
                'acf_confidence_intervals': acf_confint,
                'pacf_values': pacf_values,
                'pacf_confidence_intervals': pacf_confint,
                'ljung_box_test': ljung_box_result,
                'significant_lags_acf': np.where(
                    (acf_values[1:] > acf_confint[1:, 1]) | 
                    (acf_values[1:] < acf_confint[1:, 0])
                )[0] + 1,
                'significant_lags_pacf': np.where(
                    (pacf_values[1:] > pacf_confint[1:, 1]) | 
                    (pacf_values[1:] < pacf_confint[1:, 0])
                )[0] + 1
            }
            
        except ImportError:
            logger.warning("statsmodels not available for autocorrelation analysis")
            return {}
        except Exception as e:
            logger.warning(f"Autocorrelation analysis failed: {e}")
            return {}
    
    def seasonal_decomposition(
        self, 
        series: pd.Series, 
        model: str = 'additive', 
        period: int = 24
    ) -> Dict[str, pd.Series]:
        """Perform seasonal decomposition."""
        try:
            from statsmodels.tsa.seasonal import seasonal_decompose
            
            # Ensure we have enough data
            if len(series) < 2 * period:
                logger.warning(f"Not enough data for seasonal decomposition (need at least {2 * period} points)")
                return {}
            
            # Perform decomposition
            decomposition = seasonal_decompose(
                series.dropna(), 
                model=model, 
                period=period,
                extrapolate_trend='freq'
            )
            
            return {
                'trend': decomposition.trend,
                'seasonal': decomposition.seasonal,
                'residual': decomposition.resid,
                'observed': decomposition.observed
            }
            
        except ImportError:
            logger.warning("statsmodels not available for seasonal decomposition")
            return {}
        except Exception as e:
            logger.warning(f"Seasonal decomposition failed: {e}")
            return {}
    
    def correlation_analysis(self, data: pd.DataFrame, method: str = 'pearson') -> Dict[str, Any]:
        """Perform correlation analysis."""
        numeric_data = data.select_dtypes(include=[np.number])
        
        if numeric_data.empty:
            logger.warning("No numeric columns found for correlation analysis")
            return {}
        
        # Correlation matrix
        correlation_matrix = numeric_data.corr(method=method)
        
        # Find strong correlations
        strong_correlations = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i + 1, len(correlation_matrix.columns)):
                corr_value = correlation_matrix.iloc[i, j]
                if abs(corr_value) > 0.7:  # Strong correlation threshold
                    strong_correlations.append({
                        'variable1': correlation_matrix.columns[i],
                        'variable2': correlation_matrix.columns[j],
                        'correlation': corr_value,
                        'strength': 'Very Strong' if abs(corr_value) > 0.9 else 'Strong'
                    })
        
        # Calculate p-values for correlations
        p_values = {}
        try:
            from scipy.stats import pearsonr, spearmanr, kendalltau
            
            corr_functions = {
                'pearson': pearsonr,
                'spearman': spearmanr,
                'kendall': kendalltau
            }
            
            if method in corr_functions:
                corr_func = corr_functions[method]
                p_value_matrix = pd.DataFrame(
                    index=correlation_matrix.index,
                    columns=correlation_matrix.columns,
                    dtype=float
                )
                
                for col1 in numeric_data.columns:
                    for col2 in numeric_data.columns:
                        if col1 != col2:
                            try:
                                _, p_val = corr_func(
                                    numeric_data[col1].dropna(),
                                    numeric_data[col2].dropna()
                                )
                                p_value_matrix.loc[col1, col2] = p_val
                            except:
                                p_value_matrix.loc[col1, col2] = np.nan
                        else:
                            p_value_matrix.loc[col1, col2] = 0.0
                
                p_values = p_value_matrix
                
        except ImportError:
            logger.warning("scipy not available for correlation p-values")
        except Exception as e:
            logger.warning(f"Failed to calculate correlation p-values: {e}")
        
        return {
            'correlation_matrix': correlation_matrix,
            'p_values': p_values,
            'strong_correlations': strong_correlations,
            'method': method
        }
    
    def granger_causality_test(
        self, 
        data: pd.DataFrame, 
        target_col: str, 
        feature_cols: List[str] = None,
        max_lags: int = 5
    ) -> Dict[str, Any]:
        """Perform Granger causality tests."""
        try:
            from statsmodels.tsa.stattools import grangercausalitytests
            
            if feature_cols is None:
                feature_cols = [col for col in data.select_dtypes(include=[np.number]).columns 
                              if col != target_col]
            
            results = {}
            
            for feature_col in feature_cols:
                if feature_col not in data.columns:
                    continue
                
                try:
                    # Prepare data for Granger test
                    test_data = data[[target_col, feature_col]].dropna()
                    
                    if len(test_data) < max_lags + 1:
                        continue
                    
                    # Perform Granger causality test
                    gc_result = grangercausalitytests(test_data, max_lags, verbose=False)
                    
                    # Extract results for each lag
                    lag_results = {}
                    for lag in range(1, max_lags + 1):
                        if lag in gc_result:
                            test_stats = gc_result[lag][0]
                            f_stat = test_stats['ssr_ftest'][0]
                            f_pvalue = test_stats['ssr_ftest'][1]
                            
                            lag_results[lag] = {
                                'f_statistic': f_stat,
                                'p_value': f_pvalue,
                                'is_significant': f_pvalue < self.significance_level
                            }
                    
                    results[feature_col] = lag_results
                    
                except Exception as e:
                    logger.warning(f"Granger causality test failed for {feature_col}: {e}")
                    continue
            
            return results
            
        except ImportError:
            logger.warning("statsmodels not available for Granger causality test")
            return {}
        except Exception as e:
            logger.warning(f"Granger causality test failed: {e}")
            return {}
    
    def change_point_detection(self, series: pd.Series, method: str = 'pelt') -> Dict[str, Any]:
        """Detect change points in time series."""
        try:
            import ruptures as rpt
            
            clean_series = series.dropna().values
            
            if len(clean_series) < 10:
                logger.warning("Not enough data for change point detection")
                return {}
            
            # Available methods in ruptures
            method_map = {
                'pelt': rpt.Pelt,
                'binseg': rpt.Binseg,
                'window': rpt.Window,
                'dynp': rpt.Dynp
            }
            
            if method not in method_map:
                method = 'pelt'
            
            # Detect change points
            algo = method_map[method](model="rbf").fit(clean_series)
            change_points = algo.predict(pen=10)
            
            # Convert to timestamps if available
            if isinstance(series.index, pd.DatetimeIndex):
                change_point_timestamps = [series.index[cp - 1] for cp in change_points[:-1]]
            else:
                change_point_timestamps = change_points[:-1]
            
            return {
                'change_points': change_points,
                'change_point_timestamps': change_point_timestamps,
                'n_change_points': len(change_points) - 1,
                'method': method
            }
            
        except ImportError:
            logger.warning("ruptures library not available for change point detection")
            return {}
        except Exception as e:
            logger.warning(f"Change point detection failed: {e}")
            return {}
    
    def outlier_detection(
        self, 
        series: pd.Series, 
        methods: List[str] = None
    ) -> Dict[str, Any]:
        """Detect outliers using multiple methods."""
        if methods is None:
            methods = ['iqr', 'zscore', 'modified_zscore']
        
        results = {}
        clean_series = series.dropna()
        
        if len(clean_series) == 0:
            return results
        
        # IQR Method
        if 'iqr' in methods:
            Q1 = clean_series.quantile(0.25)
            Q3 = clean_series.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            iqr_outliers = clean_series[(clean_series < lower_bound) | (clean_series > upper_bound)]
            
            results['iqr'] = {
                'outliers': iqr_outliers,
                'n_outliers': len(iqr_outliers),
                'lower_bound': lower_bound,
                'upper_bound': upper_bound,
                'outlier_percentage': (len(iqr_outliers) / len(clean_series)) * 100
            }
        
        # Z-Score Method
        if 'zscore' in methods:
            z_scores = np.abs((clean_series - clean_series.mean()) / clean_series.std())
            zscore_outliers = clean_series[z_scores > 3]
            
            results['zscore'] = {
                'outliers': zscore_outliers,
                'n_outliers': len(zscore_outliers),
                'threshold': 3,
                'outlier_percentage': (len(zscore_outliers) / len(clean_series)) * 100
            }
        
        # Modified Z-Score Method
        if 'modified_zscore' in methods:
            median = clean_series.median()
            mad = np.median(np.abs(clean_series - median))
            modified_z_scores = 0.6745 * (clean_series - median) / mad
            modified_zscore_outliers = clean_series[np.abs(modified_z_scores) > 3.5]
            
            results['modified_zscore'] = {
                'outliers': modified_zscore_outliers,
                'n_outliers': len(modified_zscore_outliers),
                'threshold': 3.5,
                'outlier_percentage': (len(modified_zscore_outliers) / len(clean_series)) * 100
            }
        
        # Isolation Forest (if sklearn available)
        if 'isolation_forest' in methods:
            try:
                from sklearn.ensemble import IsolationForest
                
                iso_forest = IsolationForest(contamination=0.1, random_state=42)
                outlier_labels = iso_forest.fit_predict(clean_series.values.reshape(-1, 1))
                iso_outliers = clean_series[outlier_labels == -1]
                
                results['isolation_forest'] = {
                    'outliers': iso_outliers,
                    'n_outliers': len(iso_outliers),
                    'outlier_percentage': (len(iso_outliers) / len(clean_series)) * 100
                }
                
            except ImportError:
                logger.warning("sklearn not available for Isolation Forest")
            except Exception as e:
                logger.warning(f"Isolation Forest failed: {e}")
        
        return results
    
    def trend_analysis(self, series: pd.Series) -> Dict[str, Any]:
        """Analyze trends in the time series."""
        try:
            from scipy import stats
            
            clean_series = series.dropna()
            
            if len(clean_series) < 3:
                logger.warning("Not enough data for trend analysis")
                return {}
            
            # Linear trend using least squares
            x = np.arange(len(clean_series))
            slope, intercept, r_value, p_value, std_err = stats.linregress(x, clean_series.values)
            
            # Mann-Kendall test for trend
            try:
                import pymannkendall as mk
                mk_result = mk.original_test(clean_series.values)
                
                mann_kendall = {
                    'trend': mk_result.trend,
                    'p_value': mk_result.p,
                    'tau': mk_result.Tau,
                    'z_score': mk_result.z,
                    'slope': mk_result.slope
                }
            except ImportError:
                logger.warning("pymannkendall not available")
                mann_kendall = {}
            except Exception as e:
                logger.warning(f"Mann-Kendall test failed: {e}")
                mann_kendall = {}
            
            # Determine trend direction and strength
            if abs(slope) < 1e-6:
                trend_direction = "No trend"
                trend_strength = "None"
            elif slope > 0:
                trend_direction = "Increasing"
                trend_strength = "Strong" if abs(r_value) > 0.7 else "Moderate" if abs(r_value) > 0.3 else "Weak"
            else:
                trend_direction = "Decreasing"
                trend_strength = "Strong" if abs(r_value) > 0.7 else "Moderate" if abs(r_value) > 0.3 else "Weak"
            
            return {
                'linear_trend': {
                    'slope': slope,
                    'intercept': intercept,
                    'r_squared': r_value ** 2,
                    'p_value': p_value,
                    'std_error': std_err,
                    'direction': trend_direction,
                    'strength': trend_strength
                },
                'mann_kendall': mann_kendall,
                'trend_line': intercept + slope * x
            }
            
        except ImportError:
            logger.warning("scipy not available for trend analysis")
            return {}
        except Exception as e:
            logger.warning(f"Trend analysis failed: {e}")
            return {}
    
    def comprehensive_analysis(self, data: pd.DataFrame, target_col: str) -> Dict[str, Any]:
        """Perform comprehensive statistical analysis."""
        logger.info("Starting comprehensive statistical analysis")
        
        results = {
            'descriptive_statistics': {},
            'stationarity_tests': {},
            'normality_tests': {},
            'autocorrelation_analysis': {},
            'seasonal_decomposition': {},
            'correlation_analysis': {},
            'outlier_detection': {},
            'trend_analysis': {},
            'change_point_detection': {}
        }
        
        try:
            # Descriptive statistics
            results['descriptive_statistics'] = self.descriptive_statistics(data)
            
            # Target column specific analysis
            if target_col in data.columns:
                target_series = data[target_col]
                
                # Stationarity tests
                results['stationarity_tests'] = self.stationarity_tests(target_series)
                
                # Normality tests
                results['normality_tests'] = self.normality_tests(target_series)
                
                # Autocorrelation analysis
                results['autocorrelation_analysis'] = self.autocorrelation_analysis(target_series)
                
                # Seasonal decomposition
                results['seasonal_decomposition'] = self.seasonal_decomposition(target_series)
                
                # Outlier detection
                results['outlier_detection'] = self.outlier_detection(target_series)
                
                # Trend analysis
                results['trend_analysis'] = self.trend_analysis(target_series)
                
                # Change point detection
                results['change_point_detection'] = self.change_point_detection(target_series)
            
            # Correlation analysis
            results['correlation_analysis'] = self.correlation_analysis(data)
            
            # Granger causality (if target column specified)
            if target_col in data.columns:
                results['granger_causality'] = self.granger_causality_test(data, target_col)
            
            logger.info("Comprehensive statistical analysis completed")
            
        except Exception as e:
            logger.error(f"Error in comprehensive analysis: {e}")
        
        return results


def create_statistical_analyzer(significance_level: float = 0.05) -> WeatherStatistics:
    """Create a statistical analyzer instance."""
    return WeatherStatistics(significance_level)
