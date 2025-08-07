"""
Trend Analyzer
Advanced trend analysis and forecasting for weather data patterns.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio
import logging
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Statistical analysis imports
try:
    from scipy import stats
    from scipy.signal import find_peaks, savgol_filter
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

# Advanced analytics
try:
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

logger = logging.getLogger(__name__)

class TrendAnalyzer:
    """Advanced trend analysis and pattern recognition for weather data."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize the trend analyzer."""
        self.config_path = config_path or "config/trends/trend_config.json"
        self.config = self._load_config()
        
        # Analysis state
        self.trend_models: Dict[str, Any] = {}
        self.pattern_cache: Dict[str, Any] = {}
        self.historical_trends: Dict[str, List[Dict]] = {}
        
        # Analysis parameters
        self.min_data_points = self.config.get("min_data_points", 100)
        self.trend_window = self.config.get("trend_window", 24)  # hours
        self.seasonal_periods = self.config.get("seasonal_periods", [24, 168, 8760])
        
        logger.info("TrendAnalyzer initialized")
    
    def _load_config(self) -> Dict[str, Any]:
        """Load trend analysis configuration."""
        try:
            if Path(self.config_path).exists():
                with open(self.config_path, 'r') as f:
                    return json.load(f)
            else:
                return self._get_default_config()
        except Exception as e:
            logger.warning(f"Failed to load trend config: {e}, using defaults")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default trend analysis configuration."""
        return {
            "analysis_settings": {
                "min_data_points": 100,
                "trend_window": 24,
                "seasonal_periods": [24, 168, 8760],  # hourly, weekly, yearly
                "smoothing_window": 5,
                "confidence_level": 0.95,
                "significant_change_threshold": 0.1
            },
            "detection_settings": {
                "trend_sensitivity": 0.05,
                "cycle_detection_threshold": 0.3,
                "anomaly_threshold": 2.5,
                "pattern_matching_tolerance": 0.15
            },
            "forecasting_settings": {
                "forecast_horizon": 48,  # hours
                "use_seasonal_decomposition": True,
                "include_confidence_intervals": True,
                "update_frequency": 6  # hours
            },
            "output_settings": {
                "include_visualizations": True,
                "detailed_statistics": True,
                "export_forecasts": True,
                "save_models": False
            }
        }
    
    def analyze_trends(self, data: pd.DataFrame, target_columns: Optional[List[str]] = None) -> Dict[str, Any]:
        """Analyze trends in weather data."""
        
        if len(data) < self.min_data_points:
            raise ValueError(f"Insufficient data for trend analysis. Need at least {self.min_data_points} points.")
        
        if target_columns is None:
            numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()
            if 'timestamp' in numeric_columns:
                numeric_columns.remove('timestamp')
            target_columns = numeric_columns
        
        trends_results = {
            'analysis_timestamp': datetime.now().isoformat(),
            'data_period': {
                'start': data['timestamp'].min().isoformat(),
                'end': data['timestamp'].max().isoformat(),
                'duration_hours': (data['timestamp'].max() - data['timestamp'].min()).total_seconds() / 3600,
                'data_points': len(data)
            },
            'trends': {},
            'summary': {}
        }
        
        for column in target_columns:
            if column not in data.columns:
                continue
            
            logger.info(f"Analyzing trends for {column}...")
            column_trends = self._analyze_column_trends(data, column)
            trends_results['trends'][column] = column_trends
        
        # Generate summary
        trends_results['summary'] = self._generate_trends_summary(trends_results['trends'])
        
        return trends_results
    
    def _analyze_column_trends(self, data: pd.DataFrame, column: str) -> Dict[str, Any]:
        """Analyze trends for a specific column."""
        
        series = data[column].dropna()
        timestamps = data['timestamp'].iloc[:len(series)]
        
        trends = {
            'column': column,
            'data_points': len(series),
            'linear_trend': {},
            'seasonal_trends': {},
            'cycles': {},
            'patterns': {},
            'forecasts': {},
            'statistics': {}
        }
        
        # 1. Linear trend analysis
        trends['linear_trend'] = self._calculate_linear_trend(series, timestamps)
        
        # 2. Seasonal decomposition
        trends['seasonal_trends'] = self._analyze_seasonal_trends(series, timestamps)
        
        # 3. Cycle detection
        trends['cycles'] = self._detect_cycles(series, timestamps)
        
        # 4. Pattern recognition
        trends['patterns'] = self._recognize_patterns(series, timestamps)
        
        # 5. Simple forecasting
        trends['forecasts'] = self._generate_simple_forecast(series, timestamps)
        
        # 6. Statistical measures
        trends['statistics'] = self._calculate_trend_statistics(series)
        
        return trends
    
    def _calculate_linear_trend(self, series: pd.Series, timestamps: pd.Series) -> Dict[str, Any]:
        """Calculate linear trend for the series."""
        
        x = np.arange(len(series))
        y = series.values
        
        # Linear regression
        slope, intercept = np.polyfit(x, y, 1)
        
        # Calculate R-squared
        y_pred = slope * x + intercept
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        # Trend significance test
        if SCIPY_AVAILABLE:
            slope_stats, intercept_stats, r_value, p_value, std_err = stats.linregress(x, y)
            significant = p_value < 0.05
        else:
            p_value = None
            significant = abs(slope) > series.std() / len(series)
        
        # Trend classification
        if significant:
            if slope > 0:
                trend_type = 'increasing'
            elif slope < 0:
                trend_type = 'decreasing'
            else:
                trend_type = 'stable'
        else:
            trend_type = 'stable'
        
        # Calculate trend strength
        trend_strength = abs(slope) / series.std() if series.std() > 0 else 0
        
        return {
            'slope': float(slope),
            'intercept': float(intercept),
            'r_squared': float(r_squared),
            'p_value': float(p_value) if p_value is not None else None,
            'significant': bool(significant),
            'trend_type': trend_type,
            'trend_strength': float(trend_strength),
            'change_per_hour': float(slope),
            'total_change': float(slope * len(series)),
            'predicted_values': y_pred.tolist()
        }
    
    def _analyze_seasonal_trends(self, series: pd.Series, timestamps: pd.Series) -> Dict[str, Any]:
        """Analyze seasonal trends and decomposition."""
        
        seasonal_analysis = {}
        
        for period in self.seasonal_periods:
            if len(series) >= 2 * period:
                try:
                    # Calculate seasonal pattern
                    seasonal_pattern = []
                    seasonal_strength = 0
                    
                    for i in range(period):
                        indices = np.arange(i, len(series), period)
                        if len(indices) > 1:
                            seasonal_values = series.iloc[indices]
                            seasonal_pattern.append(float(seasonal_values.mean()))
                    
                    if len(seasonal_pattern) == period:
                        # Calculate seasonal strength
                        deseasonalized = series.copy()
                        for i, val in enumerate(series):
                            season_idx = i % period
                            if season_idx < len(seasonal_pattern):
                                deseasonalized.iloc[i] = val - seasonal_pattern[season_idx]
                        
                        seasonal_strength = 1 - (deseasonalized.var() / series.var()) if series.var() > 0 else 0
                        
                        seasonal_analysis[f'period_{period}'] = {
                            'period': period,
                            'period_description': self._get_period_description(period),
                            'strength': float(seasonal_strength),
                            'significant': seasonal_strength > 0.1,
                            'pattern': seasonal_pattern,
                            'amplitude': float(max(seasonal_pattern) - min(seasonal_pattern)),
                            'peak_index': int(np.argmax(seasonal_pattern)),
                            'trough_index': int(np.argmin(seasonal_pattern))
                        }
                
                except Exception as e:
                    logger.warning(f"Seasonal analysis failed for period {period}: {e}")
        
        return seasonal_analysis
    
    def _detect_cycles(self, series: pd.Series, timestamps: pd.Series) -> Dict[str, Any]:
        """Detect cyclical patterns in the data."""
        
        cycles = {'detected_cycles': [], 'dominant_periods': []}
        
        if len(series) < 48:  # Need at least 2 days of data
            return cycles
        
        try:
            # Remove trend for better cycle detection
            x = np.arange(len(series))
            detrended = series - (np.polyfit(x, series, 1)[0] * x + np.polyfit(x, series, 1)[1])
            
            # Apply smoothing if scipy is available
            if SCIPY_AVAILABLE and len(detrended) >= 5:
                smoothed = savgol_filter(detrended, window_length=min(5, len(detrended)), polyorder=2)
            else:
                smoothed = detrended.values
            
            # FFT analysis for cycle detection
            fft = np.fft.fft(smoothed)
            freqs = np.fft.fftfreq(len(smoothed))
            magnitude = np.abs(fft)
            
            # Find peaks in frequency domain
            if SCIPY_AVAILABLE:
                peak_indices, _ = find_peaks(magnitude, height=np.max(magnitude) * 0.1)
            else:
                # Simple peak detection
                peak_indices = []
                for i in range(1, len(magnitude) - 1):
                    if magnitude[i] > magnitude[i-1] and magnitude[i] > magnitude[i+1]:
                        if magnitude[i] > np.max(magnitude) * 0.1:
                            peak_indices.append(i)
            
            # Convert to periods
            detected_cycles = []
            for idx in peak_indices:
                if freqs[idx] > 0:  # Positive frequencies only
                    period = 1 / freqs[idx]
                    if 2 <= period <= len(series) / 4:  # Reasonable periods
                        detected_cycles.append({
                            'period': float(period),
                            'frequency': float(freqs[idx]),
                            'strength': float(magnitude[idx] / np.max(magnitude)),
                            'period_description': self._get_period_description(period)
                        })
            
            # Sort by strength
            detected_cycles.sort(key=lambda x: x['strength'], reverse=True)
            
            cycles['detected_cycles'] = detected_cycles[:5]  # Top 5 cycles
            cycles['dominant_periods'] = [c['period'] for c in detected_cycles[:3]]
            
        except Exception as e:
            logger.warning(f"Cycle detection failed: {e}")
        
        return cycles
    
    def _recognize_patterns(self, series: pd.Series, timestamps: pd.Series) -> Dict[str, Any]:
        """Recognize common weather patterns."""
        
        patterns = {
            'pattern_types': [],
            'volatility': {},
            'extremes': {},
            'persistence': {}
        }
        
        try:
            # Volatility analysis
            if len(series) > 1:
                changes = series.diff().dropna()
                patterns['volatility'] = {
                    'std_deviation': float(changes.std()),
                    'mean_absolute_change': float(changes.abs().mean()),
                    'max_change': float(changes.abs().max()),
                    'volatility_ratio': float(changes.std() / series.std()) if series.std() > 0 else 0
                }
            
            # Extreme values analysis
            mean_val = series.mean()
            std_val = series.std()
            
            if std_val > 0:
                extremes_high = series[series > mean_val + 2 * std_val]
                extremes_low = series[series < mean_val - 2 * std_val]
                
                patterns['extremes'] = {
                    'high_extremes_count': len(extremes_high),
                    'low_extremes_count': len(extremes_low),
                    'extreme_percentage': float((len(extremes_high) + len(extremes_low)) / len(series) * 100),
                    'highest_value': float(series.max()),
                    'lowest_value': float(series.min())
                }
            
            # Persistence analysis (runs of similar values)
            if len(series) > 10:
                # Convert to binary (above/below median)
                median_val = series.median()
                binary_series = (series > median_val).astype(int)
                
                # Find runs
                runs = []
                current_run = 1
                for i in range(1, len(binary_series)):
                    if binary_series.iloc[i] == binary_series.iloc[i-1]:
                        current_run += 1
                    else:
                        runs.append(current_run)
                        current_run = 1
                runs.append(current_run)
                
                patterns['persistence'] = {
                    'average_run_length': float(np.mean(runs)),
                    'max_run_length': int(max(runs)),
                    'total_runs': len(runs),
                    'persistence_score': float(np.mean(runs) / len(series))
                }
            
            # Classify overall pattern type
            if patterns['volatility'].get('volatility_ratio', 0) > 0.5:
                patterns['pattern_types'].append('highly_variable')
            elif patterns['volatility'].get('volatility_ratio', 0) < 0.1:
                patterns['pattern_types'].append('stable')
            else:
                patterns['pattern_types'].append('moderately_variable')
            
            if patterns['extremes'].get('extreme_percentage', 0) > 10:
                patterns['pattern_types'].append('extreme_events')
            
            if patterns['persistence'].get('persistence_score', 0) > 0.1:
                patterns['pattern_types'].append('persistent')
        
        except Exception as e:
            logger.warning(f"Pattern recognition failed: {e}")
        
        return patterns
    
    def _generate_simple_forecast(self, series: pd.Series, timestamps: pd.Series) -> Dict[str, Any]:
        """Generate simple forecasts based on trend analysis."""
        
        forecast_horizon = self.config.get("forecasting_settings", {}).get("forecast_horizon", 48)
        
        forecasts = {
            'horizon_hours': forecast_horizon,
            'methods': {}
        }
        
        try:
            # Method 1: Linear trend extrapolation
            x = np.arange(len(series))
            slope, intercept = np.polyfit(x, series, 1)
            
            future_x = np.arange(len(series), len(series) + forecast_horizon)
            linear_forecast = slope * future_x + intercept
            
            forecasts['methods']['linear_trend'] = {
                'values': linear_forecast.tolist(),
                'method': 'linear_extrapolation'
            }
            
            # Method 2: Moving average
            window_size = min(24, len(series) // 4)  # Use 24 hours or 1/4 of data
            if window_size > 0:
                recent_average = series.iloc[-window_size:].mean()
                ma_forecast = [recent_average] * forecast_horizon
                
                forecasts['methods']['moving_average'] = {
                    'values': ma_forecast,
                    'method': f'moving_average_{window_size}h'
                }
            
            # Method 3: Seasonal naive (if we have seasonal patterns)
            if len(series) >= 24:  # At least 24 hours of data
                seasonal_forecast = []
                for i in range(forecast_horizon):
                    # Use same hour from previous day
                    season_idx = len(series) - 24 + (i % 24)
                    if season_idx >= 0 and season_idx < len(series):
                        seasonal_forecast.append(float(series.iloc[season_idx]))
                    else:
                        seasonal_forecast.append(float(series.iloc[-1]))
                
                forecasts['methods']['seasonal_naive'] = {
                    'values': seasonal_forecast,
                    'method': 'seasonal_naive_24h'
                }
            
            # Simple ensemble (average of methods)
            if len(forecasts['methods']) > 1:
                ensemble_values = []
                for i in range(forecast_horizon):
                    values = []
                    for method_data in forecasts['methods'].values():
                        if i < len(method_data['values']):
                            values.append(method_data['values'][i])
                    if values:
                        ensemble_values.append(np.mean(values))
                
                forecasts['methods']['ensemble'] = {
                    'values': ensemble_values,
                    'method': 'simple_ensemble'
                }
        
        except Exception as e:
            logger.warning(f"Forecast generation failed: {e}")
        
        return forecasts
    
    def _calculate_trend_statistics(self, series: pd.Series) -> Dict[str, Any]:
        """Calculate comprehensive trend statistics."""
        
        stats = {
            'basic': {
                'mean': float(series.mean()),
                'std': float(series.std()),
                'min': float(series.min()),
                'max': float(series.max()),
                'range': float(series.max() - series.min())
            },
            'distribution': {},
            'autocorrelation': {}
        }
        
        try:
            # Distribution statistics
            stats['distribution'] = {
                'skewness': float(series.skew()),
                'kurtosis': float(series.kurtosis()),
                'coefficient_of_variation': float(series.std() / series.mean()) if series.mean() != 0 else 0
            }
            
            # Autocorrelation at different lags
            if len(series) > 10:
                lags = [1, 6, 12, 24] if len(series) > 24 else [1, len(series)//4, len(series)//2]
                autocorr = {}
                
                for lag in lags:
                    if lag < len(series):
                        corr = series.autocorr(lag=lag)
                        autocorr[f'lag_{lag}'] = float(corr) if not np.isnan(corr) else 0
                
                stats['autocorrelation'] = autocorr
        
        except Exception as e:
            logger.warning(f"Statistics calculation failed: {e}")
        
        return stats
    
    def _generate_trends_summary(self, trends: Dict[str, Any]) -> Dict[str, Any]:
        """Generate a summary of all trend analyses."""
        
        summary = {
            'variables_analyzed': len(trends),
            'significant_trends': [],
            'dominant_patterns': [],
            'key_insights': []
        }
        
        for variable, trend_data in trends.items():
            # Check for significant linear trends
            if trend_data.get('linear_trend', {}).get('significant', False):
                trend_type = trend_data['linear_trend']['trend_type']
                summary['significant_trends'].append(f"{variable}: {trend_type}")
            
            # Check for strong seasonal patterns
            seasonal_trends = trend_data.get('seasonal_trends', {})
            for period_key, seasonal_data in seasonal_trends.items():
                if seasonal_data.get('significant', False) and seasonal_data.get('strength', 0) > 0.3:
                    period_desc = seasonal_data.get('period_description', period_key)
                    summary['dominant_patterns'].append(f"{variable}: {period_desc} seasonality")
            
            # Check for cycles
            cycles = trend_data.get('cycles', {}).get('detected_cycles', [])
            if cycles:
                strongest_cycle = cycles[0]
                if strongest_cycle.get('strength', 0) > 0.3:
                    period_desc = strongest_cycle.get('period_description', f"{strongest_cycle['period']:.1f}h cycle")
                    summary['dominant_patterns'].append(f"{variable}: {period_desc}")
        
        # Generate insights
        if summary['significant_trends']:
            summary['key_insights'].append(f"Found {len(summary['significant_trends'])} significant linear trends")
        
        if summary['dominant_patterns']:
            summary['key_insights'].append(f"Detected {len(summary['dominant_patterns'])} dominant patterns")
        
        return summary
    
    def _get_period_description(self, period: float) -> str:
        """Get a human-readable description of a period."""
        
        if abs(period - 24) < 2:
            return "daily"
        elif abs(period - 168) < 12:  # 168 hours = 1 week
            return "weekly"
        elif abs(period - 8760) < 200:  # 8760 hours = 1 year
            return "yearly"
        elif period < 6:
            return f"{period:.1f}-hour"
        elif period < 48:
            return f"{period:.0f}-hour"
        elif period < 720:  # 30 days
            return f"{period/24:.1f}-day"
        else:
            return f"{period/168:.1f}-week"
    
    def compare_trends(self, data1: pd.DataFrame, data2: pd.DataFrame, 
                      target_columns: Optional[List[str]] = None) -> Dict[str, Any]:
        """Compare trends between two datasets."""
        
        trends1 = self.analyze_trends(data1, target_columns)
        trends2 = self.analyze_trends(data2, target_columns)
        
        comparison = {
            'dataset1': trends1,
            'dataset2': trends2,
            'comparison_summary': {}
        }
        
        # Compare trends for each variable
        for variable in trends1['trends']:
            if variable in trends2['trends']:
                var_comparison = self._compare_variable_trends(
                    trends1['trends'][variable],
                    trends2['trends'][variable]
                )
                comparison['comparison_summary'][variable] = var_comparison
        
        return comparison
    
    def _compare_variable_trends(self, trends1: Dict[str, Any], trends2: Dict[str, Any]) -> Dict[str, Any]:
        """Compare trends for a specific variable between two datasets."""
        
        comparison = {}
        
        # Compare linear trends
        if 'linear_trend' in trends1 and 'linear_trend' in trends2:
            slope1 = trends1['linear_trend'].get('slope', 0)
            slope2 = trends2['linear_trend'].get('slope', 0)
            
            comparison['linear_trend'] = {
                'slope_difference': slope2 - slope1,
                'trend_change': 'stronger' if abs(slope2) > abs(slope1) else 'weaker',
                'direction_change': slope1 * slope2 < 0  # Different signs
            }
        
        # Compare seasonal patterns
        seasonal1 = trends1.get('seasonal_trends', {})
        seasonal2 = trends2.get('seasonal_trends', {})
        
        seasonal_comparison = {}
        for period_key in set(seasonal1.keys()) | set(seasonal2.keys()):
            if period_key in seasonal1 and period_key in seasonal2:
                strength1 = seasonal1[period_key].get('strength', 0)
                strength2 = seasonal2[period_key].get('strength', 0)
                
                seasonal_comparison[period_key] = {
                    'strength_difference': strength2 - strength1,
                    'change': 'stronger' if strength2 > strength1 else 'weaker'
                }
        
        comparison['seasonal_trends'] = seasonal_comparison
        
        return comparison

async def main():
    """Main demonstration function."""
    
    print("📈 Trend Analyzer - Step 8 Component Demonstration")
    print("=" * 60)
    
    try:
        # Initialize trend analyzer
        print("Initializing trend analyzer...")
        analyzer = TrendAnalyzer()
        print("✓ Trend analyzer initialized")
        
        # Generate sample data for analysis
        print("\nGenerating sample weather data...")
        
        # Create more complex sample data with multiple patterns
        n_points = 2000
        timestamps = pd.date_range(start=datetime.now() - timedelta(hours=n_points), periods=n_points, freq='H')
        
        # Create complex temperature pattern
        hours = np.arange(n_points)
        
        # Multiple overlapping patterns
        daily_cycle = 10 * np.sin(2 * np.pi * hours / 24)
        weekly_cycle = 3 * np.sin(2 * np.pi * hours / (24 * 7))
        seasonal_trend = 0.001 * hours  # Slight warming trend
        noise = np.random.normal(0, 2, n_points)
        
        temperature = 20 + daily_cycle + weekly_cycle + seasonal_trend + noise
        
        # Humidity with inverse correlation to temperature
        humidity = 70 - 0.8 * (temperature - 20) + np.random.normal(0, 5, n_points)
        humidity = np.clip(humidity, 10, 95)
        
        # Wind speed with different patterns
        wind_base = 5 + 2 * np.sin(2 * np.pi * hours / (24 * 3))  # 3-day cycle
        wind_speed = np.abs(wind_base + np.random.exponential(1, n_points))
        
        data = pd.DataFrame({
            'timestamp': timestamps,
            'temperature': temperature,
            'humidity': humidity,
            'wind_speed': wind_speed
        })
        
        print(f"✓ Generated {len(data)} data points over {n_points/24:.1f} days")
        
        # Analyze trends
        print("\n🔍 Analyzing weather trends...")
        trends_results = analyzer.analyze_trends(data, ['temperature', 'humidity', 'wind_speed'])
        
        # Display results
        print("\n📊 Trend Analysis Results:")
        
        for variable, trends in trends_results['trends'].items():
            print(f"\n🌡️ {variable.upper()} Analysis:")
            
            # Linear trend
            linear = trends['linear_trend']
            trend_direction = "📈" if linear['trend_type'] == 'increasing' else "📉" if linear['trend_type'] == 'decreasing' else "➡️"
            print(f"  {trend_direction} Linear Trend: {linear['trend_type']} ({'significant' if linear['significant'] else 'not significant'})")
            print(f"      Slope: {linear['slope']:.4f} units/hour")
            print(f"      R²: {linear['r_squared']:.3f}")
            
            # Seasonal patterns
            seasonal = trends['seasonal_trends']
            if seasonal:
                print(f"  🔄 Seasonal Patterns:")
                for period_key, pattern in seasonal.items():
                    if pattern['significant']:
                        print(f"      • {pattern['period_description'].title()}: {pattern['strength']:.3f} strength")
            
            # Cycles
            cycles = trends['cycles']['detected_cycles']
            if cycles:
                print(f"  🌀 Detected Cycles:")
                for cycle in cycles[:3]:  # Top 3
                    print(f"      • {cycle['period_description']}: {cycle['strength']:.3f} strength")
            
            # Patterns
            pattern_types = trends['patterns']['pattern_types']
            if pattern_types:
                print(f"  🎯 Pattern Types: {', '.join(pattern_types)}")
            
            # Volatility
            volatility = trends['patterns']['volatility']
            if volatility:
                print(f"  📊 Volatility: {volatility['volatility_ratio']:.3f}")
        
        # Summary insights
        print("\n💡 Key Insights:")
        summary = trends_results['summary']
        for insight in summary.get('key_insights', []):
            print(f"  • {insight}")
        
        if summary.get('significant_trends'):
            print(f"  • Significant trends: {', '.join(summary['significant_trends'])}")
        
        if summary.get('dominant_patterns'):
            print(f"  • Dominant patterns: {', '.join(summary['dominant_patterns'])}")
        
        # Forecast demonstration
        print("\n🔮 Forecast Preview (Temperature):")
        temp_forecasts = trends_results['trends']['temperature']['forecasts']
        if 'ensemble' in temp_forecasts['methods']:
            forecast_values = temp_forecasts['methods']['ensemble']['values'][:12]  # Next 12 hours
            current_temp = data['temperature'].iloc[-1]
            print(f"  Current: {current_temp:.1f}°C")
            for i, forecast in enumerate(forecast_values):
                print(f"  +{i+1}h: {forecast:.1f}°C")
        
        print("\n✅ Step 8: Trend Analyzer - COMPLETED!")
        print("\nTrend Analyzer Features:")
        print("  ✓ Linear trend analysis with significance testing")
        print("  ✓ Seasonal decomposition and pattern detection")
        print("  ✓ Cyclical pattern recognition using FFT")
        print("  ✓ Pattern classification (volatility, extremes, persistence)")
        print("  ✓ Multiple forecasting methods")
        print("  ✓ Autocorrelation analysis")
        print("  ✓ Comprehensive statistical measures")
        print("  ✓ Trend comparison capabilities")
        
        return trends_results
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise

if __name__ == "__main__":
    asyncio.run(main())
