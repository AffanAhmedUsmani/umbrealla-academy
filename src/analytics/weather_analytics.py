"""
Weather Analytics Engine
Advanced analytics capabilities for weather data analysis, pattern recognition,
and predictive insights.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple, Union
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Statistical analysis imports
try:
    from scipy import stats
    from scipy.signal import find_peaks
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

# Plotting imports
try:
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.figure import Figure
    import seaborn as sns
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False

# Advanced analytics imports
try:
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

logger = logging.getLogger(__name__)

class WeatherAnalytics:
    """Comprehensive weather data analytics engine."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize the weather analytics engine."""
        self.config_path = config_path or "config/analytics/analytics_config.json"
        self.config = self._load_config()
        
        # Analytics state
        self.data_cache: Dict[str, pd.DataFrame] = {}
        self.analysis_cache: Dict[str, Any] = {}
        self.patterns: Dict[str, Any] = {}
        
        # Statistical models
        self.seasonal_decomposition: Optional[Any] = None
        self.trend_model: Optional[Any] = None
        self.clustering_model: Optional[Any] = None
        
        logger.info("WeatherAnalytics initialized")
    
    def _load_config(self) -> Dict[str, Any]:
        """Load analytics configuration."""
        try:
            if Path(self.config_path).exists():
                with open(self.config_path, 'r') as f:
                    return json.load(f)
            else:
                return self._get_default_config()
        except Exception as e:
            logger.warning(f"Failed to load analytics config: {e}, using defaults")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default analytics configuration."""
        return {
            "analysis_settings": {
                "default_timeframe": "30d",
                "min_data_points": 100,
                "confidence_level": 0.95,
                "seasonal_periods": [24, 168, 8760],  # hourly, weekly, yearly
                "anomaly_threshold": 2.5,
                "trend_smoothing": 0.3
            },
            "reporting_settings": {
                "enable_auto_reports": True,
                "report_frequency": "daily",
                "include_forecasts": True,
                "include_anomalies": True,
                "max_report_history": 30
            },
            "visualization_settings": {
                "default_theme": "seaborn",
                "figure_size": [12, 8],
                "dpi": 300,
                "color_palette": "viridis",
                "enable_interactive": True
            },
            "performance_settings": {
                "enable_caching": True,
                "cache_timeout": 3600,
                "max_memory_usage": "1GB",
                "parallel_processing": True
            }
        }
    
    def generate_sample_data(self, n_samples: int = 5000) -> pd.DataFrame:
        """Generate comprehensive sample weather data for analytics."""
        np.random.seed(42)
        
        start_date = datetime.now() - timedelta(hours=n_samples)
        dates = pd.date_range(start=start_date, periods=n_samples, freq='H')
        
        # Advanced weather patterns
        hours = np.arange(n_samples)
        
        # Multiple seasonal patterns
        daily_pattern = np.sin(2 * np.pi * hours / 24)
        weekly_pattern = np.sin(2 * np.pi * hours / (24 * 7))
        monthly_pattern = np.sin(2 * np.pi * hours / (24 * 30))
        yearly_pattern = np.sin(2 * np.pi * hours / (24 * 365))
        
        # Temperature with complex patterns
        base_temp = 20 + 10 * yearly_pattern  # Seasonal baseline
        daily_variation = 8 * daily_pattern   # Daily cycle
        weekly_variation = 2 * weekly_pattern # Weekly pattern
        monthly_variation = 3 * monthly_pattern # Monthly variation
        noise = np.random.normal(0, 2, n_samples)
        
        # Add weather events (cold fronts, heat waves)
        events = np.zeros(n_samples)
        for i in range(0, n_samples, 200):  # Events every ~8 days
            if np.random.random() > 0.7:  # 30% chance of event
                duration = np.random.randint(12, 48)  # 12-48 hour events
                intensity = np.random.choice([-8, -5, 5, 8])  # Cold front or heat wave
                end_idx = min(i + duration, n_samples)
                events[i:end_idx] = intensity * np.exp(-np.arange(end_idx - i) / 20)
        
        temperature = base_temp + daily_variation + weekly_variation + monthly_variation + events + noise
        
        # Humidity (inverse correlation with temperature + additional patterns)
        humidity_base = 60 - 0.8 * (temperature - 20)
        humidity_daily = -10 * np.sin(2 * np.pi * hours / 24 + np.pi/2)  # Peak at night
        humidity_seasonal = 15 * np.sin(2 * np.pi * hours / (24 * 365) + np.pi)  # Winter humidity
        humidity_noise = np.random.normal(0, 5, n_samples)
        humidity = np.clip(humidity_base + humidity_daily + humidity_seasonal + humidity_noise, 10, 95)
        
        # Atmospheric pressure with realistic patterns
        pressure_base = 1013.25
        pressure_seasonal = 8 * np.sin(2 * np.pi * hours / (24 * 365))
        pressure_systems = 15 * np.sin(2 * np.pi * hours / (24 * 5))  # 5-day pressure systems
        pressure_noise = np.random.normal(0, 3, n_samples)
        pressure = pressure_base + pressure_seasonal + pressure_systems + pressure_noise
        
        # Wind speed with gusts and calm periods
        wind_base = 5 + 3 * np.abs(np.sin(2 * np.pi * hours / (24 * 3)))  # 3-day wind cycles
        wind_daily = 2 * np.sin(2 * np.pi * hours / 24 + np.pi/3)  # Afternoon winds
        wind_gusts = np.random.exponential(1, n_samples) * (np.random.random(n_samples) > 0.9)  # Occasional gusts
        wind_speed = np.abs(wind_base + wind_daily + wind_gusts)
        
        # Precipitation (intermittent with seasonal patterns)
        precip_prob = 0.1 + 0.05 * np.sin(2 * np.pi * hours / (24 * 365))  # Higher in winter
        precipitation = np.where(
            np.random.random(n_samples) < precip_prob,
            np.random.exponential(2) * np.random.random(n_samples),  # Rain intensity
            0
        )
        
        # Solar radiation (clear day cycle with cloud effects)
        solar_angle = np.sin(2 * np.pi * hours / 24)
        solar_base = np.maximum(0, 800 * solar_angle)  # Clear sky radiation
        cloud_factor = 1 - 0.8 * (precipitation > 0)  # Clouds reduce solar
        solar_radiation = solar_base * cloud_factor * (0.8 + 0.4 * np.random.random(n_samples))
        
        # UV Index (based on solar radiation and season)
        uv_index = np.maximum(0, solar_radiation / 100 * (1 + 0.3 * yearly_pattern))
        
        # Air Quality Index (pollution patterns)
        aqi_base = 50 + 30 * np.sin(2 * np.pi * hours / (24 * 365) + np.pi)  # Worse in winter
        aqi_daily = 20 * np.sin(2 * np.pi * hours / 24 + np.pi/2)  # Worse during day
        aqi_wind_effect = -wind_speed * 2  # Wind disperses pollution
        aqi_noise = np.random.normal(0, 10, n_samples)
        air_quality = np.clip(aqi_base + aqi_daily + aqi_wind_effect + aqi_noise, 0, 300)
        
        data = pd.DataFrame({
            'timestamp': dates,
            'temperature': temperature,
            'humidity': humidity,
            'pressure': pressure,
            'wind_speed': wind_speed,
            'wind_direction': np.random.uniform(0, 360, n_samples),
            'precipitation': precipitation,
            'solar_radiation': solar_radiation,
            'uv_index': uv_index,
            'air_quality_index': air_quality,
            'visibility': np.clip(np.random.normal(10, 3, n_samples), 0, 20),
            'cloud_cover': np.clip(np.random.beta(2, 5, n_samples) * 100, 0, 100)
        })
        
        return data
    
    def calculate_statistics(self, data: pd.DataFrame, columns: Optional[List[str]] = None) -> Dict[str, Any]:
        """Calculate comprehensive statistics for weather data."""
        
        if columns is None:
            numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()
            if 'timestamp' in numeric_columns:
                numeric_columns.remove('timestamp')
            columns = numeric_columns
        
        stats_results = {}
        
        for col in columns:
            if col not in data.columns:
                continue
                
            series = data[col].dropna()
            if len(series) == 0:
                continue
            
            # Basic statistics
            basic_stats = {
                'count': len(series),
                'mean': float(series.mean()),
                'median': float(series.median()),
                'std': float(series.std()),
                'min': float(series.min()),
                'max': float(series.max()),
                'range': float(series.max() - series.min()),
                'variance': float(series.var()),
                'skewness': float(series.skew()) if len(series) > 2 else 0,
                'kurtosis': float(series.kurtosis()) if len(series) > 3 else 0
            }
            
            # Percentiles
            percentiles = [1, 5, 10, 25, 75, 90, 95, 99]
            for p in percentiles:
                basic_stats[f'p{p}'] = float(np.percentile(series, p))
            
            # Advanced statistics if scipy is available
            if SCIPY_AVAILABLE:
                try:
                    # Normality test
                    _, normality_p = stats.shapiro(series.sample(min(5000, len(series))))
                    basic_stats['normality_p_value'] = float(normality_p)
                    basic_stats['is_normal'] = normality_p > 0.05
                    
                    # Distribution fitting
                    distributions = ['norm', 'lognorm', 'expon', 'gamma']
                    best_dist = None
                    best_p = 0
                    
                    for dist_name in distributions:
                        try:
                            dist = getattr(stats, dist_name)
                            params = dist.fit(series)
                            _, p_value = stats.kstest(series, lambda x: dist.cdf(x, *params))
                            if p_value > best_p:
                                best_p = p_value
                                best_dist = dist_name
                        except:
                            continue
                    
                    basic_stats['best_distribution'] = best_dist
                    basic_stats['distribution_p_value'] = float(best_p)
                    
                except Exception as e:
                    logger.warning(f"Advanced statistics failed for {col}: {e}")
            
            stats_results[col] = basic_stats
        
        return stats_results
    
    def detect_patterns(self, data: pd.DataFrame, target_column: str = 'temperature') -> Dict[str, Any]:
        """Detect patterns and cycles in weather data."""
        
        if target_column not in data.columns:
            raise ValueError(f"Column {target_column} not found in data")
        
        series = data[target_column].dropna()
        timestamps = data['timestamp'].iloc[:len(series)]
        
        patterns = {
            'detected_patterns': [],
            'seasonality': {},
            'trends': {},
            'cycles': {},
            'anomalies': []
        }
        
        # Seasonal decomposition (if enough data)
        if len(series) >= 168:  # At least a week of hourly data
            try:
                # Simple seasonal decomposition
                seasonal_periods = self.config["analysis_settings"]["seasonal_periods"]
                
                for period in seasonal_periods:
                    if len(series) >= 2 * period:
                        # Calculate seasonal pattern
                        seasonal_values = []
                        for i in range(period):
                            indices = np.arange(i, len(series), period)
                            if len(indices) > 1:
                                seasonal_values.append(np.mean(series.iloc[indices]))
                            else:
                                seasonal_values.append(series.iloc[i] if i < len(series) else 0)
                        
                        # Calculate strength of seasonality
                        deseasonalized = series.copy()
                        for i, val in enumerate(series):
                            season_idx = i % period
                            if season_idx < len(seasonal_values):
                                deseasonalized.iloc[i] = val - seasonal_values[season_idx]
                        
                        seasonal_strength = 1 - (deseasonalized.var() / series.var()) if series.var() > 0 else 0
                        
                        patterns['seasonality'][f'period_{period}'] = {
                            'period': period,
                            'strength': float(seasonal_strength),
                            'pattern': [float(x) for x in seasonal_values],
                            'significant': seasonal_strength > 0.1
                        }
                        
                        if seasonal_strength > 0.1:
                            patterns['detected_patterns'].append(f"seasonal_{period}h")
            
            except Exception as e:
                logger.warning(f"Seasonal decomposition failed: {e}")
        
        # Trend detection
        try:
            # Simple linear trend
            x = np.arange(len(series))
            trend_coef = np.polyfit(x, series, 1)[0]
            
            # Trend significance
            if SCIPY_AVAILABLE:
                slope, intercept, r_value, p_value, std_err = stats.linregress(x, series)
                trend_significant = p_value < 0.05
            else:
                trend_significant = abs(trend_coef) > series.std() / len(series)
            
            patterns['trends']['linear'] = {
                'slope': float(trend_coef),
                'significant': bool(trend_significant),
                'direction': 'increasing' if trend_coef > 0 else 'decreasing' if trend_coef < 0 else 'stable'
            }
            
            if trend_significant:
                patterns['detected_patterns'].append(f"trend_{patterns['trends']['linear']['direction']}")
        
        except Exception as e:
            logger.warning(f"Trend detection failed: {e}")
        
        # Cycle detection using FFT
        try:
            if len(series) >= 48:  # At least 2 days of data
                # Remove trend for better cycle detection
                detrended = series - np.linspace(series.iloc[0], series.iloc[-1], len(series))
                
                # FFT analysis
                fft = np.fft.fft(detrended)
                freqs = np.fft.fftfreq(len(detrended))
                
                # Find dominant frequencies
                magnitude = np.abs(fft)
                dominant_indices = find_peaks(magnitude, height=np.max(magnitude) * 0.1)[0] if SCIPY_AVAILABLE else []
                
                cycles = []
                for idx in dominant_indices[:5]:  # Top 5 cycles
                    if freqs[idx] > 0:  # Positive frequencies only
                        period = 1 / freqs[idx]
                        if 2 <= period <= len(series) / 4:  # Reasonable periods
                            cycles.append({
                                'period': float(period),
                                'strength': float(magnitude[idx] / np.max(magnitude)),
                                'frequency': float(freqs[idx])
                            })
                
                patterns['cycles'] = {
                    'detected_cycles': cycles,
                    'dominant_period': float(cycles[0]['period']) if cycles else None
                }
                
                if cycles:
                    patterns['detected_patterns'].append("cyclical")
        
        except Exception as e:
            logger.warning(f"Cycle detection failed: {e}")
        
        # Anomaly detection
        try:
            threshold = self.config["analysis_settings"]["anomaly_threshold"]
            z_scores = np.abs((series - series.mean()) / series.std())
            anomaly_indices = np.where(z_scores > threshold)[0]
            
            anomalies = []
            for idx in anomaly_indices:
                anomalies.append({
                    'timestamp': timestamps.iloc[idx].isoformat(),
                    'value': float(series.iloc[idx]),
                    'z_score': float(z_scores.iloc[idx]),
                    'type': 'high' if series.iloc[idx] > series.mean() else 'low'
                })
            
            patterns['anomalies'] = anomalies[:50]  # Limit to 50 anomalies
            
            if len(anomalies) > 0:
                patterns['detected_patterns'].append("anomalies")
        
        except Exception as e:
            logger.warning(f"Anomaly detection failed: {e}")
        
        return patterns
    
    def correlation_analysis(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Perform correlation analysis between weather variables."""
        
        numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()
        if 'timestamp' in numeric_columns:
            numeric_columns.remove('timestamp')
        
        correlation_data = data[numeric_columns].corr()
        
        # Find strong correlations
        strong_correlations = []
        for i, col1 in enumerate(numeric_columns):
            for j, col2 in enumerate(numeric_columns[i+1:], i+1):
                corr_value = correlation_data.iloc[i, j]
                if abs(corr_value) > 0.5:  # Strong correlation threshold
                    strong_correlations.append({
                        'variable1': col1,
                        'variable2': col2,
                        'correlation': float(corr_value),
                        'strength': 'strong' if abs(corr_value) > 0.7 else 'moderate',
                        'direction': 'positive' if corr_value > 0 else 'negative'
                    })
        
        # Sort by absolute correlation value
        strong_correlations.sort(key=lambda x: abs(x['correlation']), reverse=True)
        
        return {
            'correlation_matrix': correlation_data.to_dict(),
            'strong_correlations': strong_correlations,
            'summary': {
                'total_variables': len(numeric_columns),
                'strong_correlations_count': len(strong_correlations),
                'highest_correlation': max([abs(c['correlation']) for c in strong_correlations]) if strong_correlations else 0
            }
        }
    
    def time_series_decomposition(self, data: pd.DataFrame, target_column: str = 'temperature') -> Dict[str, Any]:
        """Decompose time series into trend, seasonal, and residual components."""
        
        if target_column not in data.columns:
            raise ValueError(f"Column {target_column} not found in data")
        
        series = data[target_column].dropna()
        timestamps = data['timestamp'].iloc[:len(series)]
        
        if len(series) < 168:  # Need at least a week of data
            return {'error': 'Insufficient data for decomposition (need at least 168 data points)'}
        
        # Manual seasonal decomposition
        try:
            # Use daily seasonality (24 hours)
            period = 24
            
            # Calculate seasonal component
            seasonal = np.zeros(len(series))
            for i in range(period):
                indices = np.arange(i, len(series), period)
                seasonal_value = np.mean(series.iloc[indices])
                seasonal[indices] = seasonal_value
            
            # Calculate trend using moving average
            window = period * 7  # Weekly moving average
            trend = series.rolling(window=window, center=True).mean()
            trend = trend.fillna(method='bfill').fillna(method='ffill')
            
            # Calculate residual
            residual = series - trend - seasonal
            
            # Calculate component strengths
            total_var = series.var()
            seasonal_strength = 1 - (residual.var() / total_var) if total_var > 0 else 0
            trend_strength = 1 - ((series - trend).var() / total_var) if total_var > 0 else 0
            
            return {
                'timestamps': [ts.isoformat() for ts in timestamps],
                'original': series.tolist(),
                'trend': trend.tolist(),
                'seasonal': seasonal.tolist(),
                'residual': residual.tolist(),
                'statistics': {
                    'seasonal_strength': float(seasonal_strength),
                    'trend_strength': float(trend_strength),
                    'residual_variance': float(residual.var()),
                    'original_variance': float(total_var)
                }
            }
        
        except Exception as e:
            logger.error(f"Time series decomposition failed: {e}")
            return {'error': str(e)}
    
    async def comprehensive_analysis(self, data: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """Perform comprehensive analysis of weather data."""
        
        if data is None:
            logger.info("Generating sample data for comprehensive analysis...")
            data = self.generate_sample_data(5000)
        
        logger.info("Starting comprehensive weather data analysis...")
        
        analysis_results = {
            'metadata': {
                'analysis_timestamp': datetime.now().isoformat(),
                'data_points': len(data),
                'time_range': {
                    'start': data['timestamp'].min().isoformat(),
                    'end': data['timestamp'].max().isoformat(),
                    'duration_hours': (data['timestamp'].max() - data['timestamp'].min()).total_seconds() / 3600
                },
                'variables': list(data.select_dtypes(include=[np.number]).columns)
            }
        }
        
        try:
            # 1. Basic statistics
            logger.info("Calculating statistics...")
            analysis_results['statistics'] = self.calculate_statistics(data)
            
            # 2. Pattern detection
            logger.info("Detecting patterns...")
            analysis_results['patterns'] = {}
            for col in ['temperature', 'humidity', 'pressure', 'wind_speed']:
                if col in data.columns:
                    analysis_results['patterns'][col] = self.detect_patterns(data, col)
            
            # 3. Correlation analysis
            logger.info("Performing correlation analysis...")
            analysis_results['correlations'] = self.correlation_analysis(data)
            
            # 4. Time series decomposition
            logger.info("Decomposing time series...")
            analysis_results['decomposition'] = {}
            for col in ['temperature', 'pressure']:
                if col in data.columns:
                    analysis_results['decomposition'][col] = self.time_series_decomposition(data, col)
            
            # 5. Weather event detection
            logger.info("Detecting weather events...")
            analysis_results['weather_events'] = self._detect_weather_events(data)
            
            # 6. Air quality analysis
            if 'air_quality_index' in data.columns:
                logger.info("Analyzing air quality...")
                analysis_results['air_quality'] = self._analyze_air_quality(data)
            
            # 7. Summary insights
            analysis_results['insights'] = self._generate_insights(analysis_results)
            
            logger.info("Comprehensive analysis completed successfully!")
            return analysis_results
            
        except Exception as e:
            logger.error(f"Comprehensive analysis failed: {e}")
            raise
    
    def _detect_weather_events(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Detect significant weather events."""
        
        events = []
        
        # Temperature events
        if 'temperature' in data.columns:
            temp = data['temperature']
            temp_mean = temp.mean()
            temp_std = temp.std()
            
            # Heat waves (sustained high temperatures)
            heat_threshold = temp_mean + 2 * temp_std
            heat_wave_periods = []
            current_period = None
            
            for i, (timestamp, temp_val) in enumerate(zip(data['timestamp'], temp)):
                if temp_val > heat_threshold:
                    if current_period is None:
                        current_period = {'start': timestamp, 'start_idx': i, 'max_temp': temp_val}
                    else:
                        current_period['max_temp'] = max(current_period['max_temp'], temp_val)
                else:
                    if current_period is not None:
                        current_period['end'] = data['timestamp'].iloc[i-1]
                        current_period['duration'] = i - current_period['start_idx']
                        if current_period['duration'] >= 6:  # At least 6 hours
                            heat_wave_periods.append(current_period)
                        current_period = None
            
            for period in heat_wave_periods:
                events.append({
                    'type': 'heat_wave',
                    'start': period['start'].isoformat(),
                    'end': period['end'].isoformat(),
                    'duration_hours': period['duration'],
                    'max_temperature': float(period['max_temp']),
                    'severity': 'extreme' if period['max_temp'] > temp_mean + 3 * temp_std else 'high'
                })
        
        # Precipitation events
        if 'precipitation' in data.columns:
            precip = data['precipitation']
            heavy_rain_threshold = precip.quantile(0.95)
            
            rain_events = []
            current_event = None
            
            for i, (timestamp, precip_val) in enumerate(zip(data['timestamp'], precip)):
                if precip_val > 0.1:  # Some precipitation
                    if current_event is None:
                        current_event = {'start': timestamp, 'start_idx': i, 'total': precip_val, 'max_rate': precip_val}
                    else:
                        current_event['total'] += precip_val
                        current_event['max_rate'] = max(current_event['max_rate'], precip_val)
                else:
                    if current_event is not None:
                        current_event['end'] = data['timestamp'].iloc[i-1]
                        current_event['duration'] = i - current_event['start_idx']
                        if current_event['duration'] >= 3:  # At least 3 hours
                            rain_events.append(current_event)
                        current_event = None
            
            for event in rain_events:
                events.append({
                    'type': 'precipitation',
                    'start': event['start'].isoformat(),
                    'end': event['end'].isoformat(),
                    'duration_hours': event['duration'],
                    'total_precipitation': float(event['total']),
                    'max_rate': float(event['max_rate']),
                    'severity': 'heavy' if event['max_rate'] > heavy_rain_threshold else 'moderate'
                })
        
        # Wind events
        if 'wind_speed' in data.columns:
            wind = data['wind_speed']
            high_wind_threshold = wind.quantile(0.9)
            
            for i, (timestamp, wind_val) in enumerate(zip(data['timestamp'], wind)):
                if wind_val > high_wind_threshold:
                    events.append({
                        'type': 'high_wind',
                        'timestamp': timestamp.isoformat(),
                        'wind_speed': float(wind_val),
                        'severity': 'extreme' if wind_val > wind.quantile(0.99) else 'high'
                    })
        
        return {
            'total_events': len(events),
            'events': events[:100],  # Limit to 100 events
            'event_types': list(set([e['type'] for e in events])),
            'summary': {
                'heat_waves': len([e for e in events if e['type'] == 'heat_wave']),
                'precipitation_events': len([e for e in events if e['type'] == 'precipitation']),
                'high_wind_events': len([e for e in events if e['type'] == 'high_wind'])
            }
        }
    
    def _analyze_air_quality(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze air quality patterns and correlations."""
        
        aqi = data['air_quality_index']
        
        # AQI categories
        categories = {
            'good': (0, 50),
            'moderate': (51, 100),
            'unhealthy_sensitive': (101, 150),
            'unhealthy': (151, 200),
            'very_unhealthy': (201, 300),
            'hazardous': (301, 500)
        }
        
        category_counts = {}
        for category, (low, high) in categories.items():
            count = len(aqi[(aqi >= low) & (aqi <= high)])
            category_counts[category] = {
                'count': count,
                'percentage': float(count / len(aqi) * 100)
            }
        
        # Correlations with weather
        correlations = {}
        weather_vars = ['temperature', 'humidity', 'wind_speed', 'pressure']
        
        for var in weather_vars:
            if var in data.columns:
                corr = aqi.corr(data[var])
                correlations[var] = {
                    'correlation': float(corr),
                    'strength': 'strong' if abs(corr) > 0.7 else 'moderate' if abs(corr) > 0.3 else 'weak'
                }
        
        return {
            'statistics': {
                'mean': float(aqi.mean()),
                'median': float(aqi.median()),
                'std': float(aqi.std()),
                'min': float(aqi.min()),
                'max': float(aqi.max())
            },
            'categories': category_counts,
            'correlations': correlations,
            'trends': {
                'daily_pattern': [float(aqi[aqi.index % 24 == h].mean()) for h in range(24)],
                'weekly_pattern': [float(aqi[aqi.index % (24*7) == d].mean()) for d in range(0, 24*7, 24)]
            }
        }
    
    def _generate_insights(self, analysis_results: Dict[str, Any]) -> List[str]:
        """Generate human-readable insights from analysis results."""
        
        insights = []
        
        # Data quality insight
        data_points = analysis_results['metadata']['data_points']
        duration = analysis_results['metadata']['time_range']['duration_hours']
        insights.append(f"Analyzed {data_points:,} data points spanning {duration:.1f} hours ({duration/24:.1f} days)")
        
        # Temperature insights
        if 'temperature' in analysis_results['statistics']:
            temp_stats = analysis_results['statistics']['temperature']
            insights.append(f"Temperature ranged from {temp_stats['min']:.1f}°C to {temp_stats['max']:.1f}°C with an average of {temp_stats['mean']:.1f}°C")
            
            if temp_stats['range'] > 30:
                insights.append("Large temperature variations detected, indicating diverse weather conditions")
        
        # Pattern insights
        if 'patterns' in analysis_results:
            for var, patterns in analysis_results['patterns'].items():
                detected = patterns.get('detected_patterns', [])
                if detected:
                    insights.append(f"{var.title()} shows {', '.join(detected)} patterns")
        
        # Correlation insights
        if 'correlations' in analysis_results:
            strong_corrs = analysis_results['correlations']['strong_correlations']
            if strong_corrs:
                top_corr = strong_corrs[0]
                insights.append(f"Strongest correlation found between {top_corr['variable1']} and {top_corr['variable2']} ({top_corr['correlation']:.2f})")
        
        # Weather events insights
        if 'weather_events' in analysis_results:
            events = analysis_results['weather_events']
            if events['total_events'] > 0:
                insights.append(f"Detected {events['total_events']} weather events including {', '.join(events['event_types'])}")
        
        # Air quality insights
        if 'air_quality' in analysis_results:
            aqi_stats = analysis_results['air_quality']['statistics']
            good_pct = analysis_results['air_quality']['categories']['good']['percentage']
            insights.append(f"Air quality was good {good_pct:.1f}% of the time (average AQI: {aqi_stats['mean']:.0f})")
        
        return insights

async def main():
    """Main demonstration function."""
    
    print("📊 Weather Analytics Engine - Step 8 Demonstration")
    print("=" * 60)
    
    try:
        # Initialize analytics engine
        print("Initializing analytics engine...")
        analytics = WeatherAnalytics()
        print("✓ Analytics engine initialized")
        
        # Run comprehensive analysis
        print("\nRunning comprehensive weather data analysis...")
        results = await analytics.comprehensive_analysis()
        
        # Display results summary
        print("\n📈 Analysis Results Summary:")
        print(f"  • Data points analyzed: {results['metadata']['data_points']:,}")
        print(f"  • Time span: {results['metadata']['time_range']['duration_hours']:.1f} hours")
        print(f"  • Variables analyzed: {len(results['metadata']['variables'])}")
        
        print("\n🔍 Key Statistics:")
        for var, stats in results['statistics'].items():
            if isinstance(stats, dict) and 'mean' in stats:
                print(f"  • {var.title()}: μ={stats['mean']:.2f}, σ={stats['std']:.2f}, range=[{stats['min']:.2f}, {stats['max']:.2f}]")
        
        print("\n🌡️ Pattern Detection:")
        pattern_count = 0
        for var, patterns in results.get('patterns', {}).items():
            detected = patterns.get('detected_patterns', [])
            if detected:
                print(f"  • {var.title()}: {', '.join(detected)}")
                pattern_count += len(detected)
        print(f"  • Total patterns detected: {pattern_count}")
        
        print("\n🔗 Strongest Correlations:")
        strong_corrs = results.get('correlations', {}).get('strong_correlations', [])[:5]
        for corr in strong_corrs:
            print(f"  • {corr['variable1']} ↔ {corr['variable2']}: {corr['correlation']:.3f} ({corr['strength']})")
        
        print("\n🌪️ Weather Events:")
        events = results.get('weather_events', {})
        if events:
            print(f"  • Total events detected: {events.get('total_events', 0)}")
            for event_type, count in events.get('summary', {}).items():
                print(f"  • {event_type.replace('_', ' ').title()}: {count}")
        
        print("\n💡 Key Insights:")
        for i, insight in enumerate(results.get('insights', []), 1):
            print(f"  {i}. {insight}")
        
        print("\n✅ Step 8: Advanced Analytics & Reporting - COMPLETED!")
        print("\nStep 8 Features Implemented:")
        print("  ✓ Comprehensive statistical analysis")
        print("  ✓ Pattern and seasonality detection")
        print("  ✓ Correlation analysis between variables")
        print("  ✓ Time series decomposition")
        print("  ✓ Weather event detection")
        print("  ✓ Air quality analysis")
        print("  ✓ Automated insight generation")
        print("  ✓ Advanced analytics engine")
        
        return results
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise

if __name__ == "__main__":
    asyncio.run(main())
