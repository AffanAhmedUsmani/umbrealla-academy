"""
Anomaly Detector
Advanced anomaly detection for weather monitoring systems.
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
    from scipy.spatial.distance import mahalanobis
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

# Machine learning imports
try:
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import DBSCAN
    from sklearn.covariance import EllipticEnvelope
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

logger = logging.getLogger(__name__)

class AnomalyDetector:
    """Advanced anomaly detection system for weather data."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize the anomaly detector."""
        self.config_path = config_path or "config/anomaly/anomaly_config.json"
        self.config = self._load_config()
        
        # Detection models
        self.models: Dict[str, Any] = {}
        self.scalers: Dict[str, Any] = {}
        self.thresholds: Dict[str, Dict[str, float]] = {}
        
        # Anomaly history
        self.anomaly_history: List[Dict[str, Any]] = []
        self.detection_stats: Dict[str, Any] = {}
        
        # Detection methods configuration
        self.methods = self.config.get("detection_methods", {})
        
        logger.info("AnomalyDetector initialized")
    
    def _load_config(self) -> Dict[str, Any]:
        """Load anomaly detection configuration."""
        try:
            if Path(self.config_path).exists():
                with open(self.config_path, 'r') as f:
                    return json.load(f)
            else:
                return self._get_default_config()
        except Exception as e:
            logger.warning(f"Failed to load anomaly config: {e}, using defaults")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default anomaly detection configuration."""
        return {
            "detection_methods": {
                "statistical": {
                    "enabled": True,
                    "z_score_threshold": 3.0,
                    "iqr_multiplier": 1.5,
                    "use_modified_z_score": True
                },
                "isolation_forest": {
                    "enabled": True,
                    "contamination": 0.1,
                    "n_estimators": 100,
                    "max_samples": "auto"
                },
                "multivariate": {
                    "enabled": True,
                    "mahalanobis_threshold": 3.0,
                    "elliptic_envelope_contamination": 0.1
                },
                "clustering": {
                    "enabled": True,
                    "dbscan_eps": 0.5,
                    "dbscan_min_samples": 5
                }
            },
            "thresholds": {
                "temperature": {"min": -20, "max": 50},
                "humidity": {"min": 0, "max": 100},
                "pressure": {"min": 950, "max": 1050},
                "wind_speed": {"min": 0, "max": 50},
                "precipitation": {"max": 100}
            },
            "detection_settings": {
                "window_size": 100,
                "min_data_points": 50,
                "sensitivity": "medium",
                "ensemble_voting": True,
                "confidence_threshold": 0.7
            },
            "alert_settings": {
                "enable_alerts": True,
                "severity_levels": ["low", "medium", "high", "critical"],
                "alert_cooldown": 300,  # seconds
                "max_alerts_per_hour": 10
            }
        }
    
    def detect_anomalies(self, data: pd.DataFrame, 
                        target_columns: Optional[List[str]] = None,
                        method: str = 'ensemble') -> Dict[str, Any]:
        """Detect anomalies in weather data using specified method(s)."""
        
        if len(data) < self.config["detection_settings"]["min_data_points"]:
            raise ValueError(f"Insufficient data for anomaly detection. Need at least {self.config['detection_settings']['min_data_points']} points.")
        
        if target_columns is None:
            numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()
            if 'timestamp' in numeric_columns:
                numeric_columns.remove('timestamp')
            target_columns = numeric_columns
        
        detection_results = {
            'detection_timestamp': datetime.now().isoformat(),
            'data_period': {
                'start': data['timestamp'].min().isoformat(),
                'end': data['timestamp'].max().isoformat(),
                'data_points': len(data)
            },
            'method': method,
            'anomalies': [],
            'summary': {},
            'method_results': {}
        }
        
        # Apply detection method(s)
        if method == 'ensemble':
            detection_results = self._ensemble_detection(data, target_columns, detection_results)
        elif method == 'statistical':
            detection_results = self._statistical_detection(data, target_columns, detection_results)
        elif method == 'isolation_forest':
            detection_results = self._isolation_forest_detection(data, target_columns, detection_results)
        elif method == 'multivariate':
            detection_results = self._multivariate_detection(data, target_columns, detection_results)
        elif method == 'clustering':
            detection_results = self._clustering_detection(data, target_columns, detection_results)
        else:
            raise ValueError(f"Unknown detection method: {method}")
        
        # Generate summary
        detection_results['summary'] = self._generate_detection_summary(detection_results)
        
        # Update history
        self._update_anomaly_history(detection_results)
        
        return detection_results
    
    def _ensemble_detection(self, data: pd.DataFrame, target_columns: List[str], 
                           results: Dict[str, Any]) -> Dict[str, Any]:
        """Ensemble anomaly detection combining multiple methods."""
        
        method_results = {}
        ensemble_scores = np.zeros(len(data))
        method_count = 0
        
        # Statistical detection
        if self.methods.get("statistical", {}).get("enabled", True):
            try:
                stat_results = self._statistical_detection(data, target_columns, {})
                method_results['statistical'] = stat_results
                
                # Convert anomalies to scores
                stat_scores = np.zeros(len(data))
                for anomaly in stat_results.get('anomalies', []):
                    if 'index' in anomaly:
                        stat_scores[anomaly['index']] = anomaly.get('severity_score', 1.0)
                
                ensemble_scores += stat_scores
                method_count += 1
            except Exception as e:
                logger.warning(f"Statistical detection failed: {e}")
        
        # Isolation Forest detection
        if self.methods.get("isolation_forest", {}).get("enabled", True) and SKLEARN_AVAILABLE:
            try:
                iso_results = self._isolation_forest_detection(data, target_columns, {})
                method_results['isolation_forest'] = iso_results
                
                # Convert anomalies to scores
                iso_scores = np.zeros(len(data))
                for anomaly in iso_results.get('anomalies', []):
                    if 'index' in anomaly:
                        iso_scores[anomaly['index']] = anomaly.get('severity_score', 1.0)
                
                ensemble_scores += iso_scores
                method_count += 1
            except Exception as e:
                logger.warning(f"Isolation Forest detection failed: {e}")
        
        # Multivariate detection
        if self.methods.get("multivariate", {}).get("enabled", True) and SCIPY_AVAILABLE:
            try:
                multi_results = self._multivariate_detection(data, target_columns, {})
                method_results['multivariate'] = multi_results
                
                # Convert anomalies to scores
                multi_scores = np.zeros(len(data))
                for anomaly in multi_results.get('anomalies', []):
                    if 'index' in anomaly:
                        multi_scores[anomaly['index']] = anomaly.get('severity_score', 1.0)
                
                ensemble_scores += multi_scores
                method_count += 1
            except Exception as e:
                logger.warning(f"Multivariate detection failed: {e}")
        
        # Normalize ensemble scores
        if method_count > 0:
            ensemble_scores = ensemble_scores / method_count
        
        # Find ensemble anomalies
        confidence_threshold = self.config["detection_settings"]["confidence_threshold"]
        anomaly_indices = np.where(ensemble_scores > confidence_threshold)[0]
        
        anomalies = []
        for idx in anomaly_indices:
            timestamp = data['timestamp'].iloc[idx] if 'timestamp' in data.columns else pd.Timestamp.now()
            
            anomaly = {
                'index': int(idx),
                'timestamp': timestamp.isoformat(),
                'method': 'ensemble',
                'confidence': float(ensemble_scores[idx]),
                'severity': self._calculate_severity(ensemble_scores[idx]),
                'values': {}
            }
            
            # Add values for all target columns
            for col in target_columns:
                if col in data.columns:
                    anomaly['values'][col] = float(data[col].iloc[idx])
            
            anomalies.append(anomaly)
        
        results['anomalies'] = anomalies
        results['method_results'] = method_results
        results['ensemble_scores'] = ensemble_scores.tolist()
        
        return results
    
    def _statistical_detection(self, data: pd.DataFrame, target_columns: List[str], 
                              results: Dict[str, Any]) -> Dict[str, Any]:
        """Statistical anomaly detection using z-scores and IQR."""
        
        anomalies = []
        z_threshold = self.methods.get("statistical", {}).get("z_score_threshold", 3.0)
        iqr_multiplier = self.methods.get("statistical", {}).get("iqr_multiplier", 1.5)
        
        for column in target_columns:
            if column not in data.columns:
                continue
            
            series = data[column].dropna()
            
            # Z-score detection
            if len(series) > 10:
                z_scores = np.abs(stats.zscore(series))
                z_anomalies = np.where(z_scores > z_threshold)[0]
                
                for idx in z_anomalies:
                    actual_idx = series.index[idx]
                    timestamp = data['timestamp'].iloc[actual_idx] if 'timestamp' in data.columns else pd.Timestamp.now()
                    
                    anomaly = {
                        'index': int(actual_idx),
                        'timestamp': timestamp.isoformat(),
                        'method': 'z_score',
                        'variable': column,
                        'value': float(series.iloc[idx]),
                        'z_score': float(z_scores[idx]),
                        'severity_score': min(float(z_scores[idx] / z_threshold), 3.0),
                        'severity': self._calculate_severity(z_scores[idx] / z_threshold)
                    }
                    anomalies.append(anomaly)
            
            # IQR detection
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - iqr_multiplier * IQR
            upper_bound = Q3 + iqr_multiplier * IQR
            
            iqr_anomalies = series[(series < lower_bound) | (series > upper_bound)]
            
            for idx in iqr_anomalies.index:
                if idx < len(data):  # Ensure index is valid
                    timestamp = data['timestamp'].iloc[idx] if 'timestamp' in data.columns else pd.Timestamp.now()
                    
                    # Calculate how far outside the bounds
                    value = iqr_anomalies.loc[idx]
                    if value < lower_bound:
                        distance = (lower_bound - value) / IQR
                    else:
                        distance = (value - upper_bound) / IQR
                    
                    anomaly = {
                        'index': int(idx),
                        'timestamp': timestamp.isoformat(),
                        'method': 'iqr',
                        'variable': column,
                        'value': float(value),
                        'bounds': {'lower': float(lower_bound), 'upper': float(upper_bound)},
                        'distance_from_bound': float(distance),
                        'severity_score': min(float(distance), 3.0),
                        'severity': self._calculate_severity(distance)
                    }
                    anomalies.append(anomaly)
        
        results['anomalies'] = anomalies
        return results
    
    def _isolation_forest_detection(self, data: pd.DataFrame, target_columns: List[str], 
                                   results: Dict[str, Any]) -> Dict[str, Any]:
        """Isolation Forest anomaly detection."""
        
        if not SKLEARN_AVAILABLE:
            logger.warning("Scikit-learn not available for Isolation Forest detection")
            results['anomalies'] = []
            return results
        
        # Prepare data
        feature_data = data[target_columns].fillna(0)
        
        if len(feature_data) < 50:  # Need sufficient data for Isolation Forest
            results['anomalies'] = []
            return results
        
        try:
            # Scale features
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(feature_data)
            
            # Fit Isolation Forest
            contamination = self.methods.get("isolation_forest", {}).get("contamination", 0.1)
            n_estimators = self.methods.get("isolation_forest", {}).get("n_estimators", 100)
            
            iso_forest = IsolationForest(
                contamination=contamination,
                n_estimators=n_estimators,
                random_state=42
            )
            
            predictions = iso_forest.fit_predict(scaled_data)
            anomaly_scores = iso_forest.decision_function(scaled_data)
            
            # Find anomalies (predictions == -1)
            anomaly_indices = np.where(predictions == -1)[0]
            
            anomalies = []
            for idx in anomaly_indices:
                timestamp = data['timestamp'].iloc[idx] if 'timestamp' in data.columns else pd.Timestamp.now()
                
                # Convert decision function score to severity score
                score = float(-anomaly_scores[idx])  # More negative = more anomalous
                
                anomaly = {
                    'index': int(idx),
                    'timestamp': timestamp.isoformat(),
                    'method': 'isolation_forest',
                    'anomaly_score': score,
                    'severity_score': min(score * 2, 3.0),  # Scale to 0-3 range
                    'severity': self._calculate_severity(score * 2),
                    'values': {}
                }
                
                # Add values for all target columns
                for col in target_columns:
                    if col in data.columns:
                        anomaly['values'][col] = float(data[col].iloc[idx])
                
                anomalies.append(anomaly)
            
            results['anomalies'] = anomalies
            
        except Exception as e:
            logger.error(f"Isolation Forest detection failed: {e}")
            results['anomalies'] = []
        
        return results
    
    def _multivariate_detection(self, data: pd.DataFrame, target_columns: List[str], 
                               results: Dict[str, Any]) -> Dict[str, Any]:
        """Multivariate anomaly detection using Mahalanobis distance."""
        
        if not SCIPY_AVAILABLE:
            logger.warning("SciPy not available for multivariate detection")
            results['anomalies'] = []
            return results
        
        if len(target_columns) < 2:  # Need at least 2 variables for multivariate
            results['anomalies'] = []
            return results
        
        # Prepare data
        feature_data = data[target_columns].fillna(0)
        
        if len(feature_data) < 30:  # Need sufficient data for covariance estimation
            results['anomalies'] = []
            return results
        
        try:
            # Calculate Mahalanobis distances
            mean = feature_data.mean()
            cov_matrix = feature_data.cov()
            
            # Check if covariance matrix is invertible
            if np.linalg.det(cov_matrix) == 0:
                # Add small regularization to diagonal
                cov_matrix += np.eye(len(cov_matrix)) * 1e-6
            
            inv_cov_matrix = np.linalg.inv(cov_matrix)
            
            mahal_distances = []
            for idx, row in feature_data.iterrows():
                diff = row - mean
                mahal_dist = np.sqrt(mahalanobis(diff, mean, inv_cov_matrix))
                mahal_distances.append(mahal_dist)
            
            mahal_distances = np.array(mahal_distances)
            
            # Find anomalies using threshold
            threshold = self.methods.get("multivariate", {}).get("mahalanobis_threshold", 3.0)
            anomaly_indices = np.where(mahal_distances > threshold)[0]
            
            anomalies = []
            for idx in anomaly_indices:
                actual_idx = feature_data.index[idx]
                timestamp = data['timestamp'].iloc[actual_idx] if 'timestamp' in data.columns else pd.Timestamp.now()
                
                anomaly = {
                    'index': int(actual_idx),
                    'timestamp': timestamp.isoformat(),
                    'method': 'mahalanobis',
                    'mahalanobis_distance': float(mahal_distances[idx]),
                    'severity_score': min(float(mahal_distances[idx] / threshold), 3.0),
                    'severity': self._calculate_severity(mahal_distances[idx] / threshold),
                    'values': {}
                }
                
                # Add values for all target columns
                for col in target_columns:
                    if col in data.columns:
                        anomaly['values'][col] = float(data[col].iloc[actual_idx])
                
                anomalies.append(anomaly)
            
            results['anomalies'] = anomalies
            
        except Exception as e:
            logger.error(f"Multivariate detection failed: {e}")
            results['anomalies'] = []
        
        return results
    
    def _clustering_detection(self, data: pd.DataFrame, target_columns: List[str], 
                             results: Dict[str, Any]) -> Dict[str, Any]:
        """Clustering-based anomaly detection using DBSCAN."""
        
        if not SKLEARN_AVAILABLE:
            logger.warning("Scikit-learn not available for clustering detection")
            results['anomalies'] = []
            return results
        
        # Prepare data
        feature_data = data[target_columns].fillna(0)
        
        if len(feature_data) < 20:  # Need sufficient data for clustering
            results['anomalies'] = []
            return results
        
        try:
            # Scale features
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(feature_data)
            
            # Apply DBSCAN clustering
            eps = self.methods.get("clustering", {}).get("dbscan_eps", 0.5)
            min_samples = self.methods.get("clustering", {}).get("dbscan_min_samples", 5)
            
            dbscan = DBSCAN(eps=eps, min_samples=min_samples)
            cluster_labels = dbscan.fit_predict(scaled_data)
            
            # Points with label -1 are considered anomalies
            anomaly_indices = np.where(cluster_labels == -1)[0]
            
            anomalies = []
            for idx in anomaly_indices:
                actual_idx = feature_data.index[idx]
                timestamp = data['timestamp'].iloc[actual_idx] if 'timestamp' in data.columns else pd.Timestamp.now()
                
                # Calculate distance to nearest cluster center as severity measure
                cluster_centers = []
                for label in set(cluster_labels):
                    if label != -1:  # Exclude noise points
                        cluster_points = scaled_data[cluster_labels == label]
                        if len(cluster_points) > 0:
                            cluster_centers.append(np.mean(cluster_points, axis=0))
                
                if cluster_centers:
                    point = scaled_data[idx]
                    distances = [np.linalg.norm(point - center) for center in cluster_centers]
                    min_distance = min(distances)
                else:
                    min_distance = 1.0
                
                anomaly = {
                    'index': int(actual_idx),
                    'timestamp': timestamp.isoformat(),
                    'method': 'dbscan_clustering',
                    'cluster_label': int(cluster_labels[idx]),
                    'distance_to_cluster': float(min_distance),
                    'severity_score': min(float(min_distance), 3.0),
                    'severity': self._calculate_severity(min_distance),
                    'values': {}
                }
                
                # Add values for all target columns
                for col in target_columns:
                    if col in data.columns:
                        anomaly['values'][col] = float(data[col].iloc[actual_idx])
                
                anomalies.append(anomaly)
            
            results['anomalies'] = anomalies
            
        except Exception as e:
            logger.error(f"Clustering detection failed: {e}")
            results['anomalies'] = []
        
        return results
    
    def _calculate_severity(self, score: float) -> str:
        """Calculate severity level based on anomaly score."""
        
        if score <= 1.0:
            return 'low'
        elif score <= 2.0:
            return 'medium'
        elif score <= 3.0:
            return 'high'
        else:
            return 'critical'
    
    def _generate_detection_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate summary of anomaly detection results."""
        
        anomalies = results.get('anomalies', [])
        
        summary = {
            'total_anomalies': len(anomalies),
            'detection_rate': len(anomalies) / results['data_period']['data_points'] * 100,
            'severity_distribution': {'low': 0, 'medium': 0, 'high': 0, 'critical': 0},
            'method_breakdown': {},
            'time_distribution': {},
            'variable_breakdown': {}
        }
        
        # Count severity levels
        for anomaly in anomalies:
            severity = anomaly.get('severity', 'low')
            summary['severity_distribution'][severity] += 1
        
        # Count by method
        for anomaly in anomalies:
            method = anomaly.get('method', 'unknown')
            summary['method_breakdown'][method] = summary['method_breakdown'].get(method, 0) + 1
        
        # Count by variable (for single-variable methods)
        for anomaly in anomalies:
            if 'variable' in anomaly:
                var = anomaly['variable']
                summary['variable_breakdown'][var] = summary['variable_breakdown'].get(var, 0) + 1
        
        return summary
    
    def _update_anomaly_history(self, results: Dict[str, Any]) -> None:
        """Update anomaly detection history."""
        
        history_entry = {
            'timestamp': results['detection_timestamp'],
            'method': results['method'],
            'anomaly_count': len(results['anomalies']),
            'detection_rate': results['summary']['detection_rate'],
            'severity_distribution': results['summary']['severity_distribution']
        }
        
        self.anomaly_history.append(history_entry)
        
        # Keep only recent history (last 100 detections)
        if len(self.anomaly_history) > 100:
            self.anomaly_history = self.anomaly_history[-100:]
    
    def get_anomaly_statistics(self) -> Dict[str, Any]:
        """Get statistics about historical anomaly detection."""
        
        if not self.anomaly_history:
            return {'message': 'No anomaly detection history available'}
        
        total_detections = len(self.anomaly_history)
        total_anomalies = sum(entry['anomaly_count'] for entry in self.anomaly_history)
        avg_detection_rate = np.mean([entry['detection_rate'] for entry in self.anomaly_history])
        
        # Severity aggregation
        severity_totals = {'low': 0, 'medium': 0, 'high': 0, 'critical': 0}
        for entry in self.anomaly_history:
            for severity, count in entry['severity_distribution'].items():
                severity_totals[severity] += count
        
        return {
            'total_detection_runs': total_detections,
            'total_anomalies_detected': total_anomalies,
            'average_detection_rate': avg_detection_rate,
            'average_anomalies_per_run': total_anomalies / total_detections,
            'severity_distribution': severity_totals,
            'most_recent_detection': self.anomaly_history[-1]['timestamp']
        }
    
    def generate_sample_data_with_anomalies(self, n_samples: int = 1000, 
                                          anomaly_rate: float = 0.05) -> pd.DataFrame:
        """Generate sample weather data with injected anomalies for testing."""
        
        np.random.seed(42)
        
        # Generate normal weather data
        timestamps = pd.date_range(start=datetime.now() - timedelta(hours=n_samples), 
                                 periods=n_samples, freq='H')
        
        # Normal patterns
        hours = np.arange(n_samples)
        daily_pattern = np.sin(2 * np.pi * hours / 24)
        
        # Temperature
        base_temp = 20 + 8 * daily_pattern + np.random.normal(0, 2, n_samples)
        
        # Humidity (inverse correlation with temperature)
        humidity = 60 - 0.5 * (base_temp - 20) + np.random.normal(0, 5, n_samples)
        humidity = np.clip(humidity, 10, 95)
        
        # Pressure
        pressure = 1013.25 + np.random.normal(0, 5, n_samples)
        
        # Wind speed
        wind_speed = np.abs(5 + 3 * daily_pattern + np.random.exponential(2, n_samples))
        
        # Inject anomalies
        n_anomalies = int(n_samples * anomaly_rate)
        anomaly_indices = np.random.choice(n_samples, n_anomalies, replace=False)
        
        for idx in anomaly_indices:
            anomaly_type = np.random.choice(['temperature_spike', 'humidity_drop', 'pressure_anomaly', 'wind_burst'])
            
            if anomaly_type == 'temperature_spike':
                base_temp[idx] += np.random.choice([15, -15])  # Extreme temperature
            elif anomaly_type == 'humidity_drop':
                humidity[idx] = np.random.uniform(5, 15)  # Very low humidity
            elif anomaly_type == 'pressure_anomaly':
                pressure[idx] += np.random.choice([50, -50])  # Pressure anomaly
            elif anomaly_type == 'wind_burst':
                wind_speed[idx] = np.random.uniform(30, 50)  # Strong winds
        
        data = pd.DataFrame({
            'timestamp': timestamps,
            'temperature': base_temp,
            'humidity': humidity,
            'pressure': pressure,
            'wind_speed': wind_speed
        })
        
        return data

async def main():
    """Main demonstration function."""
    
    print("🔍 Anomaly Detector - Step 8 Component Demonstration")
    print("=" * 60)
    
    try:
        # Initialize anomaly detector
        print("Initializing anomaly detector...")
        detector = AnomalyDetector()
        print("✓ Anomaly detector initialized")
        
        # Generate sample data with anomalies
        print("\nGenerating sample weather data with anomalies...")
        data = detector.generate_sample_data_with_anomalies(1000, anomaly_rate=0.08)
        print(f"✓ Generated {len(data)} data points with ~8% anomaly rate")
        
        # Test different detection methods
        methods = ['statistical', 'ensemble']
        if SKLEARN_AVAILABLE:
            methods.extend(['isolation_forest', 'clustering'])
        if SCIPY_AVAILABLE:
            methods.append('multivariate')
        
        print(f"\n🔍 Testing {len(methods)} detection methods...")
        
        all_results = {}
        for method in methods:
            print(f"\n📊 {method.upper()} Detection:")
            try:
                results = detector.detect_anomalies(data, method=method)
                all_results[method] = results
                
                anomaly_count = len(results['anomalies'])
                detection_rate = results['summary']['detection_rate']
                severity_dist = results['summary']['severity_distribution']
                
                print(f"  • Anomalies detected: {anomaly_count}")
                print(f"  • Detection rate: {detection_rate:.2f}%")
                print(f"  • Severity distribution: Low={severity_dist['low']}, Medium={severity_dist['medium']}, High={severity_dist['high']}, Critical={severity_dist['critical']}")
                
                if results['anomalies']:
                    # Show a few examples
                    print("  • Sample anomalies:")
                    for i, anomaly in enumerate(results['anomalies'][:3]):
                        timestamp = anomaly['timestamp'][:19]  # Remove microseconds
                        severity = anomaly['severity']
                        if 'variable' in anomaly:
                            print(f"    {i+1}. {timestamp} - {anomaly['variable']} ({severity})")
                        else:
                            print(f"    {i+1}. {timestamp} - Multivariate ({severity})")
                
            except Exception as e:
                print(f"  ❌ {method} detection failed: {e}")
        
        # Compare methods
        if len(all_results) > 1:
            print(f"\n📈 Method Comparison:")
            for method, results in all_results.items():
                anomaly_count = len(results['anomalies'])
                detection_rate = results['summary']['detection_rate']
                high_severity = results['summary']['severity_distribution']['high'] + results['summary']['severity_distribution']['critical']
                print(f"  • {method.title()}: {anomaly_count} anomalies ({detection_rate:.1f}% rate, {high_severity} high/critical)")
        
        # Show detection statistics
        print(f"\n📊 Detection Statistics:")
        stats = detector.get_anomaly_statistics()
        if 'message' not in stats:
            print(f"  • Total detection runs: {stats['total_detection_runs']}")
            print(f"  • Total anomalies detected: {stats['total_anomalies_detected']}")
            print(f"  • Average detection rate: {stats['average_detection_rate']:.2f}%")
            print(f"  • Average anomalies per run: {stats['average_anomalies_per_run']:.1f}")
        
        # Show configuration
        print(f"\n⚙️ Detector Configuration:")
        print(f"  • Methods enabled: {len([m for m, config in detector.methods.items() if config.get('enabled', True)])}")
        print(f"  • Minimum data points: {detector.config['detection_settings']['min_data_points']}")
        print(f"  • Sensitivity: {detector.config['detection_settings']['sensitivity']}")
        print(f"  • Confidence threshold: {detector.config['detection_settings']['confidence_threshold']}")
        
        print("\n✅ Step 8: Anomaly Detector - COMPLETED!")
        print("\nAnomaly Detector Features:")
        print("  ✓ Statistical anomaly detection (Z-score, IQR)")
        print("  ✓ Machine learning detection (Isolation Forest)")
        print("  ✓ Multivariate detection (Mahalanobis distance)")
        print("  ✓ Clustering-based detection (DBSCAN)")
        print("  ✓ Ensemble detection combining multiple methods")
        print("  ✓ Configurable severity levels")
        print("  ✓ Detection history tracking")
        print("  ✓ Sample data generation with controlled anomalies")
        
        return all_results
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise

if __name__ == "__main__":
    asyncio.run(main())
