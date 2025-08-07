"""
Model Monitoring Module
Real-time monitoring and performance tracking for ML models.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple, Union
import logging
from datetime import datetime, timedelta
from dataclasses import dataclass, field
import json
import sqlite3
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ML metrics
try:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

logger = logging.getLogger(__name__)

@dataclass
class MetricThreshold:
    """Threshold configuration for model metrics."""
    
    metric_name: str
    warning_threshold: float
    critical_threshold: float
    direction: str = "lower"  # "lower" means lower values are better

@dataclass
class MonitoringConfig:
    """Configuration for model monitoring."""
    
    # Monitoring settings
    enable_monitoring: bool = True
    monitoring_interval: int = 3600  # seconds
    
    # Performance thresholds
    metric_thresholds: List[MetricThreshold] = field(default_factory=lambda: [
        MetricThreshold("mae", 2.0, 5.0, "lower"),
        MetricThreshold("rmse", 3.0, 7.0, "lower"),
        MetricThreshold("r2", 0.7, 0.5, "higher")
    ])
    
    # Data drift detection
    enable_drift_detection: bool = True
    drift_threshold: float = 0.05
    
    # Alert settings
    enable_alerts: bool = True
    alert_methods: List[str] = field(default_factory=lambda: ["log", "file"])
    
    # Storage
    monitoring_db_path: str = "monitoring.db"
    log_predictions: bool = True
    log_metrics: bool = True

class PerformanceTracker:
    """Tracks model performance metrics over time."""
    
    def __init__(self, model_name: str, monitoring_config: MonitoringConfig):
        """Initialize performance tracker."""
        self.model_name = model_name
        self.config = monitoring_config
        
        # Performance history
        self.prediction_history: List[Dict[str, Any]] = []
        self.metric_history: List[Dict[str, Any]] = []
        self.alert_history: List[Dict[str, Any]] = []
        
        # Current statistics
        self.current_metrics: Dict[str, float] = {}
        self.baseline_metrics: Dict[str, float] = {}
        
        # Database connection
        self.db_path = self.config.monitoring_db_path
        self._init_database()
        
        logger.info(f"PerformanceTracker initialized for model: {model_name}")
    
    def _init_database(self):
        """Initialize monitoring database."""
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create predictions table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT,
                    timestamp DATETIME,
                    prediction REAL,
                    actual REAL,
                    features TEXT,
                    metadata TEXT
                )
            ''')
            
            # Create metrics table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT,
                    timestamp DATETIME,
                    metric_name TEXT,
                    metric_value REAL,
                    window_size INTEGER,
                    metadata TEXT
                )
            ''')
            
            # Create alerts table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT,
                    timestamp DATETIME,
                    alert_type TEXT,
                    severity TEXT,
                    message TEXT,
                    metric_values TEXT
                )
            ''')
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Failed to initialize monitoring database: {e}")
    
    def log_prediction(
        self,
        prediction: float,
        actual: Optional[float] = None,
        features: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """Log a prediction for monitoring."""
        
        if not self.config.log_predictions:
            return
        
        # Store in memory
        prediction_entry = {
            'timestamp': datetime.now(),
            'prediction': prediction,
            'actual': actual,
            'features': features or {},
            'metadata': metadata or {}
        }
        self.prediction_history.append(prediction_entry)
        
        # Store in database
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO predictions 
                (model_name, timestamp, prediction, actual, features, metadata)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                self.model_name,
                prediction_entry['timestamp'],
                prediction,
                actual,
                json.dumps(features) if features else None,
                json.dumps(metadata) if metadata else None
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Failed to log prediction to database: {e}")
    
    def calculate_metrics(
        self,
        window_size: Optional[int] = None,
        end_time: Optional[datetime] = None
    ) -> Dict[str, float]:
        """Calculate performance metrics for a time window."""
        
        if not self.prediction_history:
            return {}
        
        # Filter predictions with actual values
        predictions_with_actuals = [
            p for p in self.prediction_history 
            if p['actual'] is not None
        ]
        
        if not predictions_with_actuals:
            return {}
        
        # Apply time window filter
        if end_time:
            predictions_with_actuals = [
                p for p in predictions_with_actuals
                if p['timestamp'] <= end_time
            ]
        
        # Apply size window
        if window_size and len(predictions_with_actuals) > window_size:
            predictions_with_actuals = predictions_with_actuals[-window_size:]
        
        if not predictions_with_actuals:
            return {}
        
        # Extract predictions and actuals
        y_pred = np.array([p['prediction'] for p in predictions_with_actuals])
        y_true = np.array([p['actual'] for p in predictions_with_actuals])
        
        # Calculate metrics
        metrics = {}
        
        try:
            if SKLEARN_AVAILABLE:
                metrics['mae'] = mean_absolute_error(y_true, y_pred)
                metrics['rmse'] = np.sqrt(mean_squared_error(y_true, y_pred))
                metrics['r2'] = r2_score(y_true, y_pred)
            else:
                # Manual calculations
                metrics['mae'] = np.mean(np.abs(y_true - y_pred))
                metrics['rmse'] = np.sqrt(np.mean((y_true - y_pred) ** 2))
                
                # R2 calculation
                ss_res = np.sum((y_true - y_pred) ** 2)
                ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
                metrics['r2'] = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
            
            # Additional metrics
            residuals = y_true - y_pred
            metrics['mape'] = np.mean(np.abs(residuals / np.where(y_true != 0, y_true, 1))) * 100
            metrics['bias'] = np.mean(residuals)
            metrics['std_residuals'] = np.std(residuals)
            metrics['n_predictions'] = len(y_pred)
            
        except Exception as e:
            logger.error(f"Failed to calculate metrics: {e}")
            return {}
        
        return metrics
    
    def update_metrics(self, window_size: int = 100):
        """Update current performance metrics."""
        
        self.current_metrics = self.calculate_metrics(window_size=window_size)
        
        if self.config.log_metrics and self.current_metrics:
            # Store metrics in memory
            metric_entry = {
                'timestamp': datetime.now(),
                'metrics': self.current_metrics.copy(),
                'window_size': window_size
            }
            self.metric_history.append(metric_entry)
            
            # Store in database
            try:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                
                for metric_name, metric_value in self.current_metrics.items():
                    cursor.execute('''
                        INSERT INTO metrics 
                        (model_name, timestamp, metric_name, metric_value, window_size, metadata)
                        VALUES (?, ?, ?, ?, ?, ?)
                    ''', (
                        self.model_name,
                        metric_entry['timestamp'],
                        metric_name,
                        metric_value,
                        window_size,
                        json.dumps({'window_size': window_size})
                    ))
                
                conn.commit()
                conn.close()
                
            except Exception as e:
                logger.error(f"Failed to log metrics to database: {e}")
    
    def check_thresholds(self) -> List[Dict[str, Any]]:
        """Check if current metrics exceed configured thresholds."""
        
        alerts = []
        
        for threshold_config in self.config.metric_thresholds:
            metric_name = threshold_config.metric_name
            
            if metric_name not in self.current_metrics:
                continue
            
            current_value = self.current_metrics[metric_name]
            warning_threshold = threshold_config.warning_threshold
            critical_threshold = threshold_config.critical_threshold
            direction = threshold_config.direction
            
            alert = None
            
            if direction == "lower":
                # Lower values are better (e.g., MAE, RMSE)
                if current_value >= critical_threshold:
                    alert = {
                        'severity': 'critical',
                        'message': f"{metric_name.upper()} ({current_value:.4f}) exceeds critical threshold ({critical_threshold})"
                    }
                elif current_value >= warning_threshold:
                    alert = {
                        'severity': 'warning',
                        'message': f"{metric_name.upper()} ({current_value:.4f}) exceeds warning threshold ({warning_threshold})"
                    }
            else:
                # Higher values are better (e.g., R2)
                if current_value <= critical_threshold:
                    alert = {
                        'severity': 'critical',
                        'message': f"{metric_name.upper()} ({current_value:.4f}) below critical threshold ({critical_threshold})"
                    }
                elif current_value <= warning_threshold:
                    alert = {
                        'severity': 'warning',
                        'message': f"{metric_name.upper()} ({current_value:.4f}) below warning threshold ({warning_threshold})"
                    }
            
            if alert:
                alert.update({
                    'metric_name': metric_name,
                    'current_value': current_value,
                    'threshold_config': threshold_config,
                    'timestamp': datetime.now()
                })
                alerts.append(alert)
        
        return alerts
    
    def set_baseline(self, baseline_metrics: Dict[str, float]):
        """Set baseline metrics for comparison."""
        self.baseline_metrics = baseline_metrics.copy()
        logger.info(f"Baseline metrics set for {self.model_name}")
    
    def detect_performance_drift(self) -> Dict[str, Any]:
        """Detect significant performance drift from baseline."""
        
        if not self.baseline_metrics or not self.current_metrics:
            return {'drift_detected': False, 'reason': 'Insufficient data'}
        
        drift_detected = False
        drift_details = {}
        
        for metric_name in self.baseline_metrics:
            if metric_name not in self.current_metrics:
                continue
            
            baseline_value = self.baseline_metrics[metric_name]
            current_value = self.current_metrics[metric_name]
            
            # Calculate relative change
            if baseline_value != 0:
                relative_change = abs((current_value - baseline_value) / baseline_value)
            else:
                relative_change = abs(current_value)
            
            if relative_change > self.config.drift_threshold:
                drift_detected = True
                drift_details[metric_name] = {
                    'baseline': baseline_value,
                    'current': current_value,
                    'relative_change': relative_change,
                    'threshold': self.config.drift_threshold
                }
        
        return {
            'drift_detected': drift_detected,
            'drift_details': drift_details,
            'timestamp': datetime.now()
        }
    
    def get_performance_summary(self, window_size: int = 100) -> Dict[str, Any]:
        """Get comprehensive performance summary."""
        
        # Update metrics
        self.update_metrics(window_size)
        
        # Check for alerts
        alerts = self.check_thresholds()
        
        # Check for drift
        drift_result = self.detect_performance_drift()
        
        return {
            'model_name': self.model_name,
            'timestamp': datetime.now(),
            'current_metrics': self.current_metrics,
            'baseline_metrics': self.baseline_metrics,
            'alerts': alerts,
            'drift_detection': drift_result,
            'total_predictions': len(self.prediction_history),
            'predictions_with_actuals': len([p for p in self.prediction_history if p['actual'] is not None])
        }


class ModelMonitor:
    """Centralized monitoring for multiple models."""
    
    def __init__(self, config: MonitoringConfig):
        """Initialize model monitor."""
        self.config = config
        self.trackers: Dict[str, PerformanceTracker] = {}
        self.monitoring_active = False
        
        logger.info("ModelMonitor initialized")
    
    def register_model(self, model_name: str) -> PerformanceTracker:
        """Register a model for monitoring."""
        
        if model_name in self.trackers:
            logger.warning(f"Model {model_name} already registered")
            return self.trackers[model_name]
        
        tracker = PerformanceTracker(model_name, self.config)
        self.trackers[model_name] = tracker
        
        logger.info(f"Model {model_name} registered for monitoring")
        return tracker
    
    def log_prediction(
        self,
        model_name: str,
        prediction: float,
        actual: Optional[float] = None,
        **kwargs
    ):
        """Log prediction for a specific model."""
        
        if model_name not in self.trackers:
            self.register_model(model_name)
        
        self.trackers[model_name].log_prediction(prediction, actual, **kwargs)
    
    def update_all_metrics(self, window_size: int = 100):
        """Update metrics for all registered models."""
        
        for tracker in self.trackers.values():
            tracker.update_metrics(window_size)
    
    def check_all_alerts(self) -> Dict[str, List[Dict[str, Any]]]:
        """Check alerts for all models."""
        
        all_alerts = {}
        
        for model_name, tracker in self.trackers.items():
            tracker.update_metrics()
            alerts = tracker.check_thresholds()
            
            if alerts:
                all_alerts[model_name] = alerts
                
                # Process alerts
                for alert in alerts:
                    self._process_alert(model_name, alert)
        
        return all_alerts
    
    def _process_alert(self, model_name: str, alert: Dict[str, Any]):
        """Process an alert."""
        
        if not self.config.enable_alerts:
            return
        
        alert_message = f"[{alert['severity'].upper()}] Model {model_name}: {alert['message']}"
        
        # Log alert
        if "log" in self.config.alert_methods:
            if alert['severity'] == 'critical':
                logger.error(alert_message)
            else:
                logger.warning(alert_message)
        
        # Save to file
        if "file" in self.config.alert_methods:
            try:
                alert_file = Path("alerts.log")
                with open(alert_file, 'a') as f:
                    f.write(f"{datetime.now().isoformat()} - {alert_message}\n")
            except Exception as e:
                logger.error(f"Failed to write alert to file: {e}")
        
        # Store in database
        try:
            tracker = self.trackers[model_name]
            conn = sqlite3.connect(tracker.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO alerts 
                (model_name, timestamp, alert_type, severity, message, metric_values)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                model_name,
                alert['timestamp'],
                'threshold_violation',
                alert['severity'],
                alert['message'],
                json.dumps({
                    'metric_name': alert['metric_name'],
                    'current_value': alert['current_value']
                })
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Failed to store alert in database: {e}")
    
    def get_monitoring_dashboard(self) -> Dict[str, Any]:
        """Get comprehensive monitoring dashboard data."""
        
        dashboard_data = {
            'timestamp': datetime.now(),
            'models': {},
            'summary': {
                'total_models': len(self.trackers),
                'models_with_alerts': 0,
                'models_with_drift': 0,
                'total_predictions': 0
            }
        }
        
        for model_name, tracker in self.trackers.items():
            summary = tracker.get_performance_summary()
            dashboard_data['models'][model_name] = summary
            
            # Update summary stats
            if summary['alerts']:
                dashboard_data['summary']['models_with_alerts'] += 1
            
            if summary['drift_detection']['drift_detected']:
                dashboard_data['summary']['models_with_drift'] += 1
            
            dashboard_data['summary']['total_predictions'] += summary['total_predictions']
        
        return dashboard_data
    
    def export_monitoring_data(
        self,
        output_dir: str = "monitoring_export",
        include_predictions: bool = True,
        include_metrics: bool = True,
        include_alerts: bool = True
    ):
        """Export monitoring data to files."""
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        for model_name, tracker in self.trackers.items():
            try:
                conn = sqlite3.connect(tracker.db_path)
                
                if include_predictions:
                    predictions_df = pd.read_sql_query(
                        "SELECT * FROM predictions WHERE model_name = ?",
                        conn, params=(model_name,)
                    )
                    predictions_df.to_csv(
                        output_path / f"{model_name}_predictions_{timestamp}.csv",
                        index=False
                    )
                
                if include_metrics:
                    metrics_df = pd.read_sql_query(
                        "SELECT * FROM metrics WHERE model_name = ?",
                        conn, params=(model_name,)
                    )
                    metrics_df.to_csv(
                        output_path / f"{model_name}_metrics_{timestamp}.csv",
                        index=False
                    )
                
                if include_alerts:
                    alerts_df = pd.read_sql_query(
                        "SELECT * FROM alerts WHERE model_name = ?",
                        conn, params=(model_name,)
                    )
                    alerts_df.to_csv(
                        output_path / f"{model_name}_alerts_{timestamp}.csv",
                        index=False
                    )
                
                conn.close()
                
            except Exception as e:
                logger.error(f"Failed to export data for {model_name}: {e}")
        
        logger.info(f"Monitoring data exported to {output_dir}")


def create_model_monitor(
    enable_drift_detection: bool = True,
    monitoring_interval: int = 3600,
    **kwargs
) -> ModelMonitor:
    """Create a model monitor with common settings."""
    
    config = MonitoringConfig(
        enable_drift_detection=enable_drift_detection,
        monitoring_interval=monitoring_interval,
        **kwargs
    )
    
    return ModelMonitor(config)
