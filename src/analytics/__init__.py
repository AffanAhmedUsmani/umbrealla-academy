"""
Advanced Analytics Module
Provides comprehensive analytics, reporting, and business intelligence capabilities
for the weather monitoring system.
"""

from .weather_analytics import WeatherAnalytics
from .report_generator import ReportGenerator
from .dashboard_analytics import DashboardAnalytics
from .trend_analyzer import TrendAnalyzer
from .anomaly_detector import AnomalyDetector
from .business_intelligence import BusinessIntelligence
from .visualization_engine import VisualizationEngine

__version__ = "2.0.0"

__all__ = [
    'WeatherAnalytics',
    'ReportGenerator',
    'DashboardAnalytics',
    'TrendAnalyzer',
    'AnomalyDetector',
    'BusinessIntelligence',
    'VisualizationEngine'
]
