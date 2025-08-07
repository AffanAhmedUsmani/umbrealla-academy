"""
Dashboard Configuration
Configuration settings for the weather monitoring dashboard.
"""

import os
from typing import Dict, Any, List

class DashboardConfig:
    """Dashboard configuration settings."""
    
    # Streamlit Configuration
    STREAMLIT_CONFIG = {
        'page_title': "Weather Monitoring Dashboard",
        'page_icon': "🌤️",
        'layout': "wide",
        'initial_sidebar_state': "expanded"
    }
    
    # Dashboard Settings
    DASHBOARD_SETTINGS = {
        'default_refresh_interval': 30,  # seconds
        'max_data_points': 1000,
        'default_time_range': 'Last 24 Hours',
        'auto_refresh_default': True
    }
    
    # Chart Configuration
    CHART_CONFIG = {
        'default_height': 400,
        'color_scheme': {
            'temperature': '#FF6B6B',
            'humidity': '#4ECDC4',
            'pressure': '#45B7D1',
            'wind_speed': '#96CEB4',
            'precipitation': '#FFEAA7',
            'forecast': '#A29BFE',
            'anomaly': '#FD79A8'
        },
        'plotly_theme': 'plotly_white'
    }
    
    # Data Source Configuration
    DATA_SOURCE_CONFIG = {
        'default_source': 'Real-time',
        'sources': ['Real-time', 'Historical', 'Simulated'],
        'time_ranges': [
            'Last Hour',
            'Last 6 Hours', 
            'Last 24 Hours',
            'Last Week',
            'Last Month'
        ]
    }
    
    # Variable Configuration
    VARIABLE_CONFIG = {
        'primary_variables': ['temperature', 'humidity', 'pressure', 'wind_speed'],
        'secondary_variables': ['precipitation', 'wind_direction', 'visibility'],
        'default_displayed': ['temperature', 'humidity', 'pressure', 'wind_speed'],
        'variable_metadata': {
            'temperature': {
                'unit': '°C',
                'range': [-40, 50],
                'format': '.1f'
            },
            'humidity': {
                'unit': '%',
                'range': [0, 100],
                'format': '.1f'
            },
            'pressure': {
                'unit': 'hPa',
                'range': [950, 1050],
                'format': '.1f'
            },
            'wind_speed': {
                'unit': 'm/s',
                'range': [0, 50],
                'format': '.1f'
            },
            'precipitation': {
                'unit': 'mm',
                'range': [0, 100],
                'format': '.2f'
            }
        }
    }
    
    # Analytics Configuration
    ANALYTICS_CONFIG = {
        'forecast_steps': 24,
        'anomaly_threshold': 3.0,  # z-score threshold
        'correlation_threshold': 0.7,
        'feature_engineering_enabled': True,
        'forecast_methods': ['arima', 'linear', 'seasonal']
    }
    
    # Database Configuration
    DATABASE_CONFIG = {
        'measurement_name': 'weather',
        'batch_size': 100,
        'query_timeout': 30
    }
    
    # UI Configuration
    UI_CONFIG = {
        'sidebar_width': 300,
        'chart_height': 400,
        'metrics_columns': 4,
        'enable_dark_mode': False,
        'custom_css': """
        <style>
        .metric-container {
            background-color: #f0f2f6;
            padding: 1rem;
            border-radius: 0.5rem;
            border-left: 3px solid #1f77b4;
        }
        .stAlert > div {
            padding: 0.5rem;
        }
        </style>
        """
    }
    
    @classmethod
    def get_config(cls, section: str = None) -> Dict[str, Any]:
        """Get configuration for a specific section or all config."""
        
        if section:
            section_map = {
                'streamlit': cls.STREAMLIT_CONFIG,
                'dashboard': cls.DASHBOARD_SETTINGS,
                'chart': cls.CHART_CONFIG,
                'data_source': cls.DATA_SOURCE_CONFIG,
                'variable': cls.VARIABLE_CONFIG,
                'analytics': cls.ANALYTICS_CONFIG,
                'database': cls.DATABASE_CONFIG,
                'ui': cls.UI_CONFIG
            }
            return section_map.get(section, {})
        
        return {
            'streamlit': cls.STREAMLIT_CONFIG,
            'dashboard': cls.DASHBOARD_SETTINGS,
            'chart': cls.CHART_CONFIG,
            'data_source': cls.DATA_SOURCE_CONFIG,
            'variable': cls.VARIABLE_CONFIG,
            'analytics': cls.ANALYTICS_CONFIG,
            'database': cls.DATABASE_CONFIG,
            'ui': cls.UI_CONFIG
        }
    
    @classmethod
    def get_variable_config(cls, variable: str) -> Dict[str, Any]:
        """Get configuration for a specific variable."""
        return cls.VARIABLE_CONFIG['variable_metadata'].get(variable, {})
    
    @classmethod
    def get_color_for_variable(cls, variable: str) -> str:
        """Get color for a specific variable."""
        return cls.CHART_CONFIG['color_scheme'].get(variable, '#636EFA')
    
    @classmethod
    def get_unit_for_variable(cls, variable: str) -> str:
        """Get unit for a specific variable."""
        return cls.get_variable_config(variable).get('unit', '')
    
    @classmethod
    def format_value(cls, variable: str, value: float) -> str:
        """Format a value according to variable configuration."""
        config = cls.get_variable_config(variable)
        format_str = config.get('format', '.2f')
        unit = config.get('unit', '')
        
        try:
            formatted_value = f"{value:{format_str}}"
            return f"{formatted_value} {unit}".strip()
        except:
            return str(value)


# Environment-specific configuration
class EnvironmentConfig:
    """Environment-specific configuration."""
    
    @staticmethod
    def is_development() -> bool:
        """Check if running in development mode."""
        return os.getenv('ENVIRONMENT', 'development').lower() == 'development'
    
    @staticmethod
    def is_production() -> bool:
        """Check if running in production mode."""
        return os.getenv('ENVIRONMENT', 'development').lower() == 'production'
    
    @staticmethod
    def get_log_level() -> str:
        """Get logging level from environment."""
        return os.getenv('LOG_LEVEL', 'INFO').upper()
    
    @staticmethod
    def get_database_url() -> str:
        """Get database URL from environment."""
        return os.getenv('DATABASE_URL', 'influxdb://localhost:8086')
    
    @staticmethod
    def get_redis_url() -> str:
        """Get Redis URL from environment."""
        return os.getenv('REDIS_URL', 'redis://localhost:6379')


# Default configuration instance
config = DashboardConfig()
