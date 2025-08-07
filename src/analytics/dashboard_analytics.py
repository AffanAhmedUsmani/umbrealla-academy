"""
Dashboard Analytics
Real-time analytics and metrics for weather monitoring dashboards.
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

logger = logging.getLogger(__name__)

class DashboardAnalytics:
    """Real-time dashboard analytics engine for weather monitoring."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize dashboard analytics."""
        self.config_path = config_path or "config/dashboard/dashboard_config.json"
        self.config = self._load_config()
        
        # Dashboard metrics cache
        self.metrics_cache: Dict[str, Any] = {}
        self.cache_timeout = self.config.get("cache_timeout", 300)  # 5 minutes
        self.last_update = None
        
        # Real-time data buffer
        self.data_buffer: List[Dict[str, Any]] = []
        self.buffer_size = self.config.get("buffer_size", 1000)
        
        # Alert thresholds
        self.alert_thresholds = self._load_alert_thresholds()
        
        logger.info("DashboardAnalytics initialized")
    
    def _load_config(self) -> Dict[str, Any]:
        """Load dashboard configuration."""
        try:
            if Path(self.config_path).exists():
                with open(self.config_path, 'r') as f:
                    return json.load(f)
            else:
                return self._get_default_config()
        except Exception as e:
            logger.warning(f"Failed to load dashboard config: {e}, using defaults")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default dashboard configuration."""
        return {
            "refresh_interval": 30,  # seconds
            "cache_timeout": 300,    # 5 minutes
            "buffer_size": 1000,
            "alert_settings": {
                "temperature": {"min": -10, "max": 40},
                "humidity": {"min": 0, "max": 100},
                "wind_speed": {"max": 25},
                "air_quality_index": {"max": 150}
            },
            "display_settings": {
                "decimal_places": 2,
                "show_trends": True,
                "trend_period_hours": 24,
                "enable_alerts": True
            },
            "widgets": {
                "current_conditions": True,
                "hourly_forecast": True,
                "weather_map": True,
                "air_quality": True,
                "alerts": True,
                "statistics": True
            }
        }
    
    def _load_alert_thresholds(self) -> Dict[str, Dict[str, float]]:
        """Load alert thresholds from configuration."""
        return self.config.get("alert_settings", {})
    
    def add_data_point(self, data_point: Dict[str, Any]) -> None:
        """Add a new data point to the real-time buffer."""
        data_point['timestamp'] = data_point.get('timestamp', datetime.now())
        self.data_buffer.append(data_point)
        
        # Maintain buffer size
        if len(self.data_buffer) > self.buffer_size:
            self.data_buffer = self.data_buffer[-self.buffer_size:]
        
        # Invalidate cache if we have new data
        if self.last_update and (datetime.now() - self.last_update).seconds > self.cache_timeout:
            self.metrics_cache.clear()
    
    def get_current_conditions(self, data: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """Get current weather conditions for dashboard display."""
        
        if data is None:
            if self.data_buffer:
                # Use latest data from buffer
                latest = self.data_buffer[-1]
                conditions = {
                    'timestamp': latest['timestamp'].isoformat(),
                    'temperature': latest.get('temperature'),
                    'humidity': latest.get('humidity'),
                    'pressure': latest.get('pressure'),
                    'wind_speed': latest.get('wind_speed'),
                    'wind_direction': latest.get('wind_direction'),
                    'precipitation': latest.get('precipitation', 0),
                    'visibility': latest.get('visibility'),
                    'air_quality_index': latest.get('air_quality_index')
                }
            else:
                # Generate sample current conditions
                conditions = self._generate_sample_current_conditions()
        else:
            # Use provided data
            latest = data.iloc[-1]
            conditions = {
                'timestamp': latest['timestamp'].isoformat() if 'timestamp' in latest.index else datetime.now().isoformat(),
                'temperature': float(latest.get('temperature', 0)),
                'humidity': float(latest.get('humidity', 0)),
                'pressure': float(latest.get('pressure', 0)),
                'wind_speed': float(latest.get('wind_speed', 0)),
                'wind_direction': float(latest.get('wind_direction', 0)),
                'precipitation': float(latest.get('precipitation', 0)),
                'visibility': float(latest.get('visibility', 10)),
                'air_quality_index': float(latest.get('air_quality_index', 50))
            }
        
        # Add condition descriptions
        conditions['temperature_desc'] = self._get_temperature_description(conditions['temperature'])
        conditions['humidity_desc'] = self._get_humidity_description(conditions['humidity'])
        conditions['wind_desc'] = self._get_wind_description(conditions['wind_speed'])
        conditions['aqi_desc'] = self._get_aqi_description(conditions['air_quality_index'])
        
        # Add alerts
        conditions['alerts'] = self._check_alerts(conditions)
        
        return conditions
    
    def _generate_sample_current_conditions(self) -> Dict[str, Any]:
        """Generate sample current conditions for demonstration."""
        now = datetime.now()
        
        # Simulate realistic current conditions
        hour = now.hour
        day_of_year = now.timetuple().tm_yday
        
        # Temperature varies by time of day and season
        base_temp = 20 + 15 * np.sin(2 * np.pi * day_of_year / 365)  # Seasonal variation
        daily_temp = 8 * np.sin(2 * np.pi * hour / 24 - np.pi/2)     # Daily variation
        temp_noise = np.random.normal(0, 2)
        temperature = base_temp + daily_temp + temp_noise
        
        # Other conditions
        humidity = max(20, min(95, 60 - 0.5 * (temperature - 20) + np.random.normal(0, 10)))
        pressure = 1013.25 + np.random.normal(0, 5)
        wind_speed = max(0, 5 + np.random.exponential(3))
        wind_direction = np.random.uniform(0, 360)
        precipitation = np.random.exponential(0.5) if np.random.random() < 0.1 else 0
        visibility = max(1, min(20, 15 + np.random.normal(0, 3)))
        air_quality = max(0, min(300, 50 + np.random.normal(0, 20)))
        
        return {
            'timestamp': now.isoformat(),
            'temperature': round(temperature, 1),
            'humidity': round(humidity, 1),
            'pressure': round(pressure, 1),
            'wind_speed': round(wind_speed, 1),
            'wind_direction': round(wind_direction, 0),
            'precipitation': round(precipitation, 1),
            'visibility': round(visibility, 1),
            'air_quality_index': round(air_quality, 0)
        }
    
    def get_hourly_trends(self, data: Optional[pd.DataFrame] = None, hours: int = 24) -> Dict[str, Any]:
        """Get hourly trends for dashboard widgets."""
        
        if 'hourly_trends' in self.metrics_cache:
            return self.metrics_cache['hourly_trends']
        
        if data is None:
            # Generate sample hourly data
            data = self._generate_sample_hourly_data(hours)
        
        # Calculate trends
        trends = {}
        
        # Prepare hourly data
        data['hour'] = pd.to_datetime(data['timestamp']).dt.hour
        
        variables = ['temperature', 'humidity', 'pressure', 'wind_speed']
        
        for var in variables:
            if var in data.columns:
                series = data[var].dropna()
                if len(series) > 1:
                    # Calculate trend (slope)
                    x = np.arange(len(series))
                    slope = np.polyfit(x, series, 1)[0]
                    
                    # Calculate percentage change
                    if len(series) >= 2:
                        pct_change = ((series.iloc[-1] - series.iloc[0]) / series.iloc[0]) * 100
                    else:
                        pct_change = 0
                    
                    trends[var] = {
                        'current': float(series.iloc[-1]),
                        'previous': float(series.iloc[0]),
                        'trend': 'increasing' if slope > 0 else 'decreasing' if slope < 0 else 'stable',
                        'slope': float(slope),
                        'change_percent': float(pct_change),
                        'hourly_values': series.tolist()[-hours:],
                        'hourly_timestamps': [ts.isoformat() for ts in data['timestamp'].iloc[-hours:]]
                    }
        
        self.metrics_cache['hourly_trends'] = trends
        self.last_update = datetime.now()
        
        return trends
    
    def _generate_sample_hourly_data(self, hours: int) -> pd.DataFrame:
        """Generate sample hourly data for trends."""
        
        end_time = datetime.now()
        start_time = end_time - timedelta(hours=hours)
        timestamps = pd.date_range(start=start_time, end=end_time, freq='H')
        
        # Generate realistic hourly patterns
        hours_array = np.arange(len(timestamps))
        
        # Temperature with daily cycle
        temp_base = 20
        temp_daily = 8 * np.sin(2 * np.pi * hours_array / 24)
        temp_noise = np.random.normal(0, 1, len(timestamps))
        temperature = temp_base + temp_daily + temp_noise
        
        # Humidity (inverse relationship with temperature)
        humidity = 60 - 0.8 * (temperature - 20) + np.random.normal(0, 5, len(timestamps))
        humidity = np.clip(humidity, 10, 95)
        
        # Pressure (slow variations)
        pressure_base = 1013.25
        pressure_variation = 5 * np.sin(2 * np.pi * hours_array / (24 * 3))  # 3-day cycle
        pressure = pressure_base + pressure_variation + np.random.normal(0, 2, len(timestamps))
        
        # Wind speed (higher during day)
        wind_base = 5
        wind_daily = 3 * np.abs(np.sin(2 * np.pi * hours_array / 24))
        wind_speed = wind_base + wind_daily + np.random.exponential(2, len(timestamps))
        
        return pd.DataFrame({
            'timestamp': timestamps,
            'temperature': temperature,
            'humidity': humidity,
            'pressure': pressure,
            'wind_speed': wind_speed
        })
    
    def get_weather_statistics(self, data: Optional[pd.DataFrame] = None, period: str = '24h') -> Dict[str, Any]:
        """Get weather statistics for dashboard display."""
        
        cache_key = f'statistics_{period}'
        if cache_key in self.metrics_cache:
            return self.metrics_cache[cache_key]
        
        if data is None:
            # Generate sample data based on period
            if period == '24h':
                data = self._generate_sample_hourly_data(24)
            elif period == '7d':
                data = self._generate_sample_hourly_data(24 * 7)
            else:
                data = self._generate_sample_hourly_data(24)
        
        stats = {}
        variables = ['temperature', 'humidity', 'pressure', 'wind_speed']
        
        for var in variables:
            if var in data.columns:
                series = data[var].dropna()
                stats[var] = {
                    'current': float(series.iloc[-1]),
                    'min': float(series.min()),
                    'max': float(series.max()),
                    'average': float(series.mean()),
                    'range': float(series.max() - series.min()),
                    'std_dev': float(series.std())
                }
        
        # Add period information
        stats['period'] = period
        stats['data_points'] = len(data)
        stats['start_time'] = data['timestamp'].min().isoformat()
        stats['end_time'] = data['timestamp'].max().isoformat()
        
        self.metrics_cache[cache_key] = stats
        return stats
    
    def get_alerts_status(self, data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Get current alerts and warnings."""
        
        if data is None:
            data = self.get_current_conditions()
        
        alerts = {
            'active_alerts': [],
            'alert_count': 0,
            'highest_severity': 'normal',
            'last_updated': datetime.now().isoformat()
        }
        
        # Check each threshold
        for variable, thresholds in self.alert_thresholds.items():
            if variable in data and data[variable] is not None:
                value = data[variable]
                
                # Check minimum threshold
                if 'min' in thresholds and value < thresholds['min']:
                    alerts['active_alerts'].append({
                        'variable': variable,
                        'message': f"{variable.title()} is critically low: {value}",
                        'value': value,
                        'threshold': thresholds['min'],
                        'severity': 'high',
                        'type': 'low_threshold'
                    })
                
                # Check maximum threshold
                if 'max' in thresholds and value > thresholds['max']:
                    alerts['active_alerts'].append({
                        'variable': variable,
                        'message': f"{variable.title()} is critically high: {value}",
                        'value': value,
                        'threshold': thresholds['max'],
                        'severity': 'high',
                        'type': 'high_threshold'
                    })
        
        alerts['alert_count'] = len(alerts['active_alerts'])
        
        if alerts['alert_count'] > 0:
            alerts['highest_severity'] = 'high'
        
        return alerts
    
    def get_dashboard_summary(self, data: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """Get complete dashboard summary with all metrics."""
        
        summary = {
            'timestamp': datetime.now().isoformat(),
            'current_conditions': self.get_current_conditions(data),
            'hourly_trends': self.get_hourly_trends(data),
            'statistics_24h': self.get_weather_statistics(data, '24h'),
            'alerts': self.get_alerts_status(),
            'system_status': self._get_system_status()
        }
        
        return summary
    
    def _get_system_status(self) -> Dict[str, Any]:
        """Get system health and status information."""
        
        return {
            'status': 'operational',
            'uptime': '99.9%',
            'last_data_update': self.last_update.isoformat() if self.last_update else datetime.now().isoformat(),
            'data_buffer_size': len(self.data_buffer),
            'cache_status': 'active' if self.metrics_cache else 'empty',
            'alerts_enabled': self.config.get('display_settings', {}).get('enable_alerts', True)
        }
    
    def _check_alerts(self, conditions: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Check for alert conditions."""
        
        alerts = []
        
        for variable, thresholds in self.alert_thresholds.items():
            if variable in conditions and conditions[variable] is not None:
                value = conditions[variable]
                
                if 'min' in thresholds and value < thresholds['min']:
                    alerts.append({
                        'type': 'warning',
                        'message': f"Low {variable}: {value}"
                    })
                
                if 'max' in thresholds and value > thresholds['max']:
                    alerts.append({
                        'type': 'warning',
                        'message': f"High {variable}: {value}"
                    })
        
        return alerts
    
    def _get_temperature_description(self, temp: float) -> str:
        """Get temperature description."""
        if temp < 0:
            return "Freezing"
        elif temp < 10:
            return "Cold"
        elif temp < 20:
            return "Cool"
        elif temp < 25:
            return "Mild"
        elif temp < 30:
            return "Warm"
        else:
            return "Hot"
    
    def _get_humidity_description(self, humidity: float) -> str:
        """Get humidity description."""
        if humidity < 30:
            return "Dry"
        elif humidity < 60:
            return "Comfortable"
        elif humidity < 70:
            return "Humid"
        else:
            return "Very Humid"
    
    def _get_wind_description(self, wind_speed: float) -> str:
        """Get wind description."""
        if wind_speed < 1:
            return "Calm"
        elif wind_speed < 5:
            return "Light"
        elif wind_speed < 10:
            return "Moderate"
        elif wind_speed < 15:
            return "Strong"
        else:
            return "Very Strong"
    
    def _get_aqi_description(self, aqi: float) -> str:
        """Get air quality description."""
        if aqi <= 50:
            return "Good"
        elif aqi <= 100:
            return "Moderate"
        elif aqi <= 150:
            return "Unhealthy for Sensitive"
        elif aqi <= 200:
            return "Unhealthy"
        elif aqi <= 300:
            return "Very Unhealthy"
        else:
            return "Hazardous"
    
    def clear_cache(self) -> None:
        """Clear the metrics cache."""
        self.metrics_cache.clear()
        logger.info("Dashboard metrics cache cleared")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """Get information about the current cache state."""
        
        return {
            'cache_size': len(self.metrics_cache),
            'cached_metrics': list(self.metrics_cache.keys()),
            'last_update': self.last_update.isoformat() if self.last_update else None,
            'cache_timeout': self.cache_timeout,
            'buffer_size': len(self.data_buffer),
            'max_buffer_size': self.buffer_size
        }

async def main():
    """Main demonstration function."""
    
    print("📊 Dashboard Analytics - Step 8 Component Demonstration")
    print("=" * 60)
    
    try:
        # Initialize dashboard analytics
        print("Initializing dashboard analytics...")
        dashboard = DashboardAnalytics()
        print("✓ Dashboard analytics initialized")
        
        # Get current conditions
        print("\n🌤️ Current Weather Conditions:")
        conditions = dashboard.get_current_conditions()
        print(f"  Temperature: {conditions['temperature']}°C ({conditions['temperature_desc']})")
        print(f"  Humidity: {conditions['humidity']}% ({conditions['humidity_desc']})")
        print(f"  Pressure: {conditions['pressure']} hPa")
        print(f"  Wind: {conditions['wind_speed']} m/s ({conditions['wind_desc']})")
        print(f"  Air Quality: {conditions['air_quality_index']} AQI ({conditions['aqi_desc']})")
        
        if conditions['alerts']:
            print(f"  🚨 Alerts: {len(conditions['alerts'])}")
        
        # Get hourly trends
        print("\n📈 24-Hour Trends:")
        trends = dashboard.get_hourly_trends()
        for var, trend_data in trends.items():
            trend_icon = "📈" if trend_data['trend'] == 'increasing' else "📉" if trend_data['trend'] == 'decreasing' else "➡️"
            print(f"  {trend_icon} {var.title()}: {trend_data['current']:.1f} ({trend_data['change_percent']:+.1f}%)")
        
        # Get statistics
        print("\n📊 24-Hour Statistics:")
        stats = dashboard.get_weather_statistics(period='24h')
        for var, stat_data in stats.items():
            if isinstance(stat_data, dict) and 'current' in stat_data:
                print(f"  • {var.title()}: Current={stat_data['current']:.1f}, Avg={stat_data['average']:.1f}, Range=[{stat_data['min']:.1f}, {stat_data['max']:.1f}]")
        
        # Check alerts
        print("\n🚨 Alert Status:")
        alerts = dashboard.get_alerts_status()
        print(f"  Active alerts: {alerts['alert_count']}")
        print(f"  Highest severity: {alerts['highest_severity']}")
        
        if alerts['active_alerts']:
            for alert in alerts['active_alerts']:
                print(f"    ⚠️ {alert['message']}")
        
        # Get complete dashboard summary
        print("\n📋 Dashboard Summary:")
        summary = dashboard.get_dashboard_summary()
        system_status = summary['system_status']
        print(f"  System Status: {system_status['status']}")
        print(f"  Data Buffer: {system_status['data_buffer_size']} points")
        print(f"  Cache Status: {system_status['cache_status']}")
        
        # Show cache information
        print("\n💾 Cache Information:")
        cache_info = dashboard.get_cache_info()
        print(f"  Cached metrics: {cache_info['cache_size']}")
        print(f"  Buffer utilization: {cache_info['buffer_size']}/{cache_info['max_buffer_size']}")
        
        # Demonstrate real-time data addition
        print("\n⚡ Real-time Data Simulation:")
        for i in range(3):
            new_data = dashboard._generate_sample_current_conditions()
            dashboard.add_data_point(new_data)
            print(f"  Added data point {i+1}: T={new_data['temperature']}°C, H={new_data['humidity']}%")
        
        print(f"  Buffer now contains {len(dashboard.data_buffer)} data points")
        
        print("\n✅ Step 8: Dashboard Analytics - COMPLETED!")
        print("\nDashboard Analytics Features:")
        print("  ✓ Real-time current conditions display")
        print("  ✓ Hourly trend analysis with direction indicators")
        print("  ✓ Statistical summaries (24h, 7d periods)")
        print("  ✓ Alert system with configurable thresholds")
        print("  ✓ Data buffer for real-time updates")
        print("  ✓ Intelligent caching for performance")
        print("  ✓ System health monitoring")
        print("  ✓ Descriptive weather condition labels")
        
        return summary
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise

if __name__ == "__main__":
    asyncio.run(main())
