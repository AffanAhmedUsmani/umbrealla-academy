"""
Streamlit Weather Dashboard
Interactive real-time dashboard for weather monitoring and analytics.
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import time
import json
from typing import Dict, List, Optional, Any

# Try to import optional packages
try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    st.error("Plotly not installed. Please install: pip install plotly")

try:
    from src.core.database_manager import DatabaseManager
    from src.analytics.feature_engineering import WeatherFeatureEngineer
    from src.analytics.forecasting_service import WeatherForecastingService
    from src.dashboard.plotly_charts import WeatherCharts
    from src.dashboard.data_visualization import WeatherVisualizer
except ImportError as e:
    st.error(f"Import error: {e}")

logger = logging.getLogger(__name__)

class WeatherDashboard:
    """Interactive Streamlit dashboard for weather monitoring."""
    
    def __init__(self):
        """Initialize the dashboard."""
        self.db_manager = None
        self.feature_engineer = None
        self.forecasting_service = None
        self.charts = None
        self.visualizer = None
        
        # Dashboard configuration
        self.refresh_interval = 30  # seconds
        self.max_data_points = 1000
        
        # Initialize components
        self._initialize_components()
        
        logger.info("WeatherDashboard initialized")
    
    def _initialize_components(self):
        """Initialize dashboard components."""
        try:
            # Database connection
            self.db_manager = DatabaseManager()
            
            # Analytics components
            self.feature_engineer = WeatherFeatureEngineer()
            self.forecasting_service = WeatherForecastingService()
            
            # Visualization components
            if PLOTLY_AVAILABLE:
                self.charts = WeatherCharts()
            self.visualizer = WeatherVisualizer()
            
        except Exception as e:
            st.error(f"Failed to initialize components: {e}")
            logger.error(f"Dashboard initialization error: {e}")
    
    def run(self):
        """Run the Streamlit dashboard."""
        
        # Set page configuration
        st.set_page_config(
            page_title="Weather Monitoring Dashboard",
            page_icon="🌤️",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # Main title
        st.title("🌤️ Weather Monitoring Dashboard")
        st.markdown("---")
        
        # Sidebar configuration
        self._create_sidebar()
        
        # Main dashboard content
        self._create_main_dashboard()
    
    def _create_sidebar(self):
        """Create sidebar with controls and settings."""
        
        st.sidebar.header("Dashboard Controls")
        
        # Data source selection
        data_source = st.sidebar.selectbox(
            "Data Source",
            ["Real-time", "Historical", "Simulated"],
            index=0
        )
        
        # Time range selection
        time_range = st.sidebar.selectbox(
            "Time Range",
            ["Last Hour", "Last 6 Hours", "Last 24 Hours", "Last Week", "Last Month"],
            index=2
        )
        
        # Variables to display
        st.sidebar.subheader("Variables")
        show_temperature = st.sidebar.checkbox("Temperature", value=True)
        show_humidity = st.sidebar.checkbox("Humidity", value=True)
        show_pressure = st.sidebar.checkbox("Pressure", value=True)
        show_wind = st.sidebar.checkbox("Wind Speed", value=True)
        show_precipitation = st.sidebar.checkbox("Precipitation", value=False)
        
        # Analytics options
        st.sidebar.subheader("Analytics")
        show_forecast = st.sidebar.checkbox("Show Forecast", value=True)
        show_anomalies = st.sidebar.checkbox("Detect Anomalies", value=False)
        show_correlations = st.sidebar.checkbox("Show Correlations", value=False)
        
        # Auto-refresh
        auto_refresh = st.sidebar.checkbox("Auto Refresh", value=True)
        if auto_refresh:
            refresh_rate = st.sidebar.slider("Refresh Rate (seconds)", 10, 300, 30)
        
        # Store settings in session state
        st.session_state.update({
            'data_source': data_source,
            'time_range': time_range,
            'show_temperature': show_temperature,
            'show_humidity': show_humidity,
            'show_pressure': show_pressure,
            'show_wind': show_wind,
            'show_precipitation': show_precipitation,
            'show_forecast': show_forecast,
            'show_anomalies': show_anomalies,
            'show_correlations': show_correlations,
            'auto_refresh': auto_refresh,
            'refresh_rate': refresh_rate if auto_refresh else 30
        })
    
    def _create_main_dashboard(self):
        """Create the main dashboard content."""
        
        # Load data based on settings
        data = self._load_data()
        
        if data is None or data.empty:
            st.error("No data available")
            return
        
        # Current weather summary
        self._create_current_weather_section(data)
        
        # Time series charts
        self._create_time_series_section(data)
        
        # Analytics section
        if st.session_state.get('show_forecast', False) or \
           st.session_state.get('show_anomalies', False) or \
           st.session_state.get('show_correlations', False):
            self._create_analytics_section(data)
        
        # Auto-refresh functionality
        if st.session_state.get('auto_refresh', False):
            time.sleep(st.session_state.get('refresh_rate', 30))
            st.rerun()
    
    def _load_data(self) -> Optional[pd.DataFrame]:
        """Load weather data based on current settings."""
        
        try:
            data_source = st.session_state.get('data_source', 'Real-time')
            time_range = st.session_state.get('time_range', 'Last 24 Hours')
            
            # Calculate time range
            now = datetime.now()
            if time_range == "Last Hour":
                start_time = now - timedelta(hours=1)
            elif time_range == "Last 6 Hours":
                start_time = now - timedelta(hours=6)
            elif time_range == "Last 24 Hours":
                start_time = now - timedelta(hours=24)
            elif time_range == "Last Week":
                start_time = now - timedelta(days=7)
            elif time_range == "Last Month":
                start_time = now - timedelta(days=30)
            else:
                start_time = now - timedelta(hours=24)
            
            if data_source == "Real-time" or data_source == "Historical":
                # Load from database
                if self.db_manager:
                    data = self.db_manager.get_time_series_data(
                        measurement="weather",
                        start_time=start_time,
                        end_time=now,
                        limit=self.max_data_points
                    )
                else:
                    # Fallback to simulated data
                    data = self._generate_simulated_data(start_time, now)
            else:
                # Generate simulated data
                data = self._generate_simulated_data(start_time, now)
            
            return data
            
        except Exception as e:
            st.error(f"Error loading data: {e}")
            logger.error(f"Data loading error: {e}")
            return None
    
    def _generate_simulated_data(self, start_time: datetime, end_time: datetime) -> pd.DataFrame:
        """Generate simulated weather data for demo purposes."""
        
        # Create time index
        time_range = pd.date_range(start=start_time, end=end_time, freq='10T')
        n_points = len(time_range)
        
        # Generate synthetic weather data
        base_temp = 20.0
        temp_variation = 10.0
        
        data = {
            'timestamp': time_range,
            'temperature': base_temp + temp_variation * np.sin(np.linspace(0, 4*np.pi, n_points)) + np.random.normal(0, 2, n_points),
            'humidity': 50 + 30 * np.sin(np.linspace(0, 2*np.pi, n_points) + np.pi/4) + np.random.normal(0, 5, n_points),
            'pressure': 1013 + 20 * np.sin(np.linspace(0, np.pi, n_points)) + np.random.normal(0, 3, n_points),
            'wind_speed': 5 + 10 * np.abs(np.sin(np.linspace(0, 6*np.pi, n_points))) + np.random.normal(0, 1, n_points),
            'precipitation': np.random.exponential(0.1, n_points)
        }
        
        df = pd.DataFrame(data)
        df = df.set_index('timestamp')
        
        # Ensure realistic ranges
        df['temperature'] = df['temperature'].clip(-10, 45)
        df['humidity'] = df['humidity'].clip(0, 100)
        df['pressure'] = df['pressure'].clip(980, 1050)
        df['wind_speed'] = df['wind_speed'].clip(0, 50)
        df['precipitation'] = df['precipitation'].clip(0, 10)
        
        return df
    
    def _create_current_weather_section(self, data: pd.DataFrame):
        """Create current weather summary section."""
        
        st.header("Current Weather")
        
        # Get latest values
        latest = data.iloc[-1]
        
        # Create columns for metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if 'temperature' in data.columns and st.session_state.get('show_temperature', True):
                st.metric(
                    label="Temperature",
                    value=f"{latest['temperature']:.1f}°C",
                    delta=f"{latest['temperature'] - data['temperature'].iloc[-2]:.1f}°C" if len(data) > 1 else None
                )
        
        with col2:
            if 'humidity' in data.columns and st.session_state.get('show_humidity', True):
                st.metric(
                    label="Humidity",
                    value=f"{latest['humidity']:.1f}%",
                    delta=f"{latest['humidity'] - data['humidity'].iloc[-2]:.1f}%" if len(data) > 1 else None
                )
        
        with col3:
            if 'pressure' in data.columns and st.session_state.get('show_pressure', True):
                st.metric(
                    label="Pressure",
                    value=f"{latest['pressure']:.1f} hPa",
                    delta=f"{latest['pressure'] - data['pressure'].iloc[-2]:.1f} hPa" if len(data) > 1 else None
                )
        
        with col4:
            if 'wind_speed' in data.columns and st.session_state.get('show_wind', True):
                st.metric(
                    label="Wind Speed",
                    value=f"{latest['wind_speed']:.1f} m/s",
                    delta=f"{latest['wind_speed'] - data['wind_speed'].iloc[-2]:.1f} m/s" if len(data) > 1 else None
                )
        
        st.markdown("---")
    
    def _create_time_series_section(self, data: pd.DataFrame):
        """Create time series visualization section."""
        
        st.header("Time Series Data")
        
        if not PLOTLY_AVAILABLE:
            st.error("Plotly not available for interactive charts")
            return
        
        # Select variables to plot
        variables = []
        if st.session_state.get('show_temperature', True) and 'temperature' in data.columns:
            variables.append('temperature')
        if st.session_state.get('show_humidity', True) and 'humidity' in data.columns:
            variables.append('humidity')
        if st.session_state.get('show_pressure', True) and 'pressure' in data.columns:
            variables.append('pressure')
        if st.session_state.get('show_wind', True) and 'wind_speed' in data.columns:
            variables.append('wind_speed')
        if st.session_state.get('show_precipitation', True) and 'precipitation' in data.columns:
            variables.append('precipitation')
        
        if variables and self.charts:
            # Create time series chart
            fig = self.charts.time_series_chart(data, variables)
            st.plotly_chart(fig, use_container_width=True)
            
            # Individual variable charts in tabs
            if len(variables) > 1:
                tabs = st.tabs([var.replace('_', ' ').title() for var in variables])
                
                for i, (var, tab) in enumerate(zip(variables, tabs)):
                    with tab:
                        fig_individual = self.charts.time_series_chart(data, [var])
                        st.plotly_chart(fig_individual, use_container_width=True)
        
        st.markdown("---")
    
    def _create_analytics_section(self, data: pd.DataFrame):
        """Create analytics and insights section."""
        
        st.header("Analytics & Insights")
        
        # Create tabs for different analytics
        tabs = []
        if st.session_state.get('show_forecast', False):
            tabs.append("Forecast")
        if st.session_state.get('show_correlations', False):
            tabs.append("Correlations")
        if st.session_state.get('show_anomalies', False):
            tabs.append("Anomalies")
        
        if not tabs:
            st.info("Select analytics options in the sidebar to view insights.")
            return
        
        tab_objects = st.tabs(tabs)
        
        for tab_name, tab in zip(tabs, tab_objects):
            with tab:
                if tab_name == "Forecast":
                    self._create_forecast_section(data)
                elif tab_name == "Correlations":
                    self._create_correlation_section(data)
                elif tab_name == "Anomalies":
                    self._create_anomaly_section(data)
    
    def _create_forecast_section(self, data: pd.DataFrame):
        """Create forecasting section."""
        
        st.subheader("Weather Forecast")
        
        try:
            if self.forecasting_service and 'temperature' in data.columns:
                # Generate forecast
                forecast_result = self.forecasting_service.generate_forecast(
                    data['temperature'],
                    steps_ahead=24,
                    method='arima'
                )
                
                if forecast_result and self.charts and PLOTLY_AVAILABLE:
                    # Create forecast chart
                    fig = self.charts.forecast_chart(
                        historical_data=data,
                        forecast_data=forecast_result,
                        variable='temperature'
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Display forecast metrics
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Forecast Trend", "↗️ Increasing" if forecast_result['forecast'].iloc[-1] > forecast_result['forecast'].iloc[0] else "↘️ Decreasing")
                    with col2:
                        st.metric("Average Forecast", f"{forecast_result['forecast'].mean():.1f}°C")
                    with col3:
                        st.metric("Forecast Range", f"{forecast_result['forecast'].max() - forecast_result['forecast'].min():.1f}°C")
                else:
                    st.info("Forecast generation in progress...")
            else:
                st.warning("Forecasting service not available")
                
        except Exception as e:
            st.error(f"Forecast error: {e}")
            logger.error(f"Forecast section error: {e}")
    
    def _create_correlation_section(self, data: pd.DataFrame):
        """Create correlation analysis section."""
        
        st.subheader("Variable Correlations")
        
        try:
            if self.charts and PLOTLY_AVAILABLE:
                # Create correlation heatmap
                fig = self.charts.correlation_heatmap(data)
                st.plotly_chart(fig, use_container_width=True)
                
                # Display correlation insights
                numeric_data = data.select_dtypes(include=[np.number])
                corr_matrix = numeric_data.corr()
                
                # Find strongest correlations
                corr_pairs = []
                for i in range(len(corr_matrix.columns)):
                    for j in range(i+1, len(corr_matrix.columns)):
                        var1, var2 = corr_matrix.columns[i], corr_matrix.columns[j]
                        corr_val = corr_matrix.iloc[i, j]
                        corr_pairs.append((var1, var2, corr_val))
                
                # Sort by absolute correlation
                corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
                
                st.write("**Strongest Correlations:**")
                for var1, var2, corr_val in corr_pairs[:3]:
                    st.write(f"• {var1.replace('_', ' ').title()} ↔ {var2.replace('_', ' ').title()}: {corr_val:.3f}")
                    
            else:
                st.warning("Correlation visualization not available")
                
        except Exception as e:
            st.error(f"Correlation analysis error: {e}")
            logger.error(f"Correlation section error: {e}")
    
    def _create_anomaly_section(self, data: pd.DataFrame):
        """Create anomaly detection section."""
        
        st.subheader("Anomaly Detection")
        
        try:
            if self.feature_engineer and 'temperature' in data.columns:
                # Simple anomaly detection using z-score
                temp_data = data['temperature'].dropna()
                z_scores = np.abs((temp_data - temp_data.mean()) / temp_data.std())
                anomalies = z_scores > 3  # 3-sigma rule
                
                if anomalies.any():
                    anomaly_count = anomalies.sum()
                    st.warning(f"🚨 {anomaly_count} anomalies detected in temperature data!")
                    
                    # Show anomaly statistics
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Anomalies", anomaly_count)
                    with col2:
                        st.metric("Anomaly Rate", f"{(anomaly_count/len(temp_data)*100):.1f}%")
                    with col3:
                        last_anomaly = temp_data[anomalies].index[-1] if anomaly_count > 0 else None
                        if last_anomaly:
                            time_since = datetime.now() - last_anomaly
                            st.metric("Last Anomaly", f"{time_since.total_seconds()/3600:.1f}h ago")
                    
                    # Plot anomalies
                    if self.charts and PLOTLY_AVAILABLE:
                        fig = self.charts.anomaly_detection_chart(data, 'temperature', anomalies)
                        st.plotly_chart(fig, use_container_width=True)
                else:
                    st.success("✅ No anomalies detected in the current data.")
            else:
                st.warning("Anomaly detection service not available")
                
        except Exception as e:
            st.error(f"Anomaly detection error: {e}")
            logger.error(f"Anomaly section error: {e}")


def main():
    """Main function to run the dashboard."""
    dashboard = WeatherDashboard()
    dashboard.run()


if __name__ == "__main__":
    main()
