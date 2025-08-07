"""
Dashboard Module
Real-time weather monitoring dashboard with interactive visualizations.

Step 4: Dashboard & Visualization
- Interactive Streamlit dashboard
- Real-time data monitoring
- Plotly interactive charts
- Weather forecasting displays
- Anomaly detection visualization
- Correlation analysis
- Customizable time ranges
- Auto-refresh capabilities
"""

# Version info
__version__ = "1.0.0"

# Dashboard components
try:
    from .streamlit_dashboard import WeatherDashboard
    DASHBOARD_AVAILABLE = True
except ImportError as e:
    print(f"Dashboard not available: {e}")
    DASHBOARD_AVAILABLE = False

try:
    from .plotly_charts import WeatherCharts
    CHARTS_AVAILABLE = True
except ImportError as e:
    print(f"Plotly charts not available: {e}")
    CHARTS_AVAILABLE = False

try:
    from .data_visualization import WeatherVisualizer
    VISUALIZER_AVAILABLE = True
except ImportError as e:
    print(f"Data visualization not available: {e}")
    VISUALIZER_AVAILABLE = False

try:
    from .config import DashboardConfig, EnvironmentConfig
    CONFIG_AVAILABLE = True
except ImportError as e:
    print(f"Dashboard config not available: {e}")
    CONFIG_AVAILABLE = False

# Convenience imports
__all__ = [
    'WeatherDashboard',
    'WeatherCharts', 
    'WeatherVisualizer',
    'DashboardConfig',
    'EnvironmentConfig'
]

def get_dashboard_status():
    """Get status of dashboard components."""
    return {
        'dashboard': DASHBOARD_AVAILABLE,
        'charts': CHARTS_AVAILABLE,
        'visualizer': VISUALIZER_AVAILABLE,
        'config': CONFIG_AVAILABLE
    }

def print_dashboard_info():
    """Print dashboard module information."""
    print("🌤️  Weather Dashboard Module")
    print("=" * 40)
    print(f"Version: {__version__}")
    print("Components:")
    
    status = get_dashboard_status()
    for component, available in status.items():
        status_icon = "✅" if available else "❌"
        print(f"  {status_icon} {component.title()}")
    
    print("\nFeatures:")
    print("  • Real-time weather monitoring")
    print("  • Interactive Plotly visualizations")
    print("  • Weather forecasting")
    print("  • Anomaly detection")
    print("  • Correlation analysis")
    print("  • Auto-refresh dashboard")
    
    if not all(status.values()):
        print("\n💡 Missing dependencies? Run:")
        print("   python setup_step4.py")
