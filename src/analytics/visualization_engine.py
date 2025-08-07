"""
Visualization Engine
Advanced data visualization and charting engine for weather analytics.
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
import base64
import io
import warnings
warnings.filterwarnings('ignore')

# Plotting imports
try:
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.figure import Figure
    import seaborn as sns
    plt.style.use('seaborn-v0_8')
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

logger = logging.getLogger(__name__)

class VisualizationEngine:
    """Advanced visualization engine for weather data analytics."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize the visualization engine."""
        self.config_path = config_path or "config/visualization/viz_config.json"
        self.config = self._load_config()
        
        # Visualization cache
        self.chart_cache: Dict[str, str] = {}  # base64 encoded images
        self.template_cache: Dict[str, Any] = {}
        
        # Chart templates
        self.chart_templates = self._load_chart_templates()
        
        # Output directory
        self.output_dir = Path("visualizations")
        self.output_dir.mkdir(exist_ok=True)
        
        logger.info("VisualizationEngine initialized")
    
    def _load_config(self) -> Dict[str, Any]:
        """Load visualization configuration."""
        try:
            if Path(self.config_path).exists():
                with open(self.config_path, 'r') as f:
                    return json.load(f)
            else:
                return self._get_default_config()
        except Exception as e:
            logger.warning(f"Failed to load visualization config: {e}, using defaults")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default visualization configuration."""
        return {
            "chart_settings": {
                "default_style": "seaborn",
                "figure_size": [12, 8],
                "dpi": 150,
                "color_palette": "viridis",
                "font_size": 12,
                "title_size": 16,
                "grid_alpha": 0.3
            },
            "output_settings": {
                "format": "png",
                "quality": 95,
                "transparent": False,
                "bbox_inches": "tight",
                "pad_inches": 0.1
            },
            "interactive_settings": {
                "enable_zoom": True,
                "enable_pan": True,
                "show_toolbar": False,
                "enable_hover": True
            },
            "theme_settings": {
                "dark_mode": False,
                "color_themes": {
                    "default": ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"],
                    "temperature": ["#0066cc", "#ff6600", "#cc0000"],
                    "humidity": ["#00ccff", "#0066cc", "#003366"],
                    "pressure": ["#66cc00", "#009900", "#006600"],
                    "wind": ["#ffcc00", "#ff9900", "#ff6600"]
                }
            }
        }
    
    def _load_chart_templates(self) -> Dict[str, Dict[str, Any]]:
        """Load chart templates for different visualization types."""
        return {
            "time_series": {
                "type": "line",
                "description": "Time series line chart for weather variables",
                "required_columns": ["timestamp"],
                "optional_columns": ["temperature", "humidity", "pressure", "wind_speed"],
                "layout": {"subplots": False, "shared_x": True}
            },
            "correlation_heatmap": {
                "type": "heatmap",
                "description": "Correlation matrix heatmap",
                "required_columns": [],
                "numeric_only": True,
                "layout": {"figsize": [10, 8], "square": True}
            },
            "distribution": {
                "type": "histogram",
                "description": "Distribution plots for weather variables",
                "required_columns": [],
                "numeric_only": True,
                "layout": {"bins": 30, "alpha": 0.7}
            },
            "scatter_matrix": {
                "type": "scatter",
                "description": "Scatter plot matrix for variable relationships",
                "required_columns": [],
                "numeric_only": True,
                "layout": {"alpha": 0.6, "diagonal": "hist"}
            },
            "seasonal_decomposition": {
                "type": "decomposition",
                "description": "Seasonal decomposition visualization",
                "required_columns": ["timestamp"],
                "layout": {"subplots": 4, "figsize": [12, 10]}
            },
            "dashboard": {
                "type": "dashboard",
                "description": "Multi-panel dashboard with key metrics",
                "required_columns": ["timestamp"],
                "layout": {"subplots": 6, "figsize": [15, 12]}
            },
            "forecast": {
                "type": "forecast",
                "description": "Forecast visualization with confidence intervals",
                "required_columns": ["timestamp"],
                "layout": {"confidence_intervals": True, "figsize": [12, 6]}
            },
            "anomaly": {
                "type": "anomaly",
                "description": "Anomaly detection visualization",
                "required_columns": ["timestamp"],
                "layout": {"highlight_anomalies": True, "figsize": [12, 6]}
            }
        }
    
    async def create_visualization(self, data: pd.DataFrame, 
                                  chart_type: str = "time_series",
                                  title: Optional[str] = None,
                                  variables: Optional[List[str]] = None,
                                  save_to_file: bool = True,
                                  return_base64: bool = False) -> Dict[str, Any]:
        """Create a visualization based on the specified chart type."""
        
        if not MATPLOTLIB_AVAILABLE:
            raise ImportError("Matplotlib is required for visualization generation")
        
        if chart_type not in self.chart_templates:
            raise ValueError(f"Unknown chart type: {chart_type}. Available: {list(self.chart_templates.keys())}")
        
        template = self.chart_templates[chart_type]
        
        # Validate data
        self._validate_data_for_chart(data, template)
        
        # Create the chart
        chart_result = await self._create_chart(data, chart_type, template, title, variables)
        
        # Save to file if requested
        if save_to_file:
            file_path = await self._save_chart(chart_result["figure"], chart_type, title)
            chart_result["file_path"] = str(file_path)
        
        # Convert to base64 if requested
        if return_base64:
            chart_result["base64"] = self._figure_to_base64(chart_result["figure"])
        
        # Close figure to free memory
        plt.close(chart_result["figure"])
        
        return chart_result
    
    def _validate_data_for_chart(self, data: pd.DataFrame, template: Dict[str, Any]) -> None:
        """Validate that data meets chart requirements."""
        
        required_columns = template.get("required_columns", [])
        for col in required_columns:
            if col not in data.columns:
                raise ValueError(f"Required column '{col}' not found in data")
        
        if template.get("numeric_only", False):
            numeric_columns = data.select_dtypes(include=[np.number]).columns
            if len(numeric_columns) < 2:
                raise ValueError("Chart requires at least 2 numeric columns")
    
    async def _create_chart(self, data: pd.DataFrame, chart_type: str, 
                           template: Dict[str, Any], title: Optional[str], 
                           variables: Optional[List[str]]) -> Dict[str, Any]:
        """Create the specified chart type."""
        
        chart_methods = {
            "time_series": self._create_time_series,
            "correlation_heatmap": self._create_correlation_heatmap,
            "distribution": self._create_distribution,
            "scatter_matrix": self._create_scatter_matrix,
            "seasonal_decomposition": self._create_seasonal_decomposition,
            "dashboard": self._create_dashboard,
            "forecast": self._create_forecast,
            "anomaly": self._create_anomaly
        }
        
        chart_method = chart_methods.get(chart_type)
        if not chart_method:
            raise ValueError(f"Chart method not implemented for type: {chart_type}")
        
        fig = await chart_method(data, template, title, variables)
        
        return {
            "chart_type": chart_type,
            "figure": fig,
            "title": title or f"{chart_type.replace('_', ' ').title()} Chart",
            "created_at": datetime.now().isoformat(),
            "data_points": len(data),
            "variables": variables or []
        }
    
    async def _create_time_series(self, data: pd.DataFrame, template: Dict[str, Any], 
                                 title: Optional[str], variables: Optional[List[str]]) -> Figure:
        """Create time series line chart."""
        
        if variables is None:
            numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
            if 'timestamp' in numeric_cols:
                numeric_cols.remove('timestamp')
            variables = numeric_cols[:4]  # Limit to 4 variables for readability
        
        fig, axes = plt.subplots(len(variables), 1, figsize=tuple(self.config["chart_settings"]["figure_size"]), 
                                sharex=True)
        
        if len(variables) == 1:
            axes = [axes]
        
        colors = self.config["theme_settings"]["color_themes"]["default"]
        
        for i, var in enumerate(variables):
            if var in data.columns:
                ax = axes[i]
                color = colors[i % len(colors)]
                
                ax.plot(data['timestamp'], data[var], color=color, linewidth=2, alpha=0.8)
                ax.set_ylabel(var.replace('_', ' ').title())
                ax.grid(True, alpha=self.config["chart_settings"]["grid_alpha"])
                
                # Format y-axis
                ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.1f}'))
        
        # Format x-axis
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
        axes[-1].xaxis.set_major_locator(mdates.HourLocator(interval=max(1, len(data) // 20)))
        plt.setp(axes[-1].xaxis.get_majorticklabels(), rotation=45)
        
        plt.suptitle(title or "Weather Time Series", fontsize=self.config["chart_settings"]["title_size"])
        plt.tight_layout()
        
        return fig
    
    async def _create_correlation_heatmap(self, data: pd.DataFrame, template: Dict[str, Any], 
                                         title: Optional[str], variables: Optional[List[str]]) -> Figure:
        """Create correlation heatmap."""
        
        numeric_data = data.select_dtypes(include=[np.number])
        if 'timestamp' in numeric_data.columns:
            numeric_data = numeric_data.drop('timestamp', axis=1)
        
        if variables:
            numeric_data = numeric_data[[col for col in variables if col in numeric_data.columns]]
        
        correlation_matrix = numeric_data.corr()
        
        fig, ax = plt.subplots(figsize=tuple(self.config["chart_settings"]["figure_size"]))
        
        # Create heatmap
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                   square=True, fmt='.2f', cbar_kws={'shrink': 0.8}, ax=ax)
        
        ax.set_title(title or "Weather Variables Correlation Matrix", 
                    fontsize=self.config["chart_settings"]["title_size"])
        
        plt.tight_layout()
        return fig
    
    async def _create_distribution(self, data: pd.DataFrame, template: Dict[str, Any], 
                                  title: Optional[str], variables: Optional[List[str]]) -> Figure:
        """Create distribution plots."""
        
        numeric_data = data.select_dtypes(include=[np.number])
        if 'timestamp' in numeric_data.columns:
            numeric_data = numeric_data.drop('timestamp', axis=1)
        
        if variables:
            numeric_data = numeric_data[[col for col in variables if col in numeric_data.columns]]
        
        n_vars = len(numeric_data.columns)
        n_cols = min(3, n_vars)
        n_rows = (n_vars + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 3))
        if n_vars == 1:
            axes = [axes]
        elif n_rows == 1:
            axes = [axes] if n_cols == 1 else axes
        else:
            axes = axes.flatten()
        
        colors = self.config["theme_settings"]["color_themes"]["default"]
        
        for i, col in enumerate(numeric_data.columns):
            ax = axes[i] if i < len(axes) else axes[-1]
            color = colors[i % len(colors)]
            
            # Histogram
            ax.hist(numeric_data[col].dropna(), bins=30, alpha=0.7, color=color, edgecolor='black')
            ax.set_title(f"{col.replace('_', ' ').title()} Distribution")
            ax.set_xlabel(col.replace('_', ' ').title())
            ax.set_ylabel('Frequency')
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(n_vars, len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle(title or "Weather Variables Distribution", 
                    fontsize=self.config["chart_settings"]["title_size"])
        plt.tight_layout()
        
        return fig
    
    async def _create_scatter_matrix(self, data: pd.DataFrame, template: Dict[str, Any], 
                                    title: Optional[str], variables: Optional[List[str]]) -> Figure:
        """Create scatter plot matrix."""
        
        numeric_data = data.select_dtypes(include=[np.number])
        if 'timestamp' in numeric_data.columns:
            numeric_data = numeric_data.drop('timestamp', axis=1)
        
        if variables:
            numeric_data = numeric_data[[col for col in variables if col in numeric_data.columns]]
        
        # Limit to 4 variables for readability
        if len(numeric_data.columns) > 4:
            numeric_data = numeric_data.iloc[:, :4]
        
        n_vars = len(numeric_data.columns)
        fig, axes = plt.subplots(n_vars, n_vars, figsize=(n_vars * 3, n_vars * 3))
        
        if n_vars == 1:
            axes = [[axes]]
        elif n_vars == 2:
            axes = [axes] if isinstance(axes[0], plt.Axes) else axes
        
        for i, col1 in enumerate(numeric_data.columns):
            for j, col2 in enumerate(numeric_data.columns):
                ax = axes[i][j]
                
                if i == j:
                    # Diagonal: histogram
                    ax.hist(numeric_data[col1].dropna(), bins=20, alpha=0.7, color='skyblue')
                    ax.set_ylabel('Frequency')
                else:
                    # Off-diagonal: scatter plot
                    ax.scatter(numeric_data[col2], numeric_data[col1], alpha=0.6, s=20)
                
                if i == n_vars - 1:
                    ax.set_xlabel(col2.replace('_', ' ').title())
                if j == 0:
                    ax.set_ylabel(col1.replace('_', ' ').title())
                
                ax.grid(True, alpha=0.3)
        
        plt.suptitle(title or "Weather Variables Scatter Matrix", 
                    fontsize=self.config["chart_settings"]["title_size"])
        plt.tight_layout()
        
        return fig
    
    async def _create_seasonal_decomposition(self, data: pd.DataFrame, template: Dict[str, Any], 
                                            title: Optional[str], variables: Optional[List[str]]) -> Figure:
        """Create seasonal decomposition visualization."""
        
        # Use temperature as the primary variable for decomposition
        target_var = 'temperature'
        if variables and len(variables) > 0:
            target_var = variables[0]
        
        if target_var not in data.columns:
            target_var = data.select_dtypes(include=[np.number]).columns[0]
        
        series = data[target_var].dropna()
        timestamps = data['timestamp'].iloc[:len(series)]
        
        # Simple seasonal decomposition (24-hour period)
        period = min(24, len(series) // 4)
        
        if period < 2:
            # Not enough data for decomposition
            fig, ax = plt.subplots(figsize=tuple(self.config["chart_settings"]["figure_size"]))
            ax.plot(timestamps, series)
            ax.set_title(f"{target_var.title()} - Insufficient data for decomposition")
            return fig
        
        # Calculate components manually
        seasonal = np.zeros(len(series))
        for i in range(period):
            indices = np.arange(i, len(series), period)
            if len(indices) > 1:
                seasonal_value = np.mean(series.iloc[indices])
                seasonal[indices] = seasonal_value
        
        # Trend (moving average)
        trend = series.rolling(window=period, center=True).mean()
        trend = trend.fillna(method='bfill').fillna(method='ffill')
        
        # Residual
        residual = series - trend - seasonal
        
        # Create plots
        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
        
        # Original
        axes[0].plot(timestamps, series, color='blue')
        axes[0].set_title('Original')
        axes[0].grid(True, alpha=0.3)
        
        # Trend
        axes[1].plot(timestamps, trend, color='orange')
        axes[1].set_title('Trend')
        axes[1].grid(True, alpha=0.3)
        
        # Seasonal
        axes[2].plot(timestamps, seasonal, color='green')
        axes[2].set_title('Seasonal')
        axes[2].grid(True, alpha=0.3)
        
        # Residual
        axes[3].plot(timestamps, residual, color='red')
        axes[3].set_title('Residual')
        axes[3].grid(True, alpha=0.3)
        
        # Format x-axis
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        plt.setp(axes[-1].xaxis.get_majorticklabels(), rotation=45)
        
        plt.suptitle(title or f"{target_var.title()} Seasonal Decomposition", 
                    fontsize=self.config["chart_settings"]["title_size"])
        plt.tight_layout()
        
        return fig
    
    async def _create_dashboard(self, data: pd.DataFrame, template: Dict[str, Any], 
                               title: Optional[str], variables: Optional[List[str]]) -> Figure:
        """Create comprehensive dashboard visualization."""
        
        fig = plt.figure(figsize=(15, 12))
        
        # Define subplot layout
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Current conditions (top row, left)
        ax1 = fig.add_subplot(gs[0, 0])
        if 'temperature' in data.columns:
            current_temp = data['temperature'].iloc[-1]
            ax1.text(0.5, 0.5, f'{current_temp:.1f}°C', ha='center', va='center', 
                    fontsize=24, fontweight='bold')
            ax1.set_title('Current Temperature')
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        ax1.axis('off')
        
        # 2. Humidity gauge (top row, middle)
        ax2 = fig.add_subplot(gs[0, 1])
        if 'humidity' in data.columns:
            current_humidity = data['humidity'].iloc[-1]
            ax2.text(0.5, 0.5, f'{current_humidity:.1f}%', ha='center', va='center', 
                    fontsize=24, fontweight='bold')
            ax2.set_title('Current Humidity')
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        ax2.axis('off')
        
        # 3. Wind speed (top row, right)
        ax3 = fig.add_subplot(gs[0, 2])
        if 'wind_speed' in data.columns:
            current_wind = data['wind_speed'].iloc[-1]
            ax3.text(0.5, 0.5, f'{current_wind:.1f}m/s', ha='center', va='center', 
                    fontsize=24, fontweight='bold')
            ax3.set_title('Current Wind Speed')
        ax3.set_xlim(0, 1)
        ax3.set_ylim(0, 1)
        ax3.axis('off')
        
        # 4. Temperature trend (middle row, full width)
        ax4 = fig.add_subplot(gs[1, :])
        if 'temperature' in data.columns:
            recent_data = data.tail(48)  # Last 48 hours
            ax4.plot(recent_data['timestamp'], recent_data['temperature'], 
                    color='red', linewidth=2)
            ax4.set_title('48-Hour Temperature Trend')
            ax4.set_ylabel('Temperature (°C)')
            ax4.grid(True, alpha=0.3)
            ax4.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
            plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45)
        
        # 5. Multi-variable chart (bottom left)
        ax5 = fig.add_subplot(gs[2, :2])
        variables_to_plot = ['humidity', 'pressure']
        colors = ['blue', 'green']
        
        for i, var in enumerate(variables_to_plot):
            if var in data.columns:
                recent_data = data.tail(24)  # Last 24 hours
                ax5_twin = ax5 if i == 0 else ax5.twinx()
                ax5_twin.plot(recent_data['timestamp'], recent_data[var], 
                             color=colors[i], label=var.title(), linewidth=2)
                ax5_twin.set_ylabel(var.title(), color=colors[i])
                ax5_twin.tick_params(axis='y', labelcolor=colors[i])
        
        ax5.set_title('24-Hour Multi-Variable Trend')
        ax5.grid(True, alpha=0.3)
        ax5.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
        
        # 6. Statistics summary (bottom right)
        ax6 = fig.add_subplot(gs[2, 2])
        stats_text = "24h Statistics:\n\n"
        
        for var in ['temperature', 'humidity', 'pressure']:
            if var in data.columns:
                recent = data[var].tail(24)
                stats_text += f"{var.title()}:\n"
                stats_text += f"  Min: {recent.min():.1f}\n"
                stats_text += f"  Max: {recent.max():.1f}\n"
                stats_text += f"  Avg: {recent.mean():.1f}\n\n"
        
        ax6.text(0.05, 0.95, stats_text, transform=ax6.transAxes, fontsize=10,
                verticalalignment='top', fontfamily='monospace')
        ax6.set_title('Recent Statistics')
        ax6.axis('off')
        
        plt.suptitle(title or "Weather Monitoring Dashboard", 
                    fontsize=self.config["chart_settings"]["title_size"])
        
        return fig
    
    async def _create_forecast(self, data: pd.DataFrame, template: Dict[str, Any], 
                              title: Optional[str], variables: Optional[List[str]]) -> Figure:
        """Create forecast visualization with confidence intervals."""
        
        target_var = 'temperature'
        if variables and len(variables) > 0:
            target_var = variables[0]
        
        if target_var not in data.columns:
            target_var = data.select_dtypes(include=[np.number]).columns[0]
        
        # Use last 100 points for visualization
        recent_data = data.tail(100)
        series = recent_data[target_var]
        timestamps = recent_data['timestamp']
        
        # Simple forecast (linear trend + seasonal)
        forecast_hours = 24
        
        # Calculate trend
        x = np.arange(len(series))
        trend_coef = np.polyfit(x, series, 1)[0]
        
        # Generate forecast
        future_x = np.arange(len(series), len(series) + forecast_hours)
        forecast = series.iloc[-1] + trend_coef * np.arange(1, forecast_hours + 1)
        
        # Add simple seasonality (daily cycle)
        for i in range(forecast_hours):
            hour_of_day = (timestamps.iloc[-1].hour + i) % 24
            seasonal_factor = np.sin(2 * np.pi * hour_of_day / 24) * 2  # 2-degree daily variation
            forecast[i] += seasonal_factor
        
        # Generate confidence intervals
        forecast_std = series.std() * 0.3  # 30% of historical std
        upper_bound = forecast + 1.96 * forecast_std
        lower_bound = forecast - 1.96 * forecast_std
        
        # Create forecast timestamps
        last_timestamp = timestamps.iloc[-1]
        forecast_timestamps = pd.date_range(start=last_timestamp + timedelta(hours=1), 
                                          periods=forecast_hours, freq='H')
        
        # Plot
        fig, ax = plt.subplots(figsize=tuple(self.config["chart_settings"]["figure_size"]))
        
        # Historical data
        ax.plot(timestamps, series, color='blue', linewidth=2, label='Historical')
        
        # Forecast
        ax.plot(forecast_timestamps, forecast, color='red', linewidth=2, 
               label='Forecast', linestyle='--')
        
        # Confidence intervals
        ax.fill_between(forecast_timestamps, lower_bound, upper_bound, 
                       color='red', alpha=0.2, label='95% Confidence')
        
        ax.set_title(title or f"{target_var.title()} Forecast (24 hours)")
        ax.set_ylabel(target_var.replace('_', ' ').title())
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Format x-axis
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        
        plt.tight_layout()
        return fig
    
    async def _create_anomaly(self, data: pd.DataFrame, template: Dict[str, Any], 
                             title: Optional[str], variables: Optional[List[str]]) -> Figure:
        """Create anomaly detection visualization."""
        
        target_var = 'temperature'
        if variables and len(variables) > 0:
            target_var = variables[0]
        
        if target_var not in data.columns:
            target_var = data.select_dtypes(include=[np.number]).columns[0]
        
        series = data[target_var]
        timestamps = data['timestamp']
        
        # Simple anomaly detection using z-score
        z_scores = np.abs((series - series.mean()) / series.std())
        anomaly_threshold = 2.5
        anomalies = z_scores > anomaly_threshold
        
        # Plot
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        
        # Main series with anomalies highlighted
        ax1.plot(timestamps, series, color='blue', linewidth=1, alpha=0.7, label='Normal')
        ax1.scatter(timestamps[anomalies], series[anomalies], 
                   color='red', s=50, zorder=5, label='Anomalies')
        
        # Add control limits
        mean_val = series.mean()
        std_val = series.std()
        ax1.axhline(y=mean_val + 2*std_val, color='orange', linestyle='--', alpha=0.7, label='+2σ')
        ax1.axhline(y=mean_val - 2*std_val, color='orange', linestyle='--', alpha=0.7, label='-2σ')
        ax1.axhline(y=mean_val, color='green', linestyle='-', alpha=0.7, label='Mean')
        
        ax1.set_title(f"{target_var.title()} with Anomaly Detection")
        ax1.set_ylabel(target_var.replace('_', ' ').title())
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Z-scores
        ax2.plot(timestamps, z_scores, color='purple', linewidth=1)
        ax2.axhline(y=anomaly_threshold, color='red', linestyle='--', 
                   label=f'Threshold ({anomaly_threshold})')
        ax2.fill_between(timestamps, 0, z_scores, where=(z_scores > anomaly_threshold), 
                        color='red', alpha=0.3, label='Anomaly Regions')
        
        ax2.set_title('Z-Score Anomaly Detection')
        ax2.set_ylabel('|Z-Score|')
        ax2.set_xlabel('Time')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Format x-axis
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
        
        plt.suptitle(title or f"{target_var.title()} Anomaly Analysis", 
                    fontsize=self.config["chart_settings"]["title_size"])
        plt.tight_layout()
        
        return fig
    
    async def _save_chart(self, fig: Figure, chart_type: str, title: Optional[str]) -> Path:
        """Save chart to file."""
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{chart_type}_{timestamp}.png"
        if title:
            safe_title = "".join(c for c in title if c.isalnum() or c in (' ', '_')).rstrip()
            filename = f"{safe_title.replace(' ', '_')}_{timestamp}.png"
        
        file_path = self.output_dir / filename
        
        fig.savefig(file_path, 
                   dpi=self.config["chart_settings"]["dpi"],
                   format=self.config["output_settings"]["format"],
                   bbox_inches=self.config["output_settings"]["bbox_inches"],
                   transparent=self.config["output_settings"]["transparent"],
                   pad_inches=self.config["output_settings"]["pad_inches"])
        
        return file_path
    
    def _figure_to_base64(self, fig: Figure) -> str:
        """Convert matplotlib figure to base64 string."""
        
        buffer = io.BytesIO()
        fig.savefig(buffer, format='png', 
                   dpi=self.config["chart_settings"]["dpi"],
                   bbox_inches='tight')
        buffer.seek(0)
        
        image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        buffer.close()
        
        return image_base64
    
    async def create_visualization_suite(self, data: pd.DataFrame, 
                                        title_prefix: Optional[str] = None) -> Dict[str, Any]:
        """Create a comprehensive suite of visualizations."""
        
        suite_results = {
            "creation_timestamp": datetime.now().isoformat(),
            "data_points": len(data),
            "visualizations": {},
            "summary": {}
        }
        
        # Define chart types to create
        chart_types = ["time_series", "correlation_heatmap", "distribution", "dashboard"]
        
        # Add advanced charts if enough data
        if len(data) > 100:
            chart_types.extend(["seasonal_decomposition", "forecast", "anomaly"])
        
        created_charts = []
        
        for chart_type in chart_types:
            try:
                title = f"{title_prefix} - {chart_type.replace('_', ' ').title()}" if title_prefix else None
                
                chart_result = await self.create_visualization(
                    data, chart_type, title, save_to_file=True, return_base64=False
                )
                
                suite_results["visualizations"][chart_type] = {
                    "title": chart_result["title"],
                    "file_path": chart_result.get("file_path"),
                    "created_at": chart_result["created_at"],
                    "variables": chart_result["variables"]
                }
                
                created_charts.append(chart_type)
                
            except Exception as e:
                logger.warning(f"Failed to create {chart_type} chart: {e}")
                suite_results["visualizations"][chart_type] = {
                    "error": str(e)
                }
        
        suite_results["summary"] = {
            "total_requested": len(chart_types),
            "successfully_created": len(created_charts),
            "failed": len(chart_types) - len(created_charts),
            "created_charts": created_charts
        }
        
        return suite_results
    
    def get_available_chart_types(self) -> List[str]:
        """Get list of available chart types."""
        return list(self.chart_templates.keys())
    
    def get_chart_description(self, chart_type: str) -> Optional[str]:
        """Get description of a specific chart type."""
        template = self.chart_templates.get(chart_type)
        return template.get("description") if template else None

async def main():
    """Main demonstration function."""
    
    print("📊 Visualization Engine - Step 8 Component Demonstration")
    print("=" * 60)
    
    if not MATPLOTLIB_AVAILABLE:
        print("❌ Matplotlib not available. Visualization features disabled.")
        return
    
    try:
        # Initialize visualization engine
        print("Initializing visualization engine...")
        viz_engine = VisualizationEngine()
        print("✓ Visualization engine initialized")
        
        # Generate sample data
        print("\nGenerating sample weather data for visualization...")
        
        n_points = 200
        timestamps = pd.date_range(start=datetime.now() - timedelta(hours=n_points), 
                                 periods=n_points, freq='H')
        
        # Create realistic weather data with patterns
        hours = np.arange(n_points)
        daily_pattern = np.sin(2 * np.pi * hours / 24)
        weekly_pattern = np.sin(2 * np.pi * hours / (24 * 7))
        
        temperature = 20 + 8 * daily_pattern + 2 * weekly_pattern + np.random.normal(0, 2, n_points)
        humidity = 60 - 0.5 * (temperature - 20) + np.random.normal(0, 5, n_points)
        pressure = 1013.25 + 5 * np.sin(2 * np.pi * hours / (24 * 3)) + np.random.normal(0, 3, n_points)
        wind_speed = np.abs(5 + 3 * daily_pattern + np.random.exponential(2, n_points))
        
        data = pd.DataFrame({
            'timestamp': timestamps,
            'temperature': temperature,
            'humidity': np.clip(humidity, 10, 95),
            'pressure': pressure,
            'wind_speed': wind_speed
        })
        
        print(f"✓ Generated {len(data)} data points over {n_points/24:.1f} days")
        
        # Show available chart types
        chart_types = viz_engine.get_available_chart_types()
        print(f"\n📋 Available Chart Types ({len(chart_types)}):")
        for chart_type in chart_types:
            description = viz_engine.get_chart_description(chart_type)
            print(f"  • {chart_type}: {description}")
        
        # Create individual visualizations
        print(f"\n🎨 Creating Individual Visualizations...")
        
        # Time series chart
        print("  Creating time series chart...")
        ts_result = await viz_engine.create_visualization(
            data, "time_series", "Weather Time Series Analysis", 
            variables=['temperature', 'humidity'], save_to_file=True
        )
        print(f"    ✓ Saved to: {ts_result.get('file_path', 'memory')}")
        
        # Dashboard
        print("  Creating weather dashboard...")
        dashboard_result = await viz_engine.create_visualization(
            data, "dashboard", "Weather Monitoring Dashboard", save_to_file=True
        )
        print(f"    ✓ Saved to: {dashboard_result.get('file_path', 'memory')}")
        
        # Correlation heatmap
        print("  Creating correlation heatmap...")
        corr_result = await viz_engine.create_visualization(
            data, "correlation_heatmap", "Weather Variables Correlation", save_to_file=True
        )
        print(f"    ✓ Saved to: {corr_result.get('file_path', 'memory')}")
        
        # Create comprehensive visualization suite
        print(f"\n🎭 Creating Comprehensive Visualization Suite...")
        suite_result = await viz_engine.create_visualization_suite(data, "Weather Analysis")
        
        suite_summary = suite_result["summary"]
        print(f"  ✓ Created {suite_summary['successfully_created']}/{suite_summary['total_requested']} visualizations")
        
        # Show created visualizations
        print(f"\n📊 Generated Visualizations:")
        for chart_type, viz_info in suite_result["visualizations"].items():
            if "file_path" in viz_info:
                print(f"  ✓ {chart_type.replace('_', ' ').title()}: {viz_info['file_path']}")
            else:
                print(f"  ❌ {chart_type.replace('_', ' ').title()}: {viz_info.get('error', 'Unknown error')}")
        
        # Show configuration
        print(f"\n⚙️ Visualization Configuration:")
        config = viz_engine.config
        print(f"  • Output format: {config['output_settings']['format']}")
        print(f"  • DPI: {config['chart_settings']['dpi']}")
        print(f"  • Figure size: {config['chart_settings']['figure_size']}")
        print(f"  • Color palette: {config['chart_settings']['color_palette']}")
        print(f"  • Output directory: {viz_engine.output_dir}")
        
        print("\n✅ Step 8: Visualization Engine - COMPLETED!")
        print("\nVisualization Engine Features:")
        print("  ✓ Comprehensive chart templates (8 types)")
        print("  ✓ Time series analysis with multiple variables")
        print("  ✓ Statistical visualizations (correlation, distribution)")
        print("  ✓ Advanced analytics charts (decomposition, forecasting)")
        print("  ✓ Interactive dashboard creation")
        print("  ✓ Anomaly detection visualization")
        print("  ✓ Automated visualization suites")
        print("  ✓ Configurable styling and themes")
        print("  ✓ File output and base64 encoding")
        
        return suite_result
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise

if __name__ == "__main__":
    asyncio.run(main())
