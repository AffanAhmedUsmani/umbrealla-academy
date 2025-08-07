"""
Data Visualization Module
Provides comprehensive visualization capabilities for weather data and analytics.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple, Union
from datetime import datetime, timedelta
import logging
import warnings
warnings.filterwarnings('ignore')

# Try to import optional visualization packages
try:
    import plotly.graph_objects as go
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

logger = logging.getLogger(__name__)

class WeatherVisualizer:
    """Comprehensive weather data visualization."""
    
    def __init__(self, style: str = "whitegrid", palette: str = "husl"):
        """Initialize the visualizer."""
        self.style = style
        self.palette = palette
        
        # Set matplotlib and seaborn style
        plt.style.use('default')
        sns.set_style(style)
        sns.set_palette(palette)
        
        # Color mapping for different variables
        self.color_map = {
            'temperature': '#FF6B6B',
            'humidity': '#4ECDC4',
            'pressure': '#45B7D1', 
            'wind_speed': '#96CEB4',
            'precipitation': '#FFEAA7',
            'forecast': '#A29BFE',
            'anomaly': '#FD79A8'
        }
        
        logger.info("WeatherVisualizer initialized")
    
    def plot_time_series(
        self,
        data: pd.DataFrame,
        variables: List[str],
        title: str = "Weather Time Series",
        figsize: Tuple[int, int] = (15, 10),
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Create time series plots for weather variables."""
        
        n_vars = len(variables)
        fig, axes = plt.subplots(n_vars, 1, figsize=figsize, sharex=True)
        
        if n_vars == 1:
            axes = [axes]
        
        for i, var in enumerate(variables):
            if var in data.columns:
                color = self.color_map.get(var, None)
                
                # Plot the time series
                axes[i].plot(
                    data.index if isinstance(data.index, pd.DatetimeIndex) else data['timestamp'],
                    data[var],
                    color=color,
                    linewidth=1.5,
                    alpha=0.8
                )
                
                axes[i].set_ylabel(var.replace('_', ' ').title())
                axes[i].grid(True, alpha=0.3)
                axes[i].set_title(f"{var.replace('_', ' ').title()} Over Time")
                
                # Add statistical info
                mean_val = data[var].mean()
                std_val = data[var].std()
                axes[i].axhline(mean_val, color='red', linestyle='--', alpha=0.7, label=f'Mean: {mean_val:.2f}')
                axes[i].axhline(mean_val + std_val, color='orange', linestyle=':', alpha=0.5)
                axes[i].axhline(mean_val - std_val, color='orange', linestyle=':', alpha=0.5)
                axes[i].legend()
        
        plt.xlabel('Time')
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Time series plot saved to {save_path}")
        
        return fig
    
    def plot_correlation_matrix(
        self,
        data: pd.DataFrame,
        title: str = "Weather Variables Correlation",
        figsize: Tuple[int, int] = (10, 8),
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Create correlation matrix heatmap."""
        
        # Calculate correlation matrix
        numeric_data = data.select_dtypes(include=[np.number])
        corr_matrix = numeric_data.corr()
        
        # Create the plot
        fig, ax = plt.subplots(figsize=figsize)
        
        # Create heatmap
        sns.heatmap(
            corr_matrix,
            annot=True,
            cmap='RdBu_r',
            center=0,
            square=True,
            fmt='.2f',
            cbar_kws={'shrink': 0.8},
            ax=ax
        )
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Correlation matrix saved to {save_path}")
        
        return fig
    
    def plot_distributions(
        self,
        data: pd.DataFrame,
        variables: List[str],
        title: str = "Variable Distributions",
        figsize: Tuple[int, int] = (15, 10),
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Create distribution plots for variables."""
        
        n_vars = len(variables)
        n_cols = min(3, n_vars)
        n_rows = (n_vars + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = axes.flatten() if n_vars > 1 else [axes]
        
        for i, var in enumerate(variables):
            if var in data.columns and i < len(axes):
                color = self.color_map.get(var, None)
                
                # Histogram with KDE
                sns.histplot(
                    data[var].dropna(),
                    kde=True,
                    color=color,
                    alpha=0.7,
                    ax=axes[i]
                )
                
                # Add statistics
                mean_val = data[var].mean()
                median_val = data[var].median()
                
                axes[i].axvline(mean_val, color='red', linestyle='--', label=f'Mean: {mean_val:.2f}')
                axes[i].axvline(median_val, color='green', linestyle=':', label=f'Median: {median_val:.2f}')
                
                axes[i].set_title(f"{var.replace('_', ' ').title()} Distribution")
                axes[i].legend()
                axes[i].grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(len(variables), len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Distribution plots saved to {save_path}")
        
        return fig
    
    def plot_seasonal_patterns(
        self,
        data: pd.DataFrame,
        variable: str,
        title: str = None,
        figsize: Tuple[int, int] = (15, 8),
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot seasonal patterns (hourly, daily, monthly)."""
        
        if title is None:
            title = f"{variable.replace('_', ' ').title()} Seasonal Patterns"
        
        # Ensure we have datetime index
        if not isinstance(data.index, pd.DatetimeIndex):
            if 'timestamp' in data.columns:
                data = data.set_index('timestamp')
            else:
                logger.warning("No datetime index found for seasonal analysis")
                return None
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        color = self.color_map.get(variable, '#636EFA')
        
        # Hourly pattern
        hourly_mean = data.groupby(data.index.hour)[variable].mean()
        axes[0, 0].plot(hourly_mean.index, hourly_mean.values, marker='o', color=color, linewidth=2)
        axes[0, 0].set_title('Hourly Pattern')
        axes[0, 0].set_xlabel('Hour of Day')
        axes[0, 0].set_ylabel(variable.replace('_', ' ').title())
        axes[0, 0].grid(True, alpha=0.3)
        
        # Daily pattern (day of week)
        daily_mean = data.groupby(data.index.dayofweek)[variable].mean()
        day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        axes[0, 1].bar(range(7), daily_mean.values, color=color, alpha=0.7)
        axes[0, 1].set_title('Day of Week Pattern')
        axes[0, 1].set_xlabel('Day of Week')
        axes[0, 1].set_ylabel(variable.replace('_', ' ').title())
        axes[0, 1].set_xticks(range(7))
        axes[0, 1].set_xticklabels(day_names)
        axes[0, 1].grid(True, alpha=0.3)
        
        # Monthly pattern
        monthly_mean = data.groupby(data.index.month)[variable].mean()
        axes[1, 0].plot(monthly_mean.index, monthly_mean.values, marker='s', color=color, linewidth=2)
        axes[1, 0].set_title('Monthly Pattern')
        axes[1, 0].set_xlabel('Month')
        axes[1, 0].set_ylabel(variable.replace('_', ' ').title())
        axes[1, 0].grid(True, alpha=0.3)
        
        # Seasonal boxplot
        data_with_season = data.copy()
        data_with_season['season'] = data_with_season.index.month % 12 // 3
        season_names = ['Winter', 'Spring', 'Summer', 'Fall']
        
        seasonal_data = []
        for season in range(4):
            seasonal_data.append(data_with_season[data_with_season['season'] == season][variable].dropna())
        
        axes[1, 1].boxplot(seasonal_data, labels=season_names)
        axes[1, 1].set_title('Seasonal Distribution')
        axes[1, 1].set_ylabel(variable.replace('_', ' ').title())
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Seasonal patterns plot saved to {save_path}")
        
        return fig
    
    def plot_forecast_comparison(
        self,
        historical_data: pd.DataFrame,
        forecast_data: pd.DataFrame,
        actual_data: Optional[pd.DataFrame] = None,
        variable: str = 'temperature',
        title: str = "Forecast vs Actual",
        figsize: Tuple[int, int] = (15, 6),
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot forecast comparison with actual data."""
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot historical data
        hist_x = historical_data.index if isinstance(historical_data.index, pd.DatetimeIndex) else historical_data['timestamp']
        ax.plot(hist_x, historical_data[variable], 
               label='Historical', color='blue', linewidth=2, alpha=0.8)
        
        # Plot forecast
        forecast_x = forecast_data['timestamp'] if 'timestamp' in forecast_data.columns else forecast_data.index
        if 'forecast' in forecast_data.columns:
            ax.plot(forecast_x, forecast_data['forecast'],
                   label='Forecast', color='red', linewidth=2, linestyle='--')
        
        # Plot confidence intervals if available
        if 'lower_bound' in forecast_data.columns and 'upper_bound' in forecast_data.columns:
            ax.fill_between(forecast_x, 
                          forecast_data['lower_bound'], 
                          forecast_data['upper_bound'],
                          alpha=0.3, color='red', label='Confidence Interval')
        
        # Plot actual data for comparison if available
        if actual_data is not None:
            actual_x = actual_data.index if isinstance(actual_data.index, pd.DatetimeIndex) else actual_data['timestamp']
            ax.plot(actual_x, actual_data[variable],
                   label='Actual', color='green', linewidth=2, alpha=0.8)
        
        ax.set_xlabel('Time')
        ax.set_ylabel(variable.replace('_', ' ').title())
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Forecast comparison plot saved to {save_path}")
        
        return fig
    
    def plot_anomaly_detection(
        self,
        data: pd.DataFrame,
        variable: str,
        anomalies: pd.Series,
        title: str = None,
        figsize: Tuple[int, int] = (15, 6),
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot anomaly detection results."""
        
        if title is None:
            title = f"{variable.replace('_', ' ').title()} Anomaly Detection"
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot normal data points
        normal_mask = ~anomalies
        time_index = data.index if isinstance(data.index, pd.DatetimeIndex) else data['timestamp']
        
        ax.scatter(time_index[normal_mask], data[variable][normal_mask],
                  c='blue', alpha=0.6, s=20, label='Normal')
        
        # Plot anomalies
        if anomalies.any():
            ax.scatter(time_index[anomalies], data[variable][anomalies],
                      c='red', alpha=0.8, s=50, marker='x', label='Anomalies')
        
        ax.set_xlabel('Time')
        ax.set_ylabel(variable.replace('_', ' ').title())
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Anomaly detection plot saved to {save_path}")
        
        return fig
    
    def plot_model_performance(
        self,
        metrics_data: pd.DataFrame,
        title: str = "Model Performance Comparison",
        figsize: Tuple[int, int] = (12, 6),
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot model performance comparison."""
        
        # Extract metrics
        metrics = ['mae', 'rmse', 'mape']
        available_metrics = [m for m in metrics if any(col.startswith(m) for col in metrics_data.columns)]
        
        if not available_metrics:
            logger.warning("No recognized metrics found in data")
            return None
        
        n_metrics = len(available_metrics)
        fig, axes = plt.subplots(1, n_metrics, figsize=figsize)
        
        if n_metrics == 1:
            axes = [axes]
        
        models = metrics_data['model'] if 'model' in metrics_data.columns else metrics_data.index
        
        for i, metric in enumerate(available_metrics):
            # Find the appropriate column (with or without _mean suffix)
            metric_col = None
            for col in metrics_data.columns:
                if col.startswith(metric):
                    metric_col = col
                    break
            
            if metric_col:
                values = metrics_data[metric_col]
                bars = axes[i].bar(models, values, alpha=0.7, color=plt.cm.Set3(np.arange(len(models))))
                
                # Add value labels on bars
                for bar, value in zip(bars, values):
                    height = bar.get_height()
                    axes[i].text(bar.get_x() + bar.get_width()/2., height,
                               f'{value:.3f}', ha='center', va='bottom')
                
                axes[i].set_title(f'{metric.upper()} Comparison')
                axes[i].set_ylabel(metric.upper())
                axes[i].grid(True, alpha=0.3)
                
                # Rotate x-axis labels if needed
                if len(str(models.iloc[0] if hasattr(models, 'iloc') else models[0])) > 6:
                    axes[i].tick_params(axis='x', rotation=45)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Model performance plot saved to {save_path}")
        
        return fig
    
    def create_dashboard_summary(
        self,
        data: pd.DataFrame,
        forecast_data: Optional[pd.DataFrame] = None,
        title: str = "Weather Dashboard Summary",
        figsize: Tuple[int, int] = (20, 12),
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """Create a comprehensive dashboard summary."""
        
        fig = plt.figure(figsize=figsize)
        
        # Create a grid layout
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
        
        # Current weather summary (top left)
        ax1 = fig.add_subplot(gs[0, :2])
        recent_data = data.tail(24)  # Last 24 hours
        for var in ['temperature', 'humidity', 'pressure']:
            if var in data.columns:
                color = self.color_map.get(var, None)
                ax1.plot(recent_data.index, recent_data[var], 
                        label=var.replace('_', ' ').title(), color=color, linewidth=2)
        ax1.set_title('Last 24 Hours', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Current values (top right)
        ax2 = fig.add_subplot(gs[0, 2:])
        current_values = data.iloc[-1]
        metrics = ['temperature', 'humidity', 'pressure', 'wind_speed']
        available_metrics = [m for m in metrics if m in current_values.index]
        
        y_pos = np.arange(len(available_metrics))
        values = [current_values[m] for m in available_metrics]
        colors = [self.color_map.get(m, 'skyblue') for m in available_metrics]
        
        ax2.barh(y_pos, values, color=colors, alpha=0.7)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([m.replace('_', ' ').title() for m in available_metrics])
        ax2.set_title('Current Values', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # Temperature distribution (middle left)
        ax3 = fig.add_subplot(gs[1, :2])
        if 'temperature' in data.columns:
            ax3.hist(data['temperature'].dropna(), bins=30, alpha=0.7, 
                    color=self.color_map['temperature'], edgecolor='black')
            ax3.axvline(data['temperature'].mean(), color='red', linestyle='--', 
                       label=f'Mean: {data["temperature"].mean():.1f}°C')
            ax3.set_title('Temperature Distribution', fontsize=12, fontweight='bold')
            ax3.set_xlabel('Temperature (°C)')
            ax3.set_ylabel('Frequency')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        # Forecast (middle right)
        ax4 = fig.add_subplot(gs[1, 2:])
        if forecast_data is not None and 'forecast' in forecast_data.columns:
            forecast_x = forecast_data['timestamp'] if 'timestamp' in forecast_data.columns else range(len(forecast_data))
            ax4.plot(forecast_x, forecast_data['forecast'], 
                    color='red', linewidth=2, marker='o', markersize=4)
            ax4.set_title('Temperature Forecast', fontsize=12, fontweight='bold')
            ax4.set_ylabel('Temperature (°C)')
            ax4.grid(True, alpha=0.3)
        else:
            ax4.text(0.5, 0.5, 'No Forecast Data', ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title('Temperature Forecast', fontsize=12, fontweight='bold')
        
        # Correlation heatmap (bottom)
        ax5 = fig.add_subplot(gs[2, :])
        numeric_data = data.select_dtypes(include=[np.number])
        if len(numeric_data.columns) > 1:
            corr_matrix = numeric_data.corr()
            im = ax5.imshow(corr_matrix, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)
            ax5.set_xticks(range(len(corr_matrix.columns)))
            ax5.set_yticks(range(len(corr_matrix.columns)))
            ax5.set_xticklabels(corr_matrix.columns, rotation=45, ha='right')
            ax5.set_yticklabels(corr_matrix.columns)
            
            # Add correlation values
            for i in range(len(corr_matrix.columns)):
                for j in range(len(corr_matrix.columns)):
                    ax5.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}', 
                           ha='center', va='center', fontsize=8)
            
            ax5.set_title('Variable Correlations', fontsize=12, fontweight='bold')
            
            # Add colorbar
            cbar = plt.colorbar(im, ax=ax5, shrink=0.6)
            cbar.set_label('Correlation')
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Dashboard summary saved to {save_path}")
        
        return fig
    
    def close_all_figures(self):
        """Close all matplotlib figures to free memory."""
        plt.close('all')
        logger.info("All figures closed")


def create_weather_visualizer(style: str = "whitegrid", palette: str = "husl") -> WeatherVisualizer:
    """Create a WeatherVisualizer instance."""
    return WeatherVisualizer(style, palette)
