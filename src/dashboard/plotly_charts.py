"""
Interactive Charts with Plotly
Creates interactive visualizations for weather data and analytics.
"""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Union
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

class WeatherCharts:
    """Interactive weather charts using Plotly."""
    
    def __init__(self, theme: str = "plotly_white"):
        """Initialize the chart generator."""
        self.theme = theme
        self.color_palette = {
            'temperature': '#FF6B6B',
            'humidity': '#4ECDC4', 
            'pressure': '#45B7D1',
            'wind_speed': '#96CEB4',
            'precipitation': '#FFEAA7',
            'forecast': '#A29BFE',
            'anomaly': '#FD79A8'
        }
        
    def create_time_series_chart(
        self,
        data: pd.DataFrame,
        variables: List[str],
        title: str = "Weather Time Series",
        height: int = 500
    ) -> go.Figure:
        """Create an interactive time series chart."""
        
        fig = make_subplots(
            rows=len(variables),
            cols=1,
            subplot_titles=variables,
            shared_xaxes=True,
            vertical_spacing=0.05
        )
        
        for i, var in enumerate(variables, 1):
            if var in data.columns:
                color = self.color_palette.get(var, '#636EFA')
                
                fig.add_trace(
                    go.Scatter(
                        x=data.index if isinstance(data.index, pd.DatetimeIndex) else data['timestamp'],
                        y=data[var],
                        name=var.replace('_', ' ').title(),
                        line=dict(color=color, width=2),
                        hovertemplate=f"{var}: %{{y:.2f}}<br>Time: %{{x}}<extra></extra>"
                    ),
                    row=i, col=1
                )
        
        fig.update_layout(
            title=title,
            height=height,
            template=self.theme,
            showlegend=True,
            hovermode='x unified'
        )
        
        fig.update_xaxes(title_text="Time", row=len(variables), col=1)
        
        return fig
    
    def create_correlation_heatmap(
        self,
        correlation_matrix: pd.DataFrame,
        title: str = "Weather Variables Correlation"
    ) -> go.Figure:
        """Create a correlation heatmap."""
        
        fig = go.Figure(data=go.Heatmap(
            z=correlation_matrix.values,
            x=correlation_matrix.columns,
            y=correlation_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            text=correlation_matrix.values,
            texttemplate='%{text:.2f}',
            textfont={'size': 10},
            hovertemplate='%{x} vs %{y}<br>Correlation: %{z:.3f}<extra></extra>'
        ))
        
        fig.update_layout(
            title=title,
            template=self.theme,
            width=600,
            height=600
        )
        
        return fig
    
    def create_distribution_chart(
        self,
        data: pd.DataFrame,
        variable: str,
        bins: int = 30,
        title: str = None
    ) -> go.Figure:
        """Create a distribution chart with statistics."""
        
        if title is None:
            title = f"{variable.replace('_', ' ').title()} Distribution"
        
        # Create histogram
        fig = go.Figure()
        
        fig.add_trace(go.Histogram(
            x=data[variable].dropna(),
            nbinsx=bins,
            name='Distribution',
            marker_color=self.color_palette.get(variable, '#636EFA'),
            opacity=0.7
        ))
        
        # Add statistics
        mean_val = data[variable].mean()
        median_val = data[variable].median()
        std_val = data[variable].std()
        
        fig.add_vline(
            x=mean_val,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Mean: {mean_val:.2f}"
        )
        
        fig.add_vline(
            x=median_val,
            line_dash="dot",
            line_color="green", 
            annotation_text=f"Median: {median_val:.2f}"
        )
        
        fig.update_layout(
            title=title,
            xaxis_title=variable.replace('_', ' ').title(),
            yaxis_title='Frequency',
            template=self.theme,
            showlegend=False
        )
        
        return fig
    
    def create_forecast_chart(
        self,
        historical_data: pd.DataFrame,
        forecast_data: pd.DataFrame,
        variable: str = 'temperature',
        title: str = "Weather Forecast"
    ) -> go.Figure:
        """Create a forecast visualization."""
        
        fig = go.Figure()
        
        # Historical data
        fig.add_trace(go.Scatter(
            x=historical_data.index if isinstance(historical_data.index, pd.DatetimeIndex) else historical_data['timestamp'],
            y=historical_data[variable],
            name='Historical',
            line=dict(color=self.color_palette.get(variable, '#636EFA'), width=2),
            hovertemplate=f"Historical {variable}: %{{y:.2f}}<br>Time: %{{x}}<extra></extra>"
        ))
        
        # Forecast data
        if 'forecast' in forecast_data.columns:
            fig.add_trace(go.Scatter(
                x=forecast_data['timestamp'] if 'timestamp' in forecast_data.columns else forecast_data.index,
                y=forecast_data['forecast'],
                name='Forecast',
                line=dict(color=self.color_palette['forecast'], width=2, dash='dash'),
                hovertemplate=f"Forecast: %{{y:.2f}}<br>Time: %{{x}}<extra></extra>"
            ))
        
        # Confidence intervals if available
        if 'lower_bound' in forecast_data.columns and 'upper_bound' in forecast_data.columns:
            fig.add_trace(go.Scatter(
                x=forecast_data['timestamp'] if 'timestamp' in forecast_data.columns else forecast_data.index,
                y=forecast_data['upper_bound'],
                fill=None,
                mode='lines',
                line_color='rgba(0,0,0,0)',
                name='Upper Bound'
            ))
            
            fig.add_trace(go.Scatter(
                x=forecast_data['timestamp'] if 'timestamp' in forecast_data.columns else forecast_data.index,
                y=forecast_data['lower_bound'],
                fill='tonexty',
                mode='lines',
                line_color='rgba(0,0,0,0)',
                name='Confidence Interval',
                fillcolor='rgba(162, 155, 254, 0.3)'
            ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Time',
            yaxis_title=variable.replace('_', ' ').title(),
            template=self.theme,
            hovermode='x unified'
        )
        
        return fig
    
    def create_seasonal_decomposition_chart(
        self,
        decomposition_data: Dict[str, pd.Series],
        title: str = "Seasonal Decomposition"
    ) -> go.Figure:
        """Create seasonal decomposition visualization."""
        
        components = ['observed', 'trend', 'seasonal', 'residual']
        available_components = [comp for comp in components if comp in decomposition_data]
        
        fig = make_subplots(
            rows=len(available_components),
            cols=1,
            subplot_titles=[comp.title() for comp in available_components],
            shared_xaxes=True,
            vertical_spacing=0.05
        )
        
        colors = ['#636EFA', '#EF553B', '#00CC96', '#AB63FA']
        
        for i, component in enumerate(available_components, 1):
            series = decomposition_data[component]
            
            fig.add_trace(
                go.Scatter(
                    x=series.index,
                    y=series.values,
                    name=component.title(),
                    line=dict(color=colors[i-1], width=2),
                    hovertemplate=f"{component}: %{{y:.2f}}<br>Time: %{{x}}<extra></extra>"
                ),
                row=i, col=1
            )
        
        fig.update_layout(
            title=title,
            height=150 * len(available_components),
            template=self.theme,
            showlegend=False
        )
        
        fig.update_xaxes(title_text="Time", row=len(available_components), col=1)
        
        return fig
    
    def create_feature_importance_chart(
        self,
        feature_importance: Dict[str, float],
        top_n: int = 20,
        title: str = "Feature Importance"
    ) -> go.Figure:
        """Create feature importance visualization."""
        
        # Sort features by importance
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        top_features = sorted_features[:top_n]
        
        features, importance = zip(*top_features)
        
        fig = go.Figure(go.Bar(
            x=list(importance),
            y=list(features),
            orientation='h',
            marker_color='lightblue',
            hovertemplate='Feature: %{y}<br>Importance: %{x:.3f}<extra></extra>'
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Importance Score',
            yaxis_title='Features',
            template=self.theme,
            height=max(400, len(features) * 25)
        )
        
        return fig
    
    def create_anomaly_detection_chart(
        self,
        data: pd.DataFrame,
        variable: str,
        anomalies: pd.Series,
        title: str = "Anomaly Detection"
    ) -> go.Figure:
        """Create anomaly detection visualization."""
        
        fig = go.Figure()
        
        # Normal data points
        normal_mask = ~anomalies
        fig.add_trace(go.Scatter(
            x=data.index[normal_mask],
            y=data[variable][normal_mask],
            mode='markers',
            name='Normal',
            marker=dict(color='blue', size=4),
            hovertemplate=f"Normal {variable}: %{{y:.2f}}<br>Time: %{{x}}<extra></extra>"
        ))
        
        # Anomaly points
        if anomalies.any():
            fig.add_trace(go.Scatter(
                x=data.index[anomalies],
                y=data[variable][anomalies],
                mode='markers',
                name='Anomalies',
                marker=dict(color='red', size=8, symbol='x'),
                hovertemplate=f"Anomaly {variable}: %{{y:.2f}}<br>Time: %{{x}}<extra></extra>"
            ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Time',
            yaxis_title=variable.replace('_', ' ').title(),
            template=self.theme
        )
        
        return fig
    
    def create_model_comparison_chart(
        self,
        model_metrics: pd.DataFrame,
        metric: str = 'mae',
        title: str = "Model Performance Comparison"
    ) -> go.Figure:
        """Create model comparison chart."""
        
        if metric + '_mean' in model_metrics.columns:
            metric_col = metric + '_mean'
            error_col = metric + '_std' if metric + '_std' in model_metrics.columns else None
        else:
            metric_col = metric
            error_col = None
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=model_metrics['model'] if 'model' in model_metrics.columns else model_metrics.index,
            y=model_metrics[metric_col],
            error_y=dict(array=model_metrics[error_col]) if error_col else None,
            marker_color='lightgreen',
            hovertemplate=f'Model: %{{x}}<br>{metric.upper()}: %{{y:.3f}}<extra></extra>'
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Model',
            yaxis_title=metric.upper(),
            template=self.theme
        )
        
        return fig
    
    def create_weather_dashboard_summary(
        self,
        current_weather: Dict[str, float],
        forecast_summary: Dict[str, Any],
        title: str = "Weather Dashboard Summary"
    ) -> go.Figure:
        """Create a summary dashboard with current weather and forecast."""
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Current Weather', 'Forecast Trend', 'Temperature Distribution', 'Model Accuracy'],
            specs=[[{"type": "indicator"}, {"type": "scatter"}],
                   [{"type": "histogram"}, {"type": "bar"}]]
        )
        
        # Current weather indicators
        temp = current_weather.get('temperature', 0)
        humidity = current_weather.get('humidity', 0)
        
        fig.add_trace(go.Indicator(
            mode="gauge+number",
            value=temp,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Temperature (°C)"},
            gauge={'axis': {'range': [-20, 40]},
                   'bar': {'color': "darkblue"},
                   'steps': [{'range': [-20, 0], 'color': "lightgray"},
                            {'range': [0, 20], 'color': "gray"},
                            {'range': [20, 40], 'color': "lightblue"}],
                   'threshold': {'line': {'color': "red", 'width': 4},
                               'thickness': 0.75, 'value': 30}}
        ), row=1, col=1)
        
        # Forecast trend (if available)
        if 'forecast_data' in forecast_summary:
            forecast_data = forecast_summary['forecast_data']
            fig.add_trace(go.Scatter(
                x=list(range(len(forecast_data))),
                y=forecast_data,
                mode='lines+markers',
                name='Forecast',
                line=dict(color='red')
            ), row=1, col=2)
        
        fig.update_layout(
            title=title,
            template=self.theme,
            height=600
        )
        
        return fig


def create_weather_charts(theme: str = "plotly_white") -> WeatherCharts:
    """Create a WeatherCharts instance."""
    return WeatherCharts(theme)
