"""
Main Analytics Module for Weather Time-Series System
Orchestrates all analytics components including feature engineering, 
forecasting, and statistical analysis.
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Union
import json
from pathlib import Path

# Try importing required packages with graceful fallbacks
try:
    import pandas as pd
    import numpy as np
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False
    logging.warning("Pandas/NumPy not available. Install with: pip install pandas numpy")

from config.settings import get_settings
from src.database.influxdb_client import InfluxDBClient
from src.database.postgresql_client import PostgreSQLClient

logger = logging.getLogger(__name__)


class WeatherAnalyticsOrchestrator:
    """Main orchestrator for weather analytics pipeline."""
    
    def __init__(self):
        """Initialize the analytics orchestrator."""
        self.settings = get_settings()
        self.influxdb_client = None
        self.postgresql_client = None
        
        # Analytics components (initialized when needed)
        self.feature_engineer = None
        self.statistical_analyzer = None
        self.forecasters = {}
        self.model_evaluator = None
        
        # Cache for analysis results
        self.analysis_cache = {}
        self.cache_timeout = timedelta(hours=1)
        
    async def initialize(self) -> bool:
        """Initialize database connections and analytics components."""
        try:
            # Initialize database clients
            self.influxdb_client = InfluxDBClient()
            await self.influxdb_client.connect()
            
            self.postgresql_client = PostgreSQLClient()
            await self.postgresql_client.connect()
            
            # Initialize analytics components if pandas is available
            if PANDAS_AVAILABLE:
                await self._initialize_analytics_components()
            else:
                logger.warning("Analytics components not available without pandas")
            
            logger.info("Analytics orchestrator initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize analytics orchestrator: {e}")
            return False
    
    async def _initialize_analytics_components(self):
        """Initialize analytics components."""
        try:
            # Feature engineering
            from .feature_engineering import WeatherFeatureEngineer
            self.feature_engineer = WeatherFeatureEngineer()
            
            # Statistical analysis
            from .statistical_analysis import create_statistical_analyzer
            self.statistical_analyzer = create_statistical_analyzer()
            
            # Forecasting models
            from .time_series_models import (
                create_forecasting_pipeline, 
                create_model_evaluator,
                ModelType,
                ForecastConfig
            )
            
            # Initialize different forecasting models
            config = ForecastConfig()
            
            # Try to initialize each model type
            model_types = [ModelType.PROPHET, ModelType.ARIMA, ModelType.ENSEMBLE]
            
            for model_type in model_types:
                try:
                    model = create_forecasting_pipeline(model_type, config)
                    self.forecasters[model_type.value] = model
                    logger.info(f"Initialized {model_type.value} forecaster")
                except Exception as e:
                    logger.warning(f"Failed to initialize {model_type.value} forecaster: {e}")
            
            # Model evaluator
            self.model_evaluator = create_model_evaluator()
            
            logger.info("Analytics components initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize analytics components: {e}")
    
    async def get_weather_data(
        self, 
        location: str,
        start_time: datetime = None,
        end_time: datetime = None,
        limit: int = 1000
    ) -> Optional[pd.DataFrame]:
        """Retrieve weather data from InfluxDB."""
        if not PANDAS_AVAILABLE:
            logger.error("Pandas not available for data retrieval")
            return None
        
        try:
            # Default time range - last 7 days
            if end_time is None:
                end_time = datetime.utcnow()
            if start_time is None:
                start_time = end_time - timedelta(days=7)
            
            # Query InfluxDB
            query = f'''
                from(bucket: "{self.settings.INFLUXDB_BUCKET}")
                |> range(start: {start_time.isoformat()}Z, stop: {end_time.isoformat()}Z)
                |> filter(fn: (r) => r["_measurement"] == "weather_data")
                |> filter(fn: (r) => r["location"] == "{location}")
                |> limit(n: {limit})
                |> sort(columns: ["_time"])
            '''
            
            result = await self.influxdb_client.query(query)
            
            if not result:
                logger.warning(f"No data found for location: {location}")
                return None
            
            # Convert to pandas DataFrame
            data_points = []
            for table in result:
                for record in table.records:
                    data_points.append({
                        'timestamp': record.get_time(),
                        'location': record.values.get('location'),
                        'field': record.get_field(),
                        'value': record.get_value()
                    })
            
            if not data_points:
                return None
            
            df = pd.DataFrame(data_points)
            
            # Pivot to have fields as columns
            df_pivot = df.pivot_table(
                index=['timestamp', 'location'], 
                columns='field', 
                values='value', 
                aggfunc='first'
            ).reset_index()
            
            # Clean column names
            df_pivot.columns.name = None
            df_pivot = df_pivot.set_index('timestamp')
            
            logger.info(f"Retrieved {len(df_pivot)} records for {location}")
            return df_pivot
            
        except Exception as e:
            logger.error(f"Failed to retrieve weather data: {e}")
            return None
    
    async def analyze_weather_patterns(
        self, 
        location: str,
        target_variable: str = 'temperature',
        days_back: int = 30
    ) -> Dict[str, Any]:
        """Perform comprehensive weather pattern analysis."""
        if not PANDAS_AVAILABLE or not self.statistical_analyzer:
            logger.error("Statistical analysis not available")
            return {'error': 'Statistical analysis components not available'}
        
        try:
            # Check cache
            cache_key = f"patterns_{location}_{target_variable}_{days_back}"
            if cache_key in self.analysis_cache:
                cached_time, cached_result = self.analysis_cache[cache_key]
                if datetime.utcnow() - cached_time < self.cache_timeout:
                    logger.info("Returning cached analysis results")
                    return cached_result
            
            # Get data
            end_time = datetime.utcnow()
            start_time = end_time - timedelta(days=days_back)
            
            data = await self.get_weather_data(location, start_time, end_time)
            
            if data is None or data.empty:
                return {'error': 'No data available for analysis'}
            
            # Perform comprehensive statistical analysis
            analysis_results = self.statistical_analyzer.comprehensive_analysis(
                data, target_variable
            )
            
            # Add metadata
            analysis_results['metadata'] = {
                'location': location,
                'target_variable': target_variable,
                'analysis_period': {
                    'start': start_time.isoformat(),
                    'end': end_time.isoformat(),
                    'days': days_back
                },
                'data_points': len(data),
                'analysis_timestamp': datetime.utcnow().isoformat()
            }
            
            # Cache results
            self.analysis_cache[cache_key] = (datetime.utcnow(), analysis_results)
            
            logger.info(f"Completed pattern analysis for {location}")
            return analysis_results
            
        except Exception as e:
            logger.error(f"Pattern analysis failed: {e}")
            return {'error': f'Analysis failed: {str(e)}'}
    
    async def generate_features(
        self, 
        location: str,
        days_back: int = 30
    ) -> Optional[pd.DataFrame]:
        """Generate engineered features for weather data."""
        if not PANDAS_AVAILABLE or not self.feature_engineer:
            logger.error("Feature engineering not available")
            return None
        
        try:
            # Get data
            end_time = datetime.utcnow()
            start_time = end_time - timedelta(days=days_back)
            
            data = await self.get_weather_data(location, start_time, end_time)
            
            if data is None or data.empty:
                logger.warning(f"No data available for feature generation: {location}")
                return None
            
            # Generate features
            features = self.feature_engineer.generate_all_features(data)
            
            logger.info(f"Generated {features.shape[1]} features for {len(features)} samples")
            return features
            
        except Exception as e:
            logger.error(f"Feature generation failed: {e}")
            return None
    
    async def create_forecast(
        self,
        location: str,
        model_type: str = 'ensemble',
        target_variable: str = 'temperature',
        forecast_horizon: int = 24,
        training_days: int = 30
    ) -> Dict[str, Any]:
        """Create weather forecast using specified model."""
        if not PANDAS_AVAILABLE:
            logger.error("Forecasting not available without pandas")
            return {'error': 'Forecasting components not available'}
        
        try:
            # Check if model is available
            if model_type not in self.forecasters:
                available_models = list(self.forecasters.keys())
                return {
                    'error': f'Model {model_type} not available',
                    'available_models': available_models
                }
            
            # Get training data
            end_time = datetime.utcnow()
            start_time = end_time - timedelta(days=training_days)
            
            data = await self.get_weather_data(location, start_time, end_time)
            
            if data is None or data.empty:
                return {'error': 'No training data available'}
            
            if target_variable not in data.columns:
                return {
                    'error': f'Target variable {target_variable} not found',
                    'available_variables': list(data.columns)
                }
            
            # Train model
            model = self.forecasters[model_type]
            model.fit(data, target_variable)
            
            # Generate forecast
            if model_type == 'lstm' and hasattr(model, 'sequence_length'):
                # LSTM needs sequence data
                last_sequence = data[target_variable].tail(model.sequence_length).values
                forecast = model.predict(forecast_horizon, last_sequence)
            else:
                forecast = model.predict(forecast_horizon)
            
            # Get forecast with intervals if available
            if hasattr(model, 'forecast_with_intervals'):
                try:
                    if model_type == 'lstm':
                        forecast_with_intervals = model.forecast_with_intervals(
                            forecast_horizon, last_sequence=last_sequence
                        )
                    else:
                        forecast_with_intervals = model.forecast_with_intervals(forecast_horizon)
                except:
                    forecast_with_intervals = None
            else:
                forecast_with_intervals = None
            
            # Prepare results
            result = {
                'location': location,
                'model_type': model_type,
                'target_variable': target_variable,
                'forecast_horizon': forecast_horizon,
                'forecast': forecast.to_dict('records') if hasattr(forecast, 'to_dict') else forecast,
                'training_period': {
                    'start': start_time.isoformat(),
                    'end': end_time.isoformat(),
                    'days': training_days
                },
                'forecast_timestamp': datetime.utcnow().isoformat()
            }
            
            if forecast_with_intervals is not None:
                result['forecast_with_intervals'] = forecast_with_intervals.to_dict('records')
            
            # Add model metrics if available
            if hasattr(model, 'training_metrics'):
                result['training_metrics'] = model.training_metrics
            
            logger.info(f"Generated forecast for {location} using {model_type}")
            return result
            
        except Exception as e:
            logger.error(f"Forecast generation failed: {e}")
            return {'error': f'Forecast failed: {str(e)}'}
    
    async def evaluate_models(
        self,
        location: str,
        target_variable: str = 'temperature',
        training_days: int = 30
    ) -> Dict[str, Any]:
        """Evaluate and compare forecasting models."""
        if not PANDAS_AVAILABLE or not self.model_evaluator:
            logger.error("Model evaluation not available")
            return {'error': 'Model evaluation components not available'}
        
        try:
            # Get data
            end_time = datetime.utcnow()
            start_time = end_time - timedelta(days=training_days)
            
            data = await self.get_weather_data(location, start_time, end_time)
            
            if data is None or data.empty:
                return {'error': 'No data available for evaluation'}
            
            if target_variable not in data.columns:
                return {
                    'error': f'Target variable {target_variable} not found',
                    'available_variables': list(data.columns)
                }
            
            # Compare models
            comparison_results = self.model_evaluator.compare_models(
                self.forecasters, data, target_variable
            )
            
            result = {
                'location': location,
                'target_variable': target_variable,
                'evaluation_period': {
                    'start': start_time.isoformat(),
                    'end': end_time.isoformat(),
                    'days': training_days
                },
                'model_comparison': comparison_results.to_dict('records') if hasattr(comparison_results, 'to_dict') else str(comparison_results),
                'evaluation_timestamp': datetime.utcnow().isoformat()
            }
            
            logger.info(f"Completed model evaluation for {location}")
            return result
            
        except Exception as e:
            logger.error(f"Model evaluation failed: {e}")
            return {'error': f'Evaluation failed: {str(e)}'}
    
    async def save_analysis_results(
        self,
        analysis_type: str,
        location: str,
        results: Dict[str, Any]
    ) -> bool:
        """Save analysis results to PostgreSQL."""
        try:
            if not self.postgresql_client:
                logger.error("PostgreSQL client not available")
                return False
            
            # Prepare data for storage
            analysis_data = {
                'analysis_type': analysis_type,
                'location': location,
                'results': json.dumps(results, default=str),
                'created_at': datetime.utcnow()
            }
            
            # Insert into database
            query = """
                INSERT INTO weather_analysis 
                (analysis_type, location, results, created_at)
                VALUES (%(analysis_type)s, %(location)s, %(results)s, %(created_at)s)
            """
            
            await self.postgresql_client.execute(query, analysis_data)
            
            logger.info(f"Saved {analysis_type} results for {location}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save analysis results: {e}")
            return False
    
    async def get_analysis_history(
        self,
        location: str,
        analysis_type: str = None,
        days_back: int = 7
    ) -> List[Dict]:
        """Retrieve historical analysis results."""
        try:
            if not self.postgresql_client:
                logger.error("PostgreSQL client not available")
                return []
            
            # Build query
            where_conditions = ["location = %(location)s"]
            params = {
                'location': location,
                'start_time': datetime.utcnow() - timedelta(days=days_back)
            }
            
            if analysis_type:
                where_conditions.append("analysis_type = %(analysis_type)s")
                params['analysis_type'] = analysis_type
            
            where_clause = " AND ".join(where_conditions)
            
            query = f"""
                SELECT analysis_type, location, results, created_at
                FROM weather_analysis 
                WHERE {where_clause} AND created_at >= %(start_time)s
                ORDER BY created_at DESC
            """
            
            results = await self.postgresql_client.fetch_all(query, params)
            
            # Parse JSON results
            for result in results:
                try:
                    result['results'] = json.loads(result['results'])
                except:
                    pass
            
            logger.info(f"Retrieved {len(results)} analysis records for {location}")
            return results
            
        except Exception as e:
            logger.error(f"Failed to retrieve analysis history: {e}")
            return []
    
    async def cleanup_old_cache(self, max_age_hours: int = 24):
        """Clean up old cached results."""
        cutoff_time = datetime.utcnow() - timedelta(hours=max_age_hours)
        
        keys_to_remove = []
        for key, (timestamp, _) in self.analysis_cache.items():
            if timestamp < cutoff_time:
                keys_to_remove.append(key)
        
        for key in keys_to_remove:
            del self.analysis_cache[key]
        
        if keys_to_remove:
            logger.info(f"Cleaned up {len(keys_to_remove)} old cache entries")
    
    async def close(self):
        """Close database connections and cleanup."""
        try:
            if self.influxdb_client:
                await self.influxdb_client.close()
            
            if self.postgresql_client:
                await self.postgresql_client.close()
            
            # Clear cache
            self.analysis_cache.clear()
            
            logger.info("Analytics orchestrator closed successfully")
            
        except Exception as e:
            logger.error(f"Error closing analytics orchestrator: {e}")


# Global orchestrator instance
_orchestrator = None


async def get_analytics_orchestrator() -> WeatherAnalyticsOrchestrator:
    """Get or create the global analytics orchestrator."""
    global _orchestrator
    
    if _orchestrator is None:
        _orchestrator = WeatherAnalyticsOrchestrator()
        await _orchestrator.initialize()
    
    return _orchestrator


async def shutdown_analytics():
    """Shutdown the global analytics orchestrator."""
    global _orchestrator
    
    if _orchestrator:
        await _orchestrator.close()
        _orchestrator = None
