"""
Time-Series Modeling for Weather Forecasting
Implements various forecasting models including Prophet, ARIMA, and LSTM.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union, Any
from datetime import datetime, timedelta
import logging
from dataclasses import dataclass
from enum import Enum
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class ModelType(str, Enum):
    """Types of forecasting models."""
    PROPHET = "prophet"
    ARIMA = "arima"
    LSTM = "lstm"
    LINEAR_REGRESSION = "linear_regression"
    RANDOM_FOREST = "random_forest"
    XGBOOST = "xgboost"
    ENSEMBLE = "ensemble"


@dataclass
class ForecastConfig:
    """Configuration for forecasting models."""
    horizon: int = 24  # Forecast horizon in hours
    train_size: float = 0.8  # Fraction of data for training
    validation_size: float = 0.1  # Fraction for validation
    cv_folds: int = 3  # Cross-validation folds
    
    # Prophet specific
    prophet_seasonality_mode: str = "multiplicative"
    prophet_changepoint_prior_scale: float = 0.05
    prophet_seasonality_prior_scale: float = 10.0
    
    # ARIMA specific
    arima_max_p: int = 5
    arima_max_d: int = 2
    arima_max_q: int = 5
    arima_seasonal: bool = True
    arima_seasonal_periods: int = 24
    
    # LSTM specific
    lstm_sequence_length: int = 24
    lstm_hidden_units: int = 50
    lstm_dropout: float = 0.2
    lstm_epochs: int = 50
    lstm_batch_size: int = 32
    
    # Ensemble specific
    ensemble_weights: Dict[str, float] = None
    
    def __post_init__(self):
        if self.ensemble_weights is None:
            self.ensemble_weights = {
                "prophet": 0.4,
                "arima": 0.3,
                "lstm": 0.3
            }


class BaseForecaster:
    """Base class for all forecasting models."""
    
    def __init__(self, config: ForecastConfig = None):
        """Initialize the forecaster."""
        self.config = config or ForecastConfig()
        self.model = None
        self.is_fitted = False
        self.training_metrics = {}
        self.feature_importance = {}
        
    def fit(self, train_data: pd.DataFrame, target_col: str = "temperature") -> None:
        """Fit the model to training data."""
        raise NotImplementedError("Subclasses must implement fit method")
    
    def predict(self, horizon: int = None) -> pd.DataFrame:
        """Generate forecasts."""
        raise NotImplementedError("Subclasses must implement predict method")
    
    def forecast_with_intervals(self, horizon: int = None, confidence: float = 0.95) -> pd.DataFrame:
        """Generate forecasts with prediction intervals."""
        raise NotImplementedError("Subclasses must implement forecast_with_intervals method")


class ProphetForecaster(BaseForecaster):
    """Facebook Prophet forecasting model."""
    
    def __init__(self, config: ForecastConfig = None):
        """Initialize Prophet forecaster."""
        super().__init__(config)
        self.model_type = ModelType.PROPHET
        
    def fit(self, train_data: pd.DataFrame, target_col: str = "temperature") -> None:
        """Fit Prophet model."""
        try:
            from prophet import Prophet
            
            # Prepare data for Prophet (requires 'ds' and 'y' columns)
            prophet_data = pd.DataFrame({
                'ds': train_data.index if isinstance(train_data.index, pd.DatetimeIndex) else train_data['timestamp'],
                'y': train_data[target_col]
            })
            
            # Initialize Prophet model
            self.model = Prophet(
                seasonality_mode=self.config.prophet_seasonality_mode,
                changepoint_prior_scale=self.config.prophet_changepoint_prior_scale,
                seasonality_prior_scale=self.config.prophet_seasonality_prior_scale,
                daily_seasonality=True,
                weekly_seasonality=True,
                yearly_seasonality=True
            )
            
            # Add custom seasonalities if needed
            self.model.add_seasonality(name='hourly', period=1, fourier_order=3)
            
            # Fit the model
            self.model.fit(prophet_data)
            self.is_fitted = True
            
            logger.info("Prophet model fitted successfully")
            
        except ImportError:
            logger.error("Prophet library not available. Install with: pip install prophet")
            raise
        except Exception as e:
            logger.error(f"Error fitting Prophet model: {e}")
            raise
    
    def predict(self, horizon: int = None) -> pd.DataFrame:
        """Generate Prophet forecasts."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        horizon = horizon or self.config.horizon
        
        # Create future dataframe
        future = self.model.make_future_dataframe(periods=horizon, freq='H')
        
        # Generate forecast
        forecast = self.model.predict(future)
        
        # Return only the forecast period
        forecast_period = forecast.tail(horizon).copy()
        forecast_period = forecast_period.rename(columns={'yhat': 'forecast'})
        
        return forecast_period[['ds', 'forecast']]
    
    def forecast_with_intervals(self, horizon: int = None, confidence: float = 0.95) -> pd.DataFrame:
        """Generate Prophet forecasts with prediction intervals."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        horizon = horizon or self.config.horizon
        
        # Create future dataframe
        future = self.model.make_future_dataframe(periods=horizon, freq='H')
        
        # Generate forecast with intervals
        forecast = self.model.predict(future)
        
        # Return only the forecast period
        forecast_period = forecast.tail(horizon).copy()
        
        result = pd.DataFrame({
            'timestamp': forecast_period['ds'],
            'forecast': forecast_period['yhat'],
            'lower_bound': forecast_period['yhat_lower'],
            'upper_bound': forecast_period['yhat_upper']
        })
        
        return result


class ARIMAForecaster(BaseForecaster):
    """ARIMA/SARIMA forecasting model."""
    
    def __init__(self, config: ForecastConfig = None):
        """Initialize ARIMA forecaster."""
        super().__init__(config)
        self.model_type = ModelType.ARIMA
        self.order = None
        self.seasonal_order = None
        
    def _find_best_order(self, series: pd.Series) -> Tuple[Tuple, Tuple]:
        """Find best ARIMA order using auto_arima."""
        try:
            from pmdarima import auto_arima
            
            # Use auto_arima to find best parameters
            auto_model = auto_arima(
                series.dropna(),
                max_p=self.config.arima_max_p,
                max_d=self.config.arima_max_d,
                max_q=self.config.arima_max_q,
                seasonal=self.config.arima_seasonal,
                m=self.config.arima_seasonal_periods if self.config.arima_seasonal else 1,
                stepwise=True,
                suppress_warnings=True,
                error_action='ignore'
            )
            
            return auto_model.order, auto_model.seasonal_order
            
        except ImportError:
            logger.warning("pmdarima not available, using default ARIMA order")
            return (1, 1, 1), (1, 1, 1, 24) if self.config.arima_seasonal else None
        except Exception as e:
            logger.warning(f"Auto ARIMA failed: {e}, using default order")
            return (1, 1, 1), (1, 1, 1, 24) if self.config.arima_seasonal else None
    
    def fit(self, train_data: pd.DataFrame, target_col: str = "temperature") -> None:
        """Fit ARIMA model."""
        try:
            from statsmodels.tsa.arima.model import ARIMA
            from statsmodels.tsa.statespace.sarimax import SARIMAX
            
            series = train_data[target_col].dropna()
            
            # Find best order
            self.order, self.seasonal_order = self._find_best_order(series)
            
            # Choose model type based on seasonality
            if self.config.arima_seasonal and self.seasonal_order:
                self.model = SARIMAX(
                    series,
                    order=self.order,
                    seasonal_order=self.seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False
                )
            else:
                self.model = ARIMA(series, order=self.order)
            
            # Fit the model
            self.fitted_model = self.model.fit()
            self.is_fitted = True
            
            # Store training metrics
            self.training_metrics = {
                'aic': self.fitted_model.aic,
                'bic': self.fitted_model.bic,
                'log_likelihood': self.fitted_model.llf
            }
            
            logger.info(f"ARIMA model fitted with order {self.order}")
            
        except ImportError:
            logger.error("statsmodels library not available")
            raise
        except Exception as e:
            logger.error(f"Error fitting ARIMA model: {e}")
            raise
    
    def predict(self, horizon: int = None) -> pd.DataFrame:
        """Generate ARIMA forecasts."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        horizon = horizon or self.config.horizon
        
        # Generate forecast
        forecast = self.fitted_model.forecast(steps=horizon)
        
        # Create timestamp index
        last_timestamp = self.fitted_model.data.orig_endog.index[-1] if hasattr(self.fitted_model.data.orig_endog, 'index') else None
        if last_timestamp and isinstance(last_timestamp, pd.Timestamp):
            timestamps = pd.date_range(start=last_timestamp + pd.Timedelta(hours=1), periods=horizon, freq='H')
        else:
            timestamps = range(1, horizon + 1)
        
        result = pd.DataFrame({
            'timestamp': timestamps,
            'forecast': forecast
        })
        
        return result
    
    def forecast_with_intervals(self, horizon: int = None, confidence: float = 0.95) -> pd.DataFrame:
        """Generate ARIMA forecasts with prediction intervals."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        horizon = horizon or self.config.horizon
        alpha = 1 - confidence
        
        # Generate forecast with confidence intervals
        forecast_result = self.fitted_model.get_forecast(steps=horizon, alpha=alpha)
        forecast = forecast_result.predicted_mean
        conf_int = forecast_result.conf_int()
        
        # Create timestamp index
        last_timestamp = self.fitted_model.data.orig_endog.index[-1] if hasattr(self.fitted_model.data.orig_endog, 'index') else None
        if last_timestamp and isinstance(last_timestamp, pd.Timestamp):
            timestamps = pd.date_range(start=last_timestamp + pd.Timedelta(hours=1), periods=horizon, freq='H')
        else:
            timestamps = range(1, horizon + 1)
        
        result = pd.DataFrame({
            'timestamp': timestamps,
            'forecast': forecast,
            'lower_bound': conf_int.iloc[:, 0],
            'upper_bound': conf_int.iloc[:, 1]
        })
        
        return result


class LSTMForecaster(BaseForecaster):
    """LSTM Neural Network forecasting model."""
    
    def __init__(self, config: ForecastConfig = None):
        """Initialize LSTM forecaster."""
        super().__init__(config)
        self.model_type = ModelType.LSTM
        self.scaler = None
        self.sequence_length = config.lstm_sequence_length if config else 24
        
    def _prepare_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare sequences for LSTM training."""
        sequences = []
        targets = []
        
        for i in range(len(data) - self.sequence_length):
            seq = data[i:i + self.sequence_length]
            target = data[i + self.sequence_length]
            sequences.append(seq)
            targets.append(target)
        
        return np.array(sequences), np.array(targets)
    
    def fit(self, train_data: pd.DataFrame, target_col: str = "temperature") -> None:
        """Fit LSTM model."""
        try:
            import tensorflow as tf
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import LSTM, Dense, Dropout
            from sklearn.preprocessing import MinMaxScaler
            
            # Prepare data
            series = train_data[target_col].dropna().values.reshape(-1, 1)
            
            # Scale data
            self.scaler = MinMaxScaler()
            scaled_data = self.scaler.fit_transform(series)
            
            # Create sequences
            X, y = self._prepare_sequences(scaled_data.flatten())
            
            if len(X) == 0:
                raise ValueError("Not enough data to create sequences")
            
            # Reshape for LSTM [samples, time steps, features]
            X = X.reshape((X.shape[0], X.shape[1], 1))
            
            # Build LSTM model
            self.model = Sequential([
                LSTM(self.config.lstm_hidden_units, return_sequences=True, input_shape=(self.sequence_length, 1)),
                Dropout(self.config.lstm_dropout),
                LSTM(self.config.lstm_hidden_units, return_sequences=False),
                Dropout(self.config.lstm_dropout),
                Dense(25),
                Dense(1)
            ])
            
            self.model.compile(optimizer='adam', loss='mse', metrics=['mae'])
            
            # Train model
            history = self.model.fit(
                X, y,
                epochs=self.config.lstm_epochs,
                batch_size=self.config.lstm_batch_size,
                validation_split=0.2,
                verbose=0
            )
            
            self.is_fitted = True
            
            # Store training metrics
            self.training_metrics = {
                'final_loss': history.history['loss'][-1],
                'final_val_loss': history.history['val_loss'][-1],
                'final_mae': history.history['mae'][-1],
                'final_val_mae': history.history['val_mae'][-1]
            }
            
            logger.info("LSTM model fitted successfully")
            
        except ImportError:
            logger.error("TensorFlow not available. Install with: pip install tensorflow")
            raise
        except Exception as e:
            logger.error(f"Error fitting LSTM model: {e}")
            raise
    
    def predict(self, horizon: int = None, last_sequence: np.ndarray = None) -> pd.DataFrame:
        """Generate LSTM forecasts."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        horizon = horizon or self.config.horizon
        
        if last_sequence is None:
            raise ValueError("Need last sequence data for LSTM prediction")
        
        # Scale the input sequence
        last_sequence_scaled = self.scaler.transform(last_sequence.reshape(-1, 1))
        
        # Generate predictions
        predictions = []
        current_sequence = last_sequence_scaled[-self.sequence_length:].flatten()
        
        for _ in range(horizon):
            # Reshape for prediction
            input_seq = current_sequence.reshape((1, self.sequence_length, 1))
            
            # Predict next value
            next_pred = self.model.predict(input_seq, verbose=0)[0, 0]
            predictions.append(next_pred)
            
            # Update sequence for next prediction
            current_sequence = np.append(current_sequence[1:], next_pred)
        
        # Inverse transform predictions
        predictions = np.array(predictions).reshape(-1, 1)
        predictions = self.scaler.inverse_transform(predictions)
        
        # Create timestamps
        timestamps = pd.date_range(start=pd.Timestamp.now(), periods=horizon, freq='H')
        
        result = pd.DataFrame({
            'timestamp': timestamps,
            'forecast': predictions.flatten()
        })
        
        return result


class EnsembleForecaster(BaseForecaster):
    """Ensemble forecasting combining multiple models."""
    
    def __init__(self, config: ForecastConfig = None):
        """Initialize ensemble forecaster."""
        super().__init__(config)
        self.model_type = ModelType.ENSEMBLE
        self.models = {}
        self.weights = self.config.ensemble_weights
        
    def add_model(self, model: BaseForecaster, weight: float = None) -> None:
        """Add a model to the ensemble."""
        model_name = model.model_type.value
        self.models[model_name] = model
        
        if weight is not None:
            self.weights[model_name] = weight
    
    def fit(self, train_data: pd.DataFrame, target_col: str = "temperature") -> None:
        """Fit all models in the ensemble."""
        if not self.models:
            # Initialize default models
            self._initialize_default_models()
        
        fitted_models = {}
        
        for name, model in self.models.items():
            try:
                logger.info(f"Fitting {name} model")
                model.fit(train_data, target_col)
                fitted_models[name] = model
                
            except Exception as e:
                logger.warning(f"Failed to fit {name} model: {e}")
                continue
        
        self.models = fitted_models
        self.is_fitted = len(self.models) > 0
        
        # Normalize weights for available models
        available_weights = {name: weight for name, weight in self.weights.items() if name in self.models}
        total_weight = sum(available_weights.values())
        
        if total_weight > 0:
            self.weights = {name: weight / total_weight for name, weight in available_weights.items()}
        
        logger.info(f"Ensemble fitted with {len(self.models)} models")
    
    def _initialize_default_models(self) -> None:
        """Initialize default models for ensemble."""
        default_models = [
            ProphetForecaster(self.config),
            ARIMAForecaster(self.config)
        ]
        
        # Only add LSTM if TensorFlow is available
        try:
            import tensorflow
            default_models.append(LSTMForecaster(self.config))
        except ImportError:
            pass
        
        for model in default_models:
            self.models[model.model_type.value] = model
    
    def predict(self, horizon: int = None, **kwargs) -> pd.DataFrame:
        """Generate ensemble forecasts."""
        if not self.is_fitted:
            raise ValueError("Ensemble must be fitted before prediction")
        
        horizon = horizon or self.config.horizon
        predictions = {}
        
        # Get predictions from each model
        for name, model in self.models.items():
            try:
                if name == "lstm" and "last_sequence" in kwargs:
                    pred = model.predict(horizon, kwargs["last_sequence"])
                else:
                    pred = model.predict(horizon)
                predictions[name] = pred['forecast'].values
                
            except Exception as e:
                logger.warning(f"Failed to get prediction from {name}: {e}")
                continue
        
        if not predictions:
            raise ValueError("No models produced predictions")
        
        # Weighted average of predictions
        ensemble_forecast = np.zeros(horizon)
        total_weight = 0
        
        for name, pred in predictions.items():
            weight = self.weights.get(name, 1.0 / len(predictions))
            ensemble_forecast += weight * pred
            total_weight += weight
        
        if total_weight > 0:
            ensemble_forecast /= total_weight
        
        # Create result DataFrame
        timestamps = pd.date_range(start=pd.Timestamp.now(), periods=horizon, freq='H')
        
        result = pd.DataFrame({
            'timestamp': timestamps,
            'forecast': ensemble_forecast
        })
        
        # Add individual model predictions
        for name, pred in predictions.items():
            result[f'{name}_forecast'] = pred
        
        return result
    
    def forecast_with_intervals(self, horizon: int = None, confidence: float = 0.95, **kwargs) -> pd.DataFrame:
        """Generate ensemble forecasts with uncertainty intervals."""
        if not self.is_fitted:
            raise ValueError("Ensemble must be fitted before prediction")
        
        horizon = horizon or self.config.horizon
        all_predictions = []
        
        # Get predictions with intervals from each model
        for name, model in self.models.items():
            try:
                if hasattr(model, 'forecast_with_intervals'):
                    if name == "lstm" and "last_sequence" in kwargs:
                        # LSTM doesn't have built-in intervals, use multiple predictions
                        predictions = []
                        for _ in range(10):  # Monte Carlo approach
                            pred = model.predict(horizon, kwargs["last_sequence"])
                            predictions.append(pred['forecast'].values)
                        
                        forecast_mean = np.mean(predictions, axis=0)
                        forecast_std = np.std(predictions, axis=0)
                        alpha = 1 - confidence
                        z_score = 1.96  # 95% confidence
                        
                        pred_df = pd.DataFrame({
                            'forecast': forecast_mean,
                            'lower_bound': forecast_mean - z_score * forecast_std,
                            'upper_bound': forecast_mean + z_score * forecast_std
                        })
                    else:
                        pred_df = model.forecast_with_intervals(horizon, confidence)
                    
                    all_predictions.append(pred_df[['forecast', 'lower_bound', 'upper_bound']].values)
                
            except Exception as e:
                logger.warning(f"Failed to get interval prediction from {name}: {e}")
                continue
        
        if not all_predictions:
            # Fallback to simple prediction
            simple_pred = self.predict(horizon, **kwargs)
            return simple_pred
        
        # Combine predictions
        predictions_array = np.array(all_predictions)
        
        # Weighted average
        weights_array = np.array([self.weights.get(name, 1.0) for name in self.models.keys()])
        weights_array = weights_array / weights_array.sum()
        
        ensemble_mean = np.average(predictions_array[:, :, 0], axis=0, weights=weights_array)
        ensemble_lower = np.average(predictions_array[:, :, 1], axis=0, weights=weights_array)
        ensemble_upper = np.average(predictions_array[:, :, 2], axis=0, weights=weights_array)
        
        # Create result DataFrame
        timestamps = pd.date_range(start=pd.Timestamp.now(), periods=horizon, freq='H')
        
        result = pd.DataFrame({
            'timestamp': timestamps,
            'forecast': ensemble_mean,
            'lower_bound': ensemble_lower,
            'upper_bound': ensemble_upper
        })
        
        return result


class ModelEvaluator:
    """Evaluate and compare forecasting models."""
    
    def __init__(self):
        """Initialize evaluator."""
        self.metrics = {}
        
    def calculate_metrics(
        self, 
        actual: np.ndarray, 
        predicted: np.ndarray,
        metric_names: List[str] = None
    ) -> Dict[str, float]:
        """Calculate forecasting accuracy metrics."""
        if metric_names is None:
            metric_names = ['mae', 'rmse', 'mape', 'smape', 'mase']
        
        metrics = {}
        
        # Mean Absolute Error
        if 'mae' in metric_names:
            metrics['mae'] = np.mean(np.abs(actual - predicted))
        
        # Root Mean Square Error
        if 'rmse' in metric_names:
            metrics['rmse'] = np.sqrt(np.mean((actual - predicted) ** 2))
        
        # Mean Absolute Percentage Error
        if 'mape' in metric_names:
            non_zero_actual = actual[actual != 0]
            non_zero_predicted = predicted[actual != 0]
            if len(non_zero_actual) > 0:
                metrics['mape'] = np.mean(np.abs((non_zero_actual - non_zero_predicted) / non_zero_actual)) * 100
            else:
                metrics['mape'] = np.inf
        
        # Symmetric Mean Absolute Percentage Error
        if 'smape' in metric_names:
            denominator = (np.abs(actual) + np.abs(predicted)) / 2
            metrics['smape'] = np.mean(np.abs(actual - predicted) / denominator) * 100
        
        # Mean Absolute Scaled Error (requires seasonal naive forecast)
        if 'mase' in metric_names:
            try:
                seasonal_period = 24  # Assume hourly data with daily seasonality
                if len(actual) > seasonal_period:
                    naive_forecast = actual[:-seasonal_period]
                    naive_actual = actual[seasonal_period:]
                    mae_naive = np.mean(np.abs(naive_actual - naive_forecast))
                    
                    if mae_naive != 0:
                        metrics['mase'] = metrics['mae'] / mae_naive
                    else:
                        metrics['mase'] = np.inf
                else:
                    metrics['mase'] = np.inf
            except:
                metrics['mase'] = np.inf
        
        return metrics
    
    def cross_validate_model(
        self,
        model: BaseForecaster,
        data: pd.DataFrame,
        target_col: str = "temperature",
        cv_folds: int = 3,
        horizon: int = 24
    ) -> Dict:
        """Perform time-series cross-validation."""
        n_samples = len(data)
        fold_size = n_samples // cv_folds
        
        fold_metrics = []
        
        for fold in range(cv_folds):
            try:
                # Split data
                train_end = (fold + 1) * fold_size
                test_start = train_end
                test_end = min(test_start + horizon, n_samples)
                
                if test_end <= test_start:
                    continue
                
                train_data = data.iloc[:train_end]
                test_data = data.iloc[test_start:test_end]
                
                # Fit and predict
                model.fit(train_data, target_col)
                
                if model.model_type == ModelType.LSTM:
                    last_sequence = train_data[target_col].tail(model.sequence_length).values
                    predictions = model.predict(len(test_data), last_sequence)
                else:
                    predictions = model.predict(len(test_data))
                
                # Calculate metrics
                actual = test_data[target_col].values
                predicted = predictions['forecast'].values[:len(actual)]
                
                fold_metric = self.calculate_metrics(actual, predicted)
                fold_metrics.append(fold_metric)
                
            except Exception as e:
                logger.warning(f"Cross-validation fold {fold} failed: {e}")
                continue
        
        # Aggregate metrics across folds
        if fold_metrics:
            aggregated_metrics = {}
            for metric_name in fold_metrics[0].keys():
                values = [fm[metric_name] for fm in fold_metrics if not np.isinf(fm[metric_name])]
                if values:
                    aggregated_metrics[metric_name] = {
                        'mean': np.mean(values),
                        'std': np.std(values),
                        'min': np.min(values),
                        'max': np.max(values)
                    }
            
            return {
                'aggregated_metrics': aggregated_metrics,
                'fold_metrics': fold_metrics,
                'successful_folds': len(fold_metrics)
            }
        else:
            return {'error': 'All cross-validation folds failed'}
    
    def compare_models(
        self,
        models: Dict[str, BaseForecaster],
        data: pd.DataFrame,
        target_col: str = "temperature"
    ) -> pd.DataFrame:
        """Compare multiple models using cross-validation."""
        comparison_results = {}
        
        for name, model in models.items():
            logger.info(f"Evaluating {name} model")
            try:
                cv_results = self.cross_validate_model(model, data, target_col)
                if 'aggregated_metrics' in cv_results:
                    comparison_results[name] = cv_results['aggregated_metrics']
            except Exception as e:
                logger.error(f"Failed to evaluate {name} model: {e}")
                continue
        
        # Convert to DataFrame for easy comparison
        if comparison_results:
            rows = []
            for model_name, metrics in comparison_results.items():
                row = {'model': model_name}
                for metric_name, metric_stats in metrics.items():
                    row[f'{metric_name}_mean'] = metric_stats['mean']
                    row[f'{metric_name}_std'] = metric_stats['std']
                rows.append(row)
            
            return pd.DataFrame(rows)
        else:
            return pd.DataFrame()


def create_forecasting_pipeline(
    model_type: ModelType = ModelType.ENSEMBLE,
    config: ForecastConfig = None
) -> BaseForecaster:
    """Create a forecasting pipeline with the specified model."""
    config = config or ForecastConfig()
    
    model_classes = {
        ModelType.PROPHET: ProphetForecaster,
        ModelType.ARIMA: ARIMAForecaster,
        ModelType.LSTM: LSTMForecaster,
        ModelType.ENSEMBLE: EnsembleForecaster
    }
    
    if model_type in model_classes:
        return model_classes[model_type](config)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")


def create_model_evaluator() -> ModelEvaluator:
    """Create a model evaluator."""
    return ModelEvaluator()
