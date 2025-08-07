"""
Advanced Forecasting Models
Implementation of sophisticated ML models for weather forecasting.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple, Union
import logging
from datetime import datetime, timedelta
from enum import Enum
import pickle
import warnings
warnings.filterwarnings('ignore')

# Core ML libraries
try:
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.linear_model import Ridge, Lasso, ElasticNet
    from sklearn.svm import SVR
    from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
    from sklearn.preprocessing import StandardScaler, MinMaxScaler
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# Advanced models (optional)
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False

logger = logging.getLogger(__name__)

class ModelType(Enum):
    """Available advanced model types."""
    LSTM = "lstm"
    PROPHET = "prophet"
    XGBOOST = "xgboost"
    RANDOM_FOREST = "random_forest"
    GRADIENT_BOOST = "gradient_boost"
    RIDGE = "ridge"
    LASSO = "lasso"
    ELASTIC_NET = "elastic_net"
    SVR = "svr"

class ModelConfig:
    """Configuration for advanced models."""
    
    def __init__(
        self,
        model_type: ModelType,
        hyperparameters: Optional[Dict[str, Any]] = None,
        sequence_length: int = 24,  # For LSTM
        train_test_split: float = 0.8,
        validation_split: float = 0.2,
        random_state: int = 42
    ):
        self.model_type = model_type
        self.hyperparameters = hyperparameters or {}
        self.sequence_length = sequence_length
        self.train_test_split = train_test_split
        self.validation_split = validation_split
        self.random_state = random_state

class AdvancedForecaster:
    """Advanced forecasting model wrapper."""
    
    def __init__(self, config: ModelConfig):
        """Initialize the forecaster."""
        self.config = config
        self.model = None
        self.scaler = None
        self.feature_columns = None
        self.target_column = None
        self.is_fitted = False
        self.training_history = {}
        
        logger.info(f"Initialized {config.model_type.value} forecaster")
    
    def _create_model(self) -> Any:
        """Create the specified model."""
        model_type = self.config.model_type
        params = self.config.hyperparameters
        
        if model_type == ModelType.LSTM:
            if not TENSORFLOW_AVAILABLE:
                raise ImportError("TensorFlow required for LSTM models")
            return self._create_lstm_model(**params)
        
        elif model_type == ModelType.PROPHET:
            if not PROPHET_AVAILABLE:
                raise ImportError("Prophet required for Prophet models")
            return Prophet(**params)
        
        elif model_type == ModelType.XGBOOST:
            if not XGBOOST_AVAILABLE:
                raise ImportError("XGBoost required for XGBoost models")
            return xgb.XGBRegressor(
                random_state=self.config.random_state,
                **params
            )
        
        elif model_type == ModelType.RANDOM_FOREST:
            return RandomForestRegressor(
                random_state=self.config.random_state,
                **params
            )
        
        elif model_type == ModelType.GRADIENT_BOOST:
            return GradientBoostingRegressor(
                random_state=self.config.random_state,
                **params
            )
        
        elif model_type == ModelType.RIDGE:
            return Ridge(**params)
        
        elif model_type == ModelType.LASSO:
            return Lasso(**params)
        
        elif model_type == ModelType.ELASTIC_NET:
            return ElasticNet(random_state=self.config.random_state, **params)
        
        elif model_type == ModelType.SVR:
            return SVR(**params)
        
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
    
    def _create_lstm_model(
        self,
        units: int = 50,
        layers: int = 2,
        dropout: float = 0.2,
        learning_rate: float = 0.001,
        **kwargs
    ) -> tf.keras.Model:
        """Create LSTM model architecture."""
        
        model = Sequential()
        
        # First LSTM layer
        model.add(LSTM(
            units,
            return_sequences=True if layers > 1 else False,
            input_shape=(self.config.sequence_length, 1)
        ))
        model.add(Dropout(dropout))
        
        # Additional LSTM layers
        for i in range(1, layers):
            return_seq = i < layers - 1
            model.add(LSTM(units, return_sequences=return_seq))
            model.add(Dropout(dropout))
        
        # Output layer
        model.add(Dense(1))
        
        # Compile model
        optimizer = Adam(learning_rate=learning_rate)
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        
        return model
    
    def _prepare_data_for_lstm(
        self, 
        data: pd.DataFrame, 
        target_column: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare data for LSTM training."""
        
        # Extract target series
        series = data[target_column].values
        
        # Create sequences
        X, y = [], []
        seq_len = self.config.sequence_length
        
        for i in range(seq_len, len(series)):
            X.append(series[i-seq_len:i])
            y.append(series[i])
        
        X = np.array(X)
        y = np.array(y)
        
        # Reshape for LSTM (samples, time steps, features)
        X = X.reshape((X.shape[0], X.shape[1], 1))
        
        return X, y
    
    def _prepare_data_for_prophet(
        self,
        data: pd.DataFrame,
        target_column: str
    ) -> pd.DataFrame:
        """Prepare data for Prophet training."""
        
        prophet_data = pd.DataFrame({
            'ds': data.index if isinstance(data.index, pd.DatetimeIndex) else data['timestamp'],
            'y': data[target_column]
        })
        
        return prophet_data
    
    def _prepare_data_for_sklearn(
        self,
        data: pd.DataFrame,
        target_column: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare data for sklearn models."""
        
        # Use all numeric columns except target as features
        feature_cols = [col for col in data.select_dtypes(include=[np.number]).columns 
                       if col != target_column]
        
        X = data[feature_cols].values
        y = data[target_column].values
        
        self.feature_columns = feature_cols
        
        return X, y
    
    def fit(
        self, 
        data: pd.DataFrame, 
        target_column: str,
        validation_data: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """Train the model."""
        
        self.target_column = target_column
        self.model = self._create_model()
        
        if self.config.model_type == ModelType.LSTM:
            return self._fit_lstm(data, target_column, validation_data)
        
        elif self.config.model_type == ModelType.PROPHET:
            return self._fit_prophet(data, target_column)
        
        else:
            return self._fit_sklearn(data, target_column, validation_data)
    
    def _fit_lstm(
        self,
        data: pd.DataFrame,
        target_column: str,
        validation_data: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """Train LSTM model."""
        
        # Prepare data
        X, y = self._prepare_data_for_lstm(data, target_column)
        
        # Scale data
        self.scaler = MinMaxScaler()
        X_scaled = self.scaler.fit_transform(X.reshape(-1, 1)).reshape(X.shape)
        y_scaled = self.scaler.transform(y.reshape(-1, 1)).flatten()
        
        # Split data
        split_idx = int(len(X_scaled) * self.config.train_test_split)
        X_train, X_test = X_scaled[:split_idx], X_scaled[split_idx:]
        y_train, y_test = y_scaled[:split_idx], y_scaled[split_idx:]
        
        # Validation data
        validation_data_scaled = None
        if validation_data is not None:
            X_val, y_val = self._prepare_data_for_lstm(validation_data, target_column)
            X_val_scaled = self.scaler.transform(X_val.reshape(-1, 1)).reshape(X_val.shape)
            y_val_scaled = self.scaler.transform(y_val.reshape(-1, 1)).flatten()
            validation_data_scaled = (X_val_scaled, y_val_scaled)
        else:
            validation_data_scaled = (X_test, y_test)
        
        # Callbacks
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        # Train model
        history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data_scaled,
            epochs=100,
            batch_size=32,
            callbacks=[early_stopping],
            verbose=0
        )
        
        self.is_fitted = True
        self.training_history = {
            'loss': history.history['loss'],
            'val_loss': history.history['val_loss'],
            'mae': history.history.get('mae', []),
            'val_mae': history.history.get('val_mae', [])
        }
        
        # Evaluate on test set
        test_loss = self.model.evaluate(X_test, y_test, verbose=0)
        
        return {
            'training_epochs': len(history.history['loss']),
            'final_train_loss': history.history['loss'][-1],
            'final_val_loss': history.history['val_loss'][-1],
            'test_loss': test_loss[0] if isinstance(test_loss, list) else test_loss,
            'model_type': self.config.model_type.value
        }
    
    def _fit_prophet(
        self,
        data: pd.DataFrame,
        target_column: str
    ) -> Dict[str, Any]:
        """Train Prophet model."""
        
        # Prepare data
        prophet_data = self._prepare_data_for_prophet(data, target_column)
        
        # Train model
        self.model.fit(prophet_data)
        self.is_fitted = True
        
        return {
            'model_type': self.config.model_type.value,
            'training_samples': len(prophet_data),
            'seasonalities': list(self.model.seasonalities.keys()) if hasattr(self.model, 'seasonalities') else []
        }
    
    def _fit_sklearn(
        self,
        data: pd.DataFrame,
        target_column: str,
        validation_data: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """Train sklearn model."""
        
        # Prepare data
        X, y = self._prepare_data_for_sklearn(data, target_column)
        
        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        
        # Calculate training score
        train_score = self.model.score(X_scaled, y)
        
        result = {
            'model_type': self.config.model_type.value,
            'training_samples': len(X),
            'features': len(self.feature_columns),
            'train_r2_score': train_score
        }
        
        # Validation score if available
        if validation_data is not None:
            X_val, y_val = self._prepare_data_for_sklearn(validation_data, target_column)
            X_val_scaled = self.scaler.transform(X_val)
            val_score = self.model.score(X_val_scaled, y_val)
            result['validation_r2_score'] = val_score
        
        return result
    
    def predict(self, data: pd.DataFrame, steps: Optional[int] = None) -> pd.DataFrame:
        """Make predictions."""
        
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        if self.config.model_type == ModelType.LSTM:
            return self._predict_lstm(data, steps)
        
        elif self.config.model_type == ModelType.PROPHET:
            return self._predict_prophet(data, steps)
        
        else:
            return self._predict_sklearn(data)
    
    def _predict_lstm(self, data: pd.DataFrame, steps: Optional[int] = None) -> pd.DataFrame:
        """LSTM prediction."""
        
        if steps is None:
            steps = 24  # Default 24-hour forecast
        
        # Use last sequence for prediction
        series = data[self.target_column].values
        last_sequence = series[-self.config.sequence_length:]
        
        # Scale the sequence
        last_sequence_scaled = self.scaler.transform(last_sequence.reshape(-1, 1)).flatten()
        
        predictions = []
        current_sequence = last_sequence_scaled.copy()
        
        for _ in range(steps):
            # Prepare input
            X_pred = current_sequence.reshape(1, self.config.sequence_length, 1)
            
            # Predict next value
            pred_scaled = self.model.predict(X_pred, verbose=0)[0, 0]
            
            # Inverse transform
            pred = self.scaler.inverse_transform([[pred_scaled]])[0, 0]
            predictions.append(pred)
            
            # Update sequence for next prediction
            current_sequence = np.roll(current_sequence, -1)
            current_sequence[-1] = pred_scaled
        
        # Create result DataFrame
        last_timestamp = data.index[-1] if isinstance(data.index, pd.DatetimeIndex) else data['timestamp'].iloc[-1]
        future_timestamps = pd.date_range(
            start=last_timestamp + pd.Timedelta(hours=1),
            periods=steps,
            freq='H'
        )
        
        return pd.DataFrame({
            'timestamp': future_timestamps,
            'forecast': predictions
        })
    
    def _predict_prophet(self, data: pd.DataFrame, steps: Optional[int] = None) -> pd.DataFrame:
        """Prophet prediction."""
        
        if steps is None:
            steps = 24
        
        # Create future dataframe
        last_timestamp = data.index[-1] if isinstance(data.index, pd.DatetimeIndex) else data['timestamp'].iloc[-1]
        future = pd.DataFrame({
            'ds': pd.date_range(
                start=last_timestamp + pd.Timedelta(hours=1),
                periods=steps,
                freq='H'
            )
        })
        
        # Make forecast
        forecast = self.model.predict(future)
        
        return pd.DataFrame({
            'timestamp': future['ds'],
            'forecast': forecast['yhat'],
            'lower_bound': forecast['yhat_lower'],
            'upper_bound': forecast['yhat_upper']
        })
    
    def _predict_sklearn(self, data: pd.DataFrame) -> pd.DataFrame:
        """Sklearn prediction."""
        
        # Prepare features
        X = data[self.feature_columns].values
        X_scaled = self.scaler.transform(X)
        
        # Make predictions
        predictions = self.model.predict(X_scaled)
        
        timestamps = data.index if isinstance(data.index, pd.DatetimeIndex) else data['timestamp']
        
        return pd.DataFrame({
            'timestamp': timestamps,
            'forecast': predictions
        })
    
    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """Get feature importance for tree-based models."""
        
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        
        if self.config.model_type in [ModelType.RANDOM_FOREST, ModelType.GRADIENT_BOOST, ModelType.XGBOOST]:
            if hasattr(self.model, 'feature_importances_'):
                return pd.DataFrame({
                    'feature': self.feature_columns,
                    'importance': self.model.feature_importances_
                }).sort_values('importance', ascending=False)
        
        return None
    
    def save_model(self, filepath: str):
        """Save the trained model."""
        
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'config': self.config,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column,
            'training_history': self.training_history
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str) -> 'AdvancedForecaster':
        """Load a trained model."""
        
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        forecaster = cls(model_data['config'])
        forecaster.model = model_data['model']
        forecaster.scaler = model_data['scaler']
        forecaster.feature_columns = model_data['feature_columns']
        forecaster.target_column = model_data['target_column']
        forecaster.training_history = model_data['training_history']
        forecaster.is_fitted = True
        
        logger.info(f"Model loaded from {filepath}")
        return forecaster


def create_advanced_forecaster(
    model_type: ModelType,
    hyperparameters: Optional[Dict[str, Any]] = None,
    **kwargs
) -> AdvancedForecaster:
    """Create an advanced forecaster with default configuration."""
    
    config = ModelConfig(
        model_type=model_type,
        hyperparameters=hyperparameters,
        **kwargs
    )
    
    return AdvancedForecaster(config)


def get_default_hyperparameters(model_type: ModelType) -> Dict[str, Any]:
    """Get default hyperparameters for each model type."""
    
    defaults = {
        ModelType.LSTM: {
            'units': 50,
            'layers': 2,
            'dropout': 0.2,
            'learning_rate': 0.001
        },
        ModelType.PROPHET: {
            'yearly_seasonality': True,
            'weekly_seasonality': True,
            'daily_seasonality': True,
            'seasonality_mode': 'additive'
        },
        ModelType.XGBOOST: {
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8
        },
        ModelType.RANDOM_FOREST: {
            'n_estimators': 100,
            'max_depth': 10,
            'min_samples_split': 5
        },
        ModelType.GRADIENT_BOOST: {
            'n_estimators': 100,
            'max_depth': 5,
            'learning_rate': 0.1
        },
        ModelType.RIDGE: {
            'alpha': 1.0
        },
        ModelType.LASSO: {
            'alpha': 1.0
        },
        ModelType.ELASTIC_NET: {
            'alpha': 1.0,
            'l1_ratio': 0.5
        },
        ModelType.SVR: {
            'kernel': 'rbf',
            'C': 1.0,
            'gamma': 'scale'
        }
    }
    
    return defaults.get(model_type, {})
