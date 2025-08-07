"""
ML Functionality Demonstration Script
Shows basic usage of the ML components.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def generate_sample_data(n_samples: int = 1000) -> pd.DataFrame:
    """Generate sample weather time series data."""
    
    start_date = datetime.now() - timedelta(days=n_samples)
    dates = pd.date_range(start=start_date, periods=n_samples, freq='H')
    
    # Generate synthetic weather data
    np.random.seed(42)
    
    # Base patterns
    hourly_pattern = np.sin(2 * np.pi * np.arange(n_samples) / 24)
    daily_pattern = np.sin(2 * np.pi * np.arange(n_samples) / (24 * 7))
    seasonal_pattern = np.sin(2 * np.pi * np.arange(n_samples) / (24 * 365))
    
    # Temperature with patterns and noise
    temperature = (
        20 +  # Base temperature
        10 * seasonal_pattern +  # Seasonal variation
        5 * hourly_pattern +     # Daily variation
        2 * daily_pattern +      # Weekly variation
        np.random.normal(0, 2, n_samples)  # Noise
    )
    
    # Humidity (inverse correlation with temperature)
    humidity = (
        60 -
        0.5 * temperature +
        np.random.normal(0, 5, n_samples)
    )
    humidity = np.clip(humidity, 0, 100)
    
    # Pressure
    pressure = (
        1013 +
        np.random.normal(0, 10, n_samples) +
        2 * np.sin(2 * np.pi * np.arange(n_samples) / (24 * 3))
    )
    
    # Wind speed
    wind_speed = np.abs(
        5 + 
        3 * np.sin(2 * np.pi * np.arange(n_samples) / (24 * 2)) +
        np.random.exponential(2, n_samples)
    )
    
    data = pd.DataFrame({
        'timestamp': dates,
        'temperature': temperature,
        'humidity': humidity,
        'pressure': pressure,
        'wind_speed': wind_speed
    })
    
    return data

def demo_ml_components():
    """Demonstrate ML components functionality."""
    
    try:
        logger.info("Starting ML components demonstration...")
        
        # Generate sample data
        logger.info("Generating sample weather data...")
        data = generate_sample_data(2000)
        logger.info(f"Generated {len(data)} samples")
        
        # Test data preprocessing
        logger.info("Testing data preprocessing...")
        
        # Basic feature engineering
        data['hour'] = data['timestamp'].dt.hour
        data['day_of_week'] = data['timestamp'].dt.dayofweek
        data['month'] = data['timestamp'].dt.month
        
        # Lag features
        for lag in [1, 3, 6, 12, 24]:
            data[f'temperature_lag_{lag}'] = data['temperature'].shift(lag)
        
        # Rolling statistics
        for window in [6, 12, 24]:
            data[f'temperature_rolling_mean_{window}'] = data['temperature'].rolling(window).mean()
            data[f'temperature_rolling_std_{window}'] = data['temperature'].rolling(window).std()
        
        # Remove rows with NaN values
        data = data.dropna()
        logger.info(f"After preprocessing: {len(data)} samples")
        
        # Test feature selection (basic example)
        logger.info("Testing feature selection...")
        
        feature_columns = [col for col in data.columns if col not in ['timestamp', 'temperature']]
        X = data[feature_columns].values
        y = data['temperature'].values
        
        # Simple correlation-based feature selection
        correlations = []
        for i, col in enumerate(feature_columns):
            corr = np.corrcoef(X[:, i], y)[0, 1]
            correlations.append((col, abs(corr)))
        
        # Sort by correlation
        correlations.sort(key=lambda x: x[1], reverse=True)
        top_features = [feat[0] for feat in correlations[:10]]
        
        logger.info(f"Top 10 features by correlation: {top_features}")
        
        # Test model training (simple example)
        logger.info("Testing model training...")
        
        # Split data
        train_size = int(len(data) * 0.8)
        X_train = X[:train_size]
        y_train = y[:train_size]
        X_test = X[train_size:]
        y_test = y[train_size:]
        
        # Simple linear model for demonstration
        try:
            from sklearn.linear_model import LinearRegression
            from sklearn.metrics import mean_absolute_error, r2_score
            
            model = LinearRegression()
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            
            # Calculate metrics
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            logger.info(f"Model performance - MAE: {mae:.4f}, R2: {r2:.4f}")
            
        except ImportError:
            logger.warning("Scikit-learn not available for model training demo")
        
        # Test monitoring
        logger.info("Testing monitoring functionality...")
        
        # Simulate model predictions and monitoring
        predictions = np.random.normal(y_test.mean(), y_test.std(), len(y_test))
        
        # Calculate monitoring metrics
        mae_monitor = np.mean(np.abs(y_test - predictions))
        logger.info(f"Monitoring MAE: {mae_monitor:.4f}")
        
        logger.info("ML components demonstration completed successfully!")
        
    except Exception as e:
        logger.error(f"Demo failed: {e}")
        raise

if __name__ == "__main__":
    demo_ml_components()
