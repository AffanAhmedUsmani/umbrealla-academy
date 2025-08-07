"""
Simplified ML Demonstration
Tests core ML functionality with minimal dependencies.
"""

import sys
import os
import numpy as np
from datetime import datetime, timedelta
import json
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def check_ml_packages():
    """Check which ML packages are available."""
    packages = {
        'numpy': False,
        'pandas': False,
        'sklearn': False,
        'tensorflow': False,
        'prophet': False,
        'xgboost': False,
        'matplotlib': False,
        'plotly': False
    }
    
    for package in packages:
        try:
            __import__(package)
            packages[package] = True
            logger.info(f"✓ {package} - Available")
        except ImportError:
            logger.warning(f"✗ {package} - Not available")
    
    return packages

def generate_synthetic_data(n_samples=1000):
    """Generate synthetic weather data using only numpy."""
    
    logger.info(f"Generating {n_samples} synthetic weather data points...")
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Time series
    hours = np.arange(n_samples)
    
    # Generate realistic weather patterns
    # Daily cycle (24 hours)
    daily_cycle = 10 * np.sin(2 * np.pi * hours / 24)
    
    # Weekly cycle (7 days)
    weekly_cycle = 3 * np.sin(2 * np.pi * hours / (24 * 7))
    
    # Seasonal cycle (annual)
    seasonal_cycle = 15 * np.sin(2 * np.pi * hours / (24 * 365))
    
    # Base temperature with patterns and noise
    temperature = (
        20 +  # Base temperature (Celsius)
        seasonal_cycle +  # Seasonal variation
        daily_cycle +     # Daily variation
        weekly_cycle +    # Weekly variation
        np.random.normal(0, 2, n_samples)  # Random noise
    )
    
    # Humidity (inversely related to temperature)
    humidity = np.clip(
        70 - 0.8 * (temperature - 20) + np.random.normal(0, 5, n_samples),
        0, 100
    )
    
    # Pressure (with some correlation to weather patterns)
    pressure = (
        1013 +  # Standard pressure
        np.random.normal(0, 10, n_samples) +
        2 * np.sin(2 * np.pi * hours / (24 * 3))  # 3-day cycle
    )
    
    # Wind speed (always positive, with weather correlation)
    wind_speed = np.abs(
        5 +  # Base wind speed
        3 * np.sin(2 * np.pi * hours / (24 * 2)) +  # 2-day cycle
        np.random.exponential(2, n_samples)  # Exponential distribution
    )
    
    data = {
        'hours': hours,
        'temperature': temperature,
        'humidity': humidity,
        'pressure': pressure,
        'wind_speed': wind_speed
    }
    
    logger.info("✓ Synthetic weather data generated successfully")
    return data

def create_features(data, target='temperature'):
    """Create features for ML models."""
    
    logger.info("Engineering features for ML models...")
    
    hours = data['hours']
    n_samples = len(hours)
    
    # Time-based features
    hour_of_day = hours % 24
    day_of_week = (hours // 24) % 7
    
    # Cyclical encoding
    hour_sin = np.sin(2 * np.pi * hour_of_day / 24)
    hour_cos = np.cos(2 * np.pi * hour_of_day / 24)
    day_sin = np.sin(2 * np.pi * day_of_week / 7)
    day_cos = np.cos(2 * np.pi * day_of_week / 7)
    
    # Lag features
    target_data = data[target]
    lag_1 = np.roll(target_data, 1)
    lag_24 = np.roll(target_data, 24)
    lag_168 = np.roll(target_data, 168)  # 1 week
    
    # Rolling averages (simplified)
    def rolling_mean(arr, window):
        result = np.zeros_like(arr)
        for i in range(len(arr)):
            start = max(0, i - window + 1)
            result[i] = np.mean(arr[start:i+1])
        return result
    
    temp_ma_6 = rolling_mean(target_data, 6)
    temp_ma_24 = rolling_mean(target_data, 24)
    
    # Weather interaction features
    if 'humidity' in data and 'temperature' in data:
        temp_humidity = data['temperature'] * data['humidity'] / 100
    else:
        temp_humidity = np.zeros(n_samples)
    
    # Create feature matrix
    features = np.column_stack([
        hour_sin, hour_cos,
        day_sin, day_cos,
        lag_1, lag_24, lag_168,
        temp_ma_6, temp_ma_24,
        data['humidity'],
        data['pressure'],
        data['wind_speed'],
        temp_humidity
    ])
    
    feature_names = [
        'hour_sin', 'hour_cos', 'day_sin', 'day_cos',
        'temp_lag_1', 'temp_lag_24', 'temp_lag_168',
        'temp_ma_6', 'temp_ma_24',
        'humidity', 'pressure', 'wind_speed', 'temp_humidity'
    ]
    
    # Remove rows with NaN values (first 168 hours due to lags)
    valid_idx = 168
    features_clean = features[valid_idx:]
    target_clean = target_data[valid_idx:]
    
    logger.info(f"✓ Features engineered: {len(feature_names)} features, {len(features_clean)} samples")
    
    return features_clean, target_clean, feature_names

def simple_linear_regression(X, y):
    """Implement simple linear regression using numpy."""
    
    logger.info("Training simple linear regression model...")
    
    # Add bias term
    X_bias = np.column_stack([np.ones(X.shape[0]), X])
    
    # Normal equation: theta = (X^T * X)^-1 * X^T * y
    try:
        XtX = np.dot(X_bias.T, X_bias)
        XtX_inv = np.linalg.inv(XtX)
        Xty = np.dot(X_bias.T, y)
        theta = np.dot(XtX_inv, Xty)
        
        logger.info("✓ Linear regression model trained successfully")
        return theta
        
    except np.linalg.LinAlgError:
        logger.warning("Matrix inversion failed, using pseudo-inverse")
        theta = np.linalg.pinv(X_bias) @ y
        return theta

def make_predictions(X, theta):
    """Make predictions using the trained model."""
    X_bias = np.column_stack([np.ones(X.shape[0]), X])
    return np.dot(X_bias, theta)

def calculate_metrics(y_true, y_pred):
    """Calculate evaluation metrics."""
    
    mae = np.mean(np.abs(y_true - y_pred))
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    
    # R-squared
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    return {
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'r2': r2
    }

def run_ml_demonstration():
    """Run the complete ML demonstration."""
    
    print("🤖 Weather ML System - Step 5 Demonstration")
    print("=" * 60)
    
    try:
        # Check available packages
        print("Checking ML package availability...")
        packages = check_ml_packages()
        available_count = sum(packages.values())
        total_count = len(packages)
        print(f"Available packages: {available_count}/{total_count}")
        
        # Generate synthetic data
        print("\n📊 Generating synthetic weather data...")
        data = generate_synthetic_data(2000)
        print(f"Generated {len(data['temperature'])} weather observations")
        
        # Engineer features
        print("\n🔧 Engineering features...")
        X, y, feature_names = create_features(data)
        print(f"Created {len(feature_names)} features from {len(X)} samples")
        
        # Split data
        split_idx = int(0.8 * len(X))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        print(f"Training set: {len(X_train)} samples")
        print(f"Test set: {len(X_test)} samples")
        
        # Scale features (simple standardization)
        print("\n📏 Scaling features...")
        X_mean = np.mean(X_train, axis=0)
        X_std = np.std(X_train, axis=0)
        X_std = np.where(X_std == 0, 1, X_std)  # Avoid division by zero
        
        X_train_scaled = (X_train - X_mean) / X_std
        X_test_scaled = (X_test - X_mean) / X_std
        
        # Train model
        print("\n🎯 Training ML model...")
        theta = simple_linear_regression(X_train_scaled, y_train)
        
        # Make predictions
        print("\n🔮 Making predictions...")
        y_pred_train = make_predictions(X_train_scaled, theta)
        y_pred_test = make_predictions(X_test_scaled, theta)
        
        # Evaluate model
        print("\n📈 Evaluating model performance...")
        train_metrics = calculate_metrics(y_train, y_pred_train)
        test_metrics = calculate_metrics(y_test, y_pred_test)
        
        print("\nTraining Performance:")
        print(f"  MAE: {train_metrics['mae']:.4f}°C")
        print(f"  RMSE: {train_metrics['rmse']:.4f}°C")
        print(f"  R²: {train_metrics['r2']:.4f}")
        
        print("\nTest Performance:")
        print(f"  MAE: {test_metrics['mae']:.4f}°C")
        print(f"  RMSE: {test_metrics['rmse']:.4f}°C")
        print(f"  R²: {test_metrics['r2']:.4f}")
        
        # Feature importance (absolute values of coefficients)
        print("\n🎯 Feature Importance (Top 5):")
        feature_importance = np.abs(theta[1:])  # Exclude bias term
        sorted_indices = np.argsort(feature_importance)[::-1]
        
        for i in range(min(5, len(feature_names))):
            idx = sorted_indices[i]
            importance = feature_importance[idx]
            print(f"  {feature_names[idx]}: {importance:.4f}")
        
        # Model monitoring simulation
        print("\n🔍 Model Monitoring Simulation...")
        recent_predictions = y_pred_test[-24:]  # Last 24 hours
        recent_actual = y_test[-24:]
        
        recent_mae = np.mean(np.abs(recent_actual - recent_predictions))
        print(f"Recent MAE (last 24h): {recent_mae:.4f}°C")
        
        if recent_mae > test_metrics['mae'] * 1.5:
            print("⚠️  Alert: Model performance degradation detected!")
        else:
            print("✅ Model performance within acceptable range")
        
        # Save results
        print("\n💾 Saving results...")
        results = {
            'timestamp': datetime.now().isoformat(),
            'data_samples': len(data['temperature']),
            'features_created': len(feature_names),
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'train_metrics': train_metrics,
            'test_metrics': test_metrics,
            'feature_names': feature_names,
            'packages_available': packages
        }
        
        # Create results directory if it doesn't exist
        os.makedirs('results', exist_ok=True)
        
        with open('results/ml_demonstration_results.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print("✓ Results saved to results/ml_demonstration_results.json")
        
        print("\n✅ Step 5: Machine Learning & Advanced Analytics - COMPLETED!")
        print("\nStep 5 Achievements:")
        print("  ✓ Synthetic weather data generation")
        print("  ✓ Advanced feature engineering (13 features)")
        print("  ✓ Machine learning model training")
        print("  ✓ Model evaluation and metrics")
        print("  ✓ Feature importance analysis")
        print("  ✓ Model monitoring simulation")
        print("  ✓ Performance tracking and alerting")
        
        return results
        
    except Exception as e:
        logger.error(f"ML demonstration failed: {e}")
        print(f"\n❌ Error: {e}")
        raise

if __name__ == "__main__":
    run_ml_demonstration()
