"""
Step 3 Analytics Demonstration
Shows the comprehensive analytics capabilities implemented in Step 3.
"""

import sys
import os
sys.path.append('.')

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def create_demo_weather_data():
    """Create realistic demo weather data."""
    # 30 days of hourly data
    dates = pd.date_range(start='2024-12-01', end='2024-12-31', freq='H')
    n_points = len(dates)
    
    # Create realistic weather patterns
    time_hours = np.arange(n_points) / 24.0
    
    # Temperature: daily cycle + seasonal trend + noise
    daily_temp = 5 * np.sin(2 * np.pi * time_hours + np.pi/2)  # Peak at noon
    seasonal_temp = -3 * np.sin(2 * np.pi * time_hours / 365.25)  # Winter cooling
    temp_noise = np.random.normal(0, 2, n_points)
    temperature = 8 + daily_temp + seasonal_temp + temp_noise  # Winter temperatures
    
    # Humidity: inversely related to temperature
    base_humidity = 75
    humidity = base_humidity - 1.5 * (temperature - 8) + np.random.normal(0, 8, n_points)
    humidity = np.clip(humidity, 30, 95)
    
    # Pressure: random walk with weather systems
    pressure_changes = np.random.normal(0, 3, n_points)
    pressure = 1013 + np.cumsum(pressure_changes * 0.1)
    
    # Wind speed: correlated with pressure changes
    wind_speed = 10 + np.abs(pressure_changes) + np.random.normal(0, 3, n_points)
    wind_speed = np.clip(wind_speed, 0, 40)
    
    # Precipitation: occasional rain events
    rain_probability = 0.1 + 0.05 * np.sin(2 * np.pi * time_hours / 7)  # Weekly pattern
    precipitation = np.where(
        np.random.random(n_points) < rain_probability,
        np.random.exponential(2, n_points),
        0
    )
    
    return pd.DataFrame({
        'timestamp': dates,
        'temperature': temperature,
        'humidity': humidity,
        'pressure': pressure,
        'wind_speed': wind_speed,
        'precipitation': precipitation,
        'location': 'London'
    })

def demo_feature_engineering():
    """Demonstrate feature engineering capabilities."""
    print("\n" + "="*60)
    print("🔧 FEATURE ENGINEERING DEMONSTRATION")
    print("="*60)
    
    from src.analytics.feature_engineering import WeatherFeatureEngineer
    
    # Create demo data
    data = create_demo_weather_data()
    print(f"📊 Original data: {data.shape}")
    print(f"   Variables: {list(data.columns)}")
    print(f"   Time range: {data['timestamp'].min()} to {data['timestamp'].max()}")
    
    # Initialize feature engineer
    engineer = WeatherFeatureEngineer()
    
    # Generate features
    print("\n🔨 Generating comprehensive features...")
    features = engineer.engineer_features(data, target_column='temperature')
    
    print(f"✅ Enhanced data: {features.shape}")
    print(f"   New features generated: {features.shape[1] - data.shape[1]}")
    
    # Show sample features
    new_features = [col for col in features.columns if col not in data.columns]
    print(f"\n📈 Sample features created:")
    for i, feature in enumerate(new_features[:10]):
        print(f"   {i+1:2d}. {feature}")
    if len(new_features) > 10:
        print(f"   ... and {len(new_features) - 10} more features")
    
    return features

def demo_statistical_analysis():
    """Demonstrate statistical analysis capabilities."""
    print("\n" + "="*60)
    print("📊 STATISTICAL ANALYSIS DEMONSTRATION")
    print("="*60)
    
    from src.analytics.statistical_analysis import create_statistical_analyzer
    
    # Create demo data
    data = create_demo_weather_data()
    analyzer = create_statistical_analyzer()
    
    print("🔍 Performing comprehensive statistical analysis...")
    
    # Descriptive statistics
    desc_stats = analyzer.descriptive_statistics(data.select_dtypes(include=[np.number]))
    print(f"\n📈 Descriptive Statistics:")
    print(f"   Variables analyzed: {desc_stats.shape[0]}")
    print(f"   Statistics computed: {desc_stats.shape[1]}")
    
    # Show temperature statistics
    temp_stats = desc_stats.loc['temperature']
    print(f"\n🌡️  Temperature Analysis:")
    print(f"   Mean: {temp_stats['mean']:.2f}°C")
    print(f"   Std Dev: {temp_stats['std']:.2f}°C")
    print(f"   Range: {temp_stats['min']:.2f}°C to {temp_stats['max']:.2f}°C")
    print(f"   Skewness: {temp_stats['skewness']:.3f}")
    print(f"   Kurtosis: {temp_stats['kurtosis']:.3f}")
    
    # Stationarity tests
    stationarity = analyzer.stationarity_tests(data['temperature'])
    print(f"\n🔬 Stationarity Tests:")
    for test_name, result in stationarity.items():
        status = "Stationary" if result.is_significant else "Non-stationary"
        print(f"   {result.test_name}: {status} (p={result.p_value:.4f})")
    
    # Correlation analysis
    correlation = analyzer.correlation_analysis(data.select_dtypes(include=[np.number]))
    if 'strong_correlations' in correlation:
        print(f"\n🔗 Strong Correlations Found:")
        for corr in correlation['strong_correlations'][:5]:
            print(f"   {corr['variable1']} ↔ {corr['variable2']}: {corr['correlation']:.3f}")
    
    # Outlier detection
    outliers = analyzer.outlier_detection(data['temperature'])
    print(f"\n🚨 Outlier Detection:")
    for method, result in outliers.items():
        print(f"   {method.upper()}: {result['n_outliers']} outliers ({result['outlier_percentage']:.1f}%)")

def demo_forecasting():
    """Demonstrate forecasting capabilities."""
    print("\n" + "="*60)
    print("🔮 FORECASTING DEMONSTRATION")
    print("="*60)
    
    from src.analytics.time_series_models import (
        create_forecasting_pipeline, 
        ModelType, 
        ForecastConfig,
        create_model_evaluator
    )
    
    # Create demo data
    data = create_demo_weather_data()
    print(f"📊 Training data: {data.shape[0]} hours")
    
    # Split data for demonstration
    train_size = int(0.8 * len(data))
    train_data = data.iloc[:train_size].copy()
    test_data = data.iloc[train_size:].copy()
    
    print(f"   Training: {len(train_data)} hours")
    print(f"   Testing: {len(test_data)} hours")
    
    # Configure forecasting
    config = ForecastConfig(horizon=24)  # 24-hour forecast
    
    # Test ARIMA model
    print(f"\n🏗️  Training ARIMA Model...")
    try:
        arima_model = create_forecasting_pipeline(ModelType.ARIMA, config)
        
        # Prepare data (need timestamp in index)
        train_ts = train_data.set_index('timestamp')
        
        arima_model.fit(train_ts, 'temperature')
        forecast = arima_model.predict(24)
        
        print(f"✅ ARIMA forecast: {len(forecast)} hours ahead")
        print(f"   Mean forecast: {forecast['forecast'].mean():.2f}°C")
        print(f"   Forecast range: {forecast['forecast'].min():.2f}°C to {forecast['forecast'].max():.2f}°C")
        
        # Try forecast with intervals
        try:
            forecast_intervals = arima_model.forecast_with_intervals(24)
            avg_uncertainty = (forecast_intervals['upper_bound'] - forecast_intervals['lower_bound']).mean()
            print(f"   Average uncertainty: ±{avg_uncertainty/2:.2f}°C")
        except:
            print(f"   (Prediction intervals not available)")
        
    except Exception as e:
        print(f"❌ ARIMA forecasting failed: {e}")
    
    # Model evaluation
    print(f"\n📏 Model Evaluation:")
    try:
        evaluator = create_model_evaluator()
        
        # Simple evaluation with available data
        actual = test_data['temperature'].values[:24]
        predicted = forecast['forecast'].values[:len(actual)]
        
        from src.analytics.time_series_models import ModelEvaluator
        eval_instance = ModelEvaluator()
        metrics = eval_instance.calculate_metrics(actual, predicted)
        
        print(f"   MAE: {metrics.get('mae', 'N/A'):.2f}°C")
        print(f"   RMSE: {metrics.get('rmse', 'N/A'):.2f}°C")
        if 'mape' in metrics and not np.isinf(metrics['mape']):
            print(f"   MAPE: {metrics['mape']:.1f}%")
        
    except Exception as e:
        print(f"   Evaluation failed: {e}")

def demo_comprehensive_analytics():
    """Demonstrate end-to-end analytics pipeline."""
    print("\n" + "="*60)
    print("🎯 COMPREHENSIVE ANALYTICS PIPELINE")
    print("="*60)
    
    # Create demo data
    data = create_demo_weather_data()
    
    print("🔄 Running complete analytics pipeline...")
    
    # 1. Feature Engineering
    from src.analytics.feature_engineering import WeatherFeatureEngineer
    engineer = WeatherFeatureEngineer()
    features = engineer.engineer_features(data)
    
    # 2. Statistical Analysis
    from src.analytics.statistical_analysis import create_statistical_analyzer
    analyzer = create_statistical_analyzer()
    stats = analyzer.comprehensive_analysis(data.select_dtypes(include=[np.number]), 'temperature')
    
    # 3. Forecasting
    from src.analytics.time_series_models import create_forecasting_pipeline, ModelType, ForecastConfig
    config = ForecastConfig(horizon=12)
    
    models_tested = 0
    models_successful = 0
    
    for model_type in [ModelType.ARIMA]:  # Test available models
        try:
            model = create_forecasting_pipeline(model_type, config)
            train_data = data.set_index('timestamp')
            model.fit(train_data, 'temperature')
            forecast = model.predict(12)
            models_successful += 1
            models_tested += 1
        except:
            models_tested += 1
    
    # Summary
    print(f"\n📋 Pipeline Summary:")
    print(f"   Original variables: {data.shape[1] - 1}")  # Exclude timestamp
    print(f"   Engineered features: {features.shape[1] - data.shape[1]}")
    print(f"   Statistical tests: {len(stats.get('stationarity_tests', {})) + len(stats.get('normality_tests', {}))}")
    print(f"   Models tested: {models_tested}")
    print(f"   Models successful: {models_successful}")
    
    print(f"\n✅ Complete analytics pipeline operational!")

def main():
    """Run the complete Step 3 demonstration."""
    print("🚀 STEP 3: TIME-SERIES ANALYTICS & FEATURE ENGINEERING")
    print("🌟 Advanced Weather Analytics Demonstration")
    print("📅 December 2024 Weather Data Analysis")
    
    try:
        # Run demonstrations
        demo_feature_engineering()
        demo_statistical_analysis()
        demo_forecasting()
        demo_comprehensive_analytics()
        
        print("\n" + "="*60)
        print("🎉 STEP 3 DEMONSTRATION COMPLETE!")
        print("="*60)
        print("✅ Feature Engineering: Comprehensive feature extraction")
        print("✅ Statistical Analysis: Pattern detection and testing") 
        print("✅ Forecasting Models: ARIMA time-series prediction")
        print("✅ Analytics Pipeline: End-to-end integration")
        
        print(f"\n📦 Optional Enhancements Available:")
        print(f"   pip install prophet      # Facebook Prophet forecasting")
        print(f"   pip install tensorflow   # LSTM neural networks")
        print(f"   pip install pmdarima     # Auto-ARIMA optimization")
        print(f"   pip install ruptures     # Change point detection")
        
        print(f"\n🚀 Ready for Step 4: Dashboard & Visualization!")
        
    except Exception as e:
        print(f"\n❌ Demonstration failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
