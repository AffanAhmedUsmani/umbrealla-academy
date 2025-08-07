# Step 3: Time-Series Analysis & Feature Engineering

This step implements advanced time-series analysis and feature engineering capabilities for the weather monitoring system, including statistical analysis, forecasting models, and machine learning features.

## 🎯 Step 3 Overview

### What We're Building
- **Feature Engineering Pipeline**: Extract meaningful features from raw weather data
- **Statistical Analysis Suite**: Comprehensive statistical tests and pattern analysis
- **Forecasting Models**: Multiple ML models for weather prediction (Prophet, ARIMA, LSTM, Ensemble)
- **Analytics API**: RESTful endpoints for analytics and forecasting
- **Model Evaluation Framework**: Compare and validate model performance

### Key Components Added

#### 1. Feature Engineering (`src/analytics/feature_engineering.py`)
- **WeatherFeatureEngineer**: Generates 9 types of features:
  - Temporal features (hour, day, month, season)
  - Statistical features (rolling mean, std, percentiles)
  - Trend features (linear trends, change rates)
  - Seasonal features (seasonal decomposition)
  - Lag features (previous values)
  - Rolling window features (moving statistics)
  - Fourier transform features (frequency domain)
  - Interaction features (feature combinations)
  - Anomaly features (outlier detection)

#### 2. Time-Series Models (`src/analytics/time_series_models.py`)
- **ProphetForecaster**: Facebook Prophet for seasonal patterns
- **ARIMAForecaster**: Traditional statistical time series model
- **LSTMForecaster**: Deep learning neural network
- **EnsembleForecaster**: Combines multiple models
- **ModelEvaluator**: Cross-validation and performance metrics

#### 3. Statistical Analysis (`src/analytics/statistical_analysis.py`)
- **WeatherStatistics**: Comprehensive statistical analysis:
  - Stationarity tests (ADF, KPSS)
  - Normality tests (Jarque-Bera, Shapiro-Wilk)
  - Autocorrelation analysis (ACF, PACF)
  - Seasonal decomposition
  - Trend analysis (linear regression, Mann-Kendall)
  - Outlier detection (IQR, Z-score, Isolation Forest)
  - Change point detection
  - Granger causality tests

#### 4. Analytics Orchestrator (`src/analytics/analytics_orchestrator.py`)
- **WeatherAnalyticsOrchestrator**: Main coordinator for all analytics
- Data retrieval from InfluxDB
- Caching for performance
- Result persistence in PostgreSQL
- Model management and evaluation

#### 5. Analytics API (`src/api/analytics_endpoints.py`)
- `/analytics/patterns` - Weather pattern analysis
- `/analytics/features/{location}` - Feature generation
- `/analytics/forecast` - Weather forecasting
- `/analytics/evaluate/{location}` - Model evaluation
- `/analytics/models` - Available models info
- `/analytics/history/{location}` - Analysis history

## 🚀 Getting Started

### 1. Install Step 3 Dependencies

```bash
# Install analytics dependencies
pip install -r requirements-step3.txt
```

### 2. Key Libraries Added
- **pandas & numpy**: Data manipulation and numerical computing
- **scipy**: Scientific computing and statistics
- **statsmodels**: Statistical analysis and time series
- **scikit-learn**: Machine learning algorithms
- **prophet**: Facebook's forecasting library
- **tensorflow**: Deep learning for LSTM models
- **pymannkendall**: Trend analysis
- **ruptures**: Change point detection
- **pmdarima**: Auto-ARIMA model selection

### 3. Start the Enhanced System

```bash
# Start the system with analytics capabilities
python -m src.api.api_endpoints
```

## 📊 Analytics Features

### Pattern Analysis
Comprehensive statistical analysis of weather patterns:

```python
# Example: Analyze temperature patterns for London
analysis = await orchestrator.analyze_weather_patterns(
    location="london",
    target_variable="temperature",
    days_back=30
)
```

**Includes:**
- Descriptive statistics (mean, median, std, skewness, kurtosis)
- Stationarity tests (is the data stationary?)
- Normality tests (is the data normally distributed?)
- Autocorrelation analysis (time dependencies)
- Seasonal decomposition (trend + seasonal + residual)
- Outlier detection (anomalous values)
- Trend analysis (increasing/decreasing patterns)

### Feature Engineering
Generate ML-ready features from raw weather data:

```python
# Generate comprehensive features
features = await orchestrator.generate_features(
    location="london",
    days_back=30
)
```

**Feature Types:**
1. **Temporal**: hour, day_of_week, month, season, is_weekend
2. **Statistical**: rolling_mean_6h, rolling_std_24h, percentiles
3. **Trend**: linear_trend_24h, change_rate_1h
4. **Seasonal**: seasonal_component, detrended_values
5. **Lag**: temp_lag_1h, temp_lag_6h, temp_lag_24h
6. **Rolling**: rolling_min_12h, rolling_max_12h
7. **Fourier**: frequency domain components
8. **Interaction**: temp_humidity_interaction
9. **Anomaly**: isolation_forest_anomaly, zscore_anomaly

### Weather Forecasting
Multiple forecasting models with ensemble capabilities:

```python
# Create forecast using ensemble model
forecast = await orchestrator.create_forecast(
    location="london",
    model_type="ensemble",
    target_variable="temperature",
    forecast_horizon=24,  # 24 hours
    training_days=30
)
```

**Available Models:**
- **Prophet**: Best for data with strong seasonal patterns
- **ARIMA**: Traditional statistical approach, good baseline
- **LSTM**: Neural network for complex non-linear patterns
- **Ensemble**: Combines all models for improved accuracy

### Model Evaluation
Compare model performance using cross-validation:

```python
# Evaluate all models
evaluation = await orchestrator.evaluate_models(
    location="london",
    target_variable="temperature",
    training_days=30
)
```

**Metrics Included:**
- MAE (Mean Absolute Error)
- RMSE (Root Mean Square Error)
- MAPE (Mean Absolute Percentage Error)
- SMAPE (Symmetric Mean Absolute Percentage Error)
- MASE (Mean Absolute Scaled Error)

## 🌐 API Usage Examples

### 1. Analyze Weather Patterns

```bash
curl -X POST "http://localhost:8000/analytics/patterns" \
  -H "Content-Type: application/json" \
  -d '{
    "location": "london",
    "target_variable": "temperature",
    "days_back": 30
  }'
```

### 2. Generate Features

```bash
curl "http://localhost:8000/analytics/features/london?days_back=30"
```

### 3. Create Forecast

```bash
curl -X POST "http://localhost:8000/analytics/forecast" \
  -H "Content-Type: application/json" \
  -d '{
    "location": "london",
    "model_type": "ensemble",
    "target_variable": "temperature",
    "forecast_horizon": 24,
    "training_days": 30
  }'
```

### 4. Evaluate Models

```bash
curl -X POST "http://localhost:8000/analytics/evaluate/london?target_variable=temperature&training_days=30"
```

### 5. Get Available Models

```bash
curl "http://localhost:8000/analytics/models"
```

## 🧠 Statistical Analysis Features

### Stationarity Testing
- **ADF Test**: Tests for unit roots (non-stationarity)
- **KPSS Test**: Tests for trend stationarity
- **Interpretation**: Determines if differencing is needed

### Seasonality Analysis
- **Seasonal Decomposition**: Separates trend, seasonal, and residual components
- **Fourier Analysis**: Identifies dominant frequencies
- **Period Detection**: Automatically detects seasonal periods

### Outlier Detection
- **IQR Method**: Interquartile range-based outliers
- **Z-Score**: Standard deviation-based outliers
- **Isolation Forest**: ML-based anomaly detection

### Trend Analysis
- **Linear Regression**: Slope-based trend detection
- **Mann-Kendall Test**: Non-parametric trend test
- **Change Point Detection**: Identifies structural breaks

## 📈 Advanced Features

### 1. Autocorrelation Analysis
- **ACF (Autocorrelation Function)**: Shows correlation with past values
- **PACF (Partial Autocorrelation)**: Shows direct correlation after removing intermediate effects
- **Ljung-Box Test**: Tests for autocorrelation in residuals

### 2. Granger Causality
- Tests if one variable helps predict another
- Useful for understanding relationships between weather variables
- Example: Does humidity help predict temperature?

### 3. Change Point Detection
- Identifies structural breaks in time series
- Useful for detecting sudden weather pattern changes
- Supports multiple algorithms (PELT, Binary Segmentation, etc.)

### 4. Feature Importance
- Ranks features by predictive power
- Helps identify most important weather patterns
- Supports various importance metrics

## 🔧 Configuration

### Model Parameters
Customize forecasting models via `ForecastConfig`:

```python
config = ForecastConfig(
    horizon=24,  # Forecast horizon
    train_size=0.8,  # Training data fraction
    
    # Prophet settings
    prophet_seasonality_mode="multiplicative",
    prophet_changepoint_prior_scale=0.05,
    
    # ARIMA settings
    arima_max_p=5,
    arima_seasonal=True,
    arima_seasonal_periods=24,
    
    # LSTM settings
    lstm_sequence_length=24,
    lstm_hidden_units=50,
    lstm_epochs=50
)
```

### Analytics Settings
Configure analysis parameters:

```python
analyzer = WeatherStatistics(significance_level=0.05)
```

## 📊 Data Storage

### PostgreSQL Tables
Analytics results are stored in PostgreSQL:

```sql
-- Analysis results storage
CREATE TABLE weather_analysis (
    id SERIAL PRIMARY KEY,
    analysis_type VARCHAR(50),
    location VARCHAR(100),
    results JSONB,
    created_at TIMESTAMP DEFAULT NOW()
);
```

### Result Caching
- In-memory caching for frequent requests
- Configurable cache timeout (default: 1 hour)
- Automatic cleanup of old entries

## 🚀 Performance Optimization

### 1. Efficient Data Processing
- Vectorized operations with pandas/numpy
- Lazy evaluation where possible
- Chunked processing for large datasets

### 2. Model Caching
- Trained models cached in memory
- Incremental updates for new data
- Graceful degradation if models fail

### 3. Database Optimization
- Indexed queries for fast retrieval
- Batch operations for bulk saves
- Connection pooling for concurrent requests

## 🔍 Troubleshooting

### Common Issues

1. **Import Errors**: Some packages may not be available
   - Solution: Install with `pip install -r requirements-step3.txt`
   - Graceful fallbacks implemented for missing packages

2. **Insufficient Data**: Models need minimum data amounts
   - Prophet: Needs at least 2 periods of data
   - ARIMA: Needs stationary data
   - LSTM: Needs sequence length + training samples

3. **Memory Issues**: Large datasets may cause memory problems
   - Solution: Use chunked processing or reduce data size
   - Consider data sampling for very large datasets

### Performance Tips

1. **Use Ensemble Model**: Generally provides best accuracy
2. **Tune Hyperparameters**: Adjust model parameters for your data
3. **Regular Model Retraining**: Update models with new data
4. **Monitor Model Performance**: Track accuracy metrics over time

## 📚 Next Steps

Step 3 provides the foundation for advanced weather analytics. The next steps in the 10-step tutorial will build upon these analytics capabilities to create:

- **Step 4**: Real-time dashboard and visualization
- **Step 5**: Alert system based on forecasts
- **Step 6**: Advanced ML pipeline automation
- **Step 7**: Deployment and monitoring
- **Step 8**: Performance optimization
- **Step 9**: Integration with external systems
- **Step 10**: Production deployment and scaling

The analytics infrastructure created in Step 3 enables sophisticated weather pattern analysis, accurate forecasting, and data-driven insights that form the core of a production-ready weather monitoring system.

## 🎉 Step 3 Summary

✅ **Feature Engineering Pipeline**: Extract 9 types of ML-ready features  
✅ **Statistical Analysis Suite**: Comprehensive pattern analysis tools  
✅ **Multiple Forecasting Models**: Prophet, ARIMA, LSTM, and Ensemble  
✅ **Analytics API**: RESTful endpoints for all analytics functions  
✅ **Model Evaluation Framework**: Cross-validation and performance metrics  
✅ **Result Persistence**: Save analysis results in PostgreSQL  
✅ **Performance Optimization**: Caching and efficient data processing  

**Ready for Step 4!** 🚀
