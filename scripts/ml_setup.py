"""
ML Setup and Installation Script
Automated setup for machine learning dependencies and components.
"""

import subprocess
import sys
import os
import logging
from pathlib import Path
from typing import List, Dict, Optional

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Required packages for ML functionality
ML_PACKAGES = {
    'core': [
        'pandas>=1.3.0',
        'numpy>=1.21.0',
        'scipy>=1.7.0',
        'scikit-learn>=1.0.0'
    ],
    'deep_learning': [
        'tensorflow>=2.8.0',
        'keras>=2.8.0'
    ],
    'time_series': [
        'prophet>=1.1.0',
        'statsmodels>=0.13.0'
    ],
    'gradient_boosting': [
        'xgboost>=1.5.0'
    ],
    'visualization': [
        'matplotlib>=3.5.0',
        'seaborn>=0.11.0',
        'plotly>=5.0.0'
    ],
    'utilities': [
        'joblib>=1.1.0',
        'tqdm>=4.62.0'
    ]
}

# Optional packages for enhanced functionality
OPTIONAL_PACKAGES = {
    'gpu_support': [
        'tensorflow-gpu>=2.8.0'
    ],
    'advanced_time_series': [
        'pmdarima>=1.8.0',
        'sktime>=0.11.0'
    ],
    'hyperparameter_tuning': [
        'optuna>=2.10.0',
        'hyperopt>=0.2.7'
    ],
    'model_interpretation': [
        'shap>=0.40.0',
        'lime>=0.2.0'
    ]
}

def check_python_version():
    """Check if Python version is compatible."""
    
    min_version = (3, 7)
    current_version = sys.version_info[:2]
    
    if current_version < min_version:
        raise RuntimeError(
            f"Python {min_version[0]}.{min_version[1]} or higher required. "
            f"Current version: {current_version[0]}.{current_version[1]}"
        )
    
    logger.info(f"Python version check passed: {sys.version}")

def install_package(package: str, upgrade: bool = False) -> bool:
    """Install a single package using pip."""
    
    try:
        cmd = [sys.executable, '-m', 'pip', 'install']
        
        if upgrade:
            cmd.append('--upgrade')
        
        cmd.append(package)
        
        logger.info(f"Installing {package}...")
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        
        logger.info(f"Successfully installed {package}")
        return True
        
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to install {package}: {e.stderr}")
        return False
    except Exception as e:
        logger.error(f"Unexpected error installing {package}: {e}")
        return False

def install_package_group(packages: List[str], group_name: str) -> Dict[str, bool]:
    """Install a group of packages."""
    
    logger.info(f"Installing {group_name} packages...")
    results = {}
    
    for package in packages:
        success = install_package(package)
        results[package] = success
        
        if not success:
            logger.warning(f"Failed to install {package} in group {group_name}")
    
    return results

def check_package_installed(package_name: str) -> bool:
    """Check if a package is already installed."""
    
    try:
        __import__(package_name)
        return True
    except ImportError:
        return False

def verify_ml_installation():
    """Verify that ML packages are properly installed."""
    
    verification_tests = {
        'numpy': lambda: __import__('numpy'),
        'pandas': lambda: __import__('pandas'),
        'scipy': lambda: __import__('scipy'),
        'sklearn': lambda: __import__('sklearn'),
        'tensorflow': lambda: __import__('tensorflow'),
        'prophet': lambda: __import__('prophet'),
        'xgboost': lambda: __import__('xgboost'),
        'matplotlib': lambda: __import__('matplotlib'),
        'plotly': lambda: __import__('plotly')
    }
    
    logger.info("Verifying ML package installation...")
    
    results = {}
    for package, test_func in verification_tests.items():
        try:
            test_func()
            results[package] = True
            logger.info(f"✓ {package} - OK")
        except ImportError:
            results[package] = False
            logger.warning(f"✗ {package} - NOT FOUND")
    
    return results

def create_ml_environment_file():
    """Create environment.yml file for conda users."""
    
    environment_content = """name: weather-ml
channels:
  - conda-forge
  - defaults
dependencies:
  - python>=3.7
  - pandas>=1.3.0
  - numpy>=1.21.0
  - scipy>=1.7.0
  - scikit-learn>=1.0.0
  - matplotlib>=3.5.0
  - seaborn>=0.11.0
  - plotly>=5.0.0
  - joblib>=1.1.0
  - tqdm>=4.62.0
  - statsmodels>=0.13.0
  - pip
  - pip:
    - tensorflow>=2.8.0
    - prophet>=1.1.0
    - xgboost>=1.5.0
    - optuna>=2.10.0
    - shap>=0.40.0
"""
    
    env_file = Path("environment.yml")
    with open(env_file, 'w') as f:
        f.write(environment_content)
    
    logger.info(f"Created {env_file} for conda environment")

def create_requirements_file():
    """Create requirements.txt file for pip users."""
    
    all_packages = []
    
    # Add all required packages
    for group_packages in ML_PACKAGES.values():
        all_packages.extend(group_packages)
    
    # Add some optional packages
    all_packages.extend(OPTIONAL_PACKAGES['hyperparameter_tuning'])
    all_packages.extend(OPTIONAL_PACKAGES['model_interpretation'])
    
    requirements_content = '\n'.join(sorted(set(all_packages)))
    
    req_file = Path("requirements-ml.txt")
    with open(req_file, 'w') as f:
        f.write(requirements_content)
    
    logger.info(f"Created {req_file} for pip installation")

def setup_ml_directories():
    """Create necessary directories for ML components."""
    
    directories = [
        'models',
        'models/trained',
        'models/artifacts',
        'data/ml',
        'data/ml/features',
        'data/ml/preprocessed',
        'logs/ml',
        'config/ml'
    ]
    
    for directory in directories:
        dir_path = Path(directory)
        dir_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {directory}")

def create_ml_config():
    """Create default ML configuration file."""
    
    config_content = """{
    "ml_settings": {
        "default_model": "prophet",
        "enable_gpu": false,
        "random_seed": 42,
        "cross_validation_folds": 5,
        "test_size_ratio": 0.2,
        "validation_size_ratio": 0.1
    },
    "training_settings": {
        "max_training_time": 3600,
        "early_stopping_patience": 10,
        "hyperparameter_trials": 50,
        "enable_feature_selection": true,
        "feature_selection_threshold": 0.01
    },
    "model_settings": {
        "lstm": {
            "sequence_length": 24,
            "hidden_units": 50,
            "dropout_rate": 0.2,
            "epochs": 100,
            "batch_size": 32
        },
        "prophet": {
            "seasonality_mode": "multiplicative",
            "yearly_seasonality": true,
            "weekly_seasonality": true,
            "daily_seasonality": false
        },
        "xgboost": {
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8
        }
    },
    "monitoring_settings": {
        "enable_monitoring": true,
        "monitoring_interval": 3600,
        "performance_threshold": 0.05,
        "enable_alerts": true
    }
}"""
    
    config_dir = Path("config/ml")
    config_dir.mkdir(parents=True, exist_ok=True)
    
    config_file = config_dir / "ml_config.json"
    with open(config_file, 'w') as f:
        f.write(config_content)
    
    logger.info(f"Created ML configuration: {config_file}")

def create_ml_demo_script():
    """Create a demonstration script for ML functionality."""
    
    demo_content = '''"""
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
'''
    
    demo_file = Path("scripts/ml_demo.py")
    demo_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(demo_file, 'w') as f:
        f.write(demo_content)
    
    logger.info(f"Created ML demo script: {demo_file}")

def main():
    """Main setup function."""
    
    try:
        logger.info("Starting ML setup process...")
        
        # Check Python version
        check_python_version()
        
        # Create necessary directories
        setup_ml_directories()
        
        # Create configuration files
        create_ml_config()
        create_ml_environment_file()
        create_requirements_file()
        create_ml_demo_script()
        
        logger.info("Setup completed successfully!")
        logger.info("Next steps:")
        logger.info("1. Install packages using: pip install -r requirements-ml.txt")
        logger.info("2. Or create conda environment: conda env create -f environment.yml")
        logger.info("3. Run demo: python scripts/ml_demo.py")
        logger.info("4. Check package installation with verify_installation()")
        
    except Exception as e:
        logger.error(f"Setup failed: {e}")
        raise

def install_all_packages(include_optional: bool = False):
    """Install all required ML packages."""
    
    logger.info("Installing ML packages...")
    
    # Install core packages
    results = {}
    for group_name, packages in ML_PACKAGES.items():
        group_results = install_package_group(packages, group_name)
        results.update(group_results)
    
    # Install optional packages if requested
    if include_optional:
        for group_name, packages in OPTIONAL_PACKAGES.items():
            if group_name != 'gpu_support':  # Skip GPU by default
                group_results = install_package_group(packages, f"optional_{group_name}")
                results.update(group_results)
    
    # Verify installation
    verification_results = verify_ml_installation()
    
    # Summary
    total_packages = len(results)
    successful_installs = sum(results.values())
    successful_verifications = sum(verification_results.values())
    
    logger.info(f"Installation Summary:")
    logger.info(f"  Packages attempted: {total_packages}")
    logger.info(f"  Successful installs: {successful_installs}")
    logger.info(f"  Verified working: {successful_verifications}")
    
    if successful_installs == total_packages and successful_verifications > 6:
        logger.info("✓ ML setup completed successfully!")
    else:
        logger.warning("⚠ Some packages may need manual installation")
    
    return results, verification_results

if __name__ == "__main__":
    main()
