"""
Model Training Pipeline
Automated ML model training and evaluation system.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple, Union
import logging
from datetime import datetime, timedelta
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ML imports
try:
    from sklearn.model_selection import TimeSeriesSplit, ParameterGrid
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.preprocessing import StandardScaler, RobustScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

from .advanced_models import AdvancedForecaster, ModelType, ModelConfig, get_default_hyperparameters

logger = logging.getLogger(__name__)

@dataclass
class TrainingConfig:
    """Configuration for model training."""
    
    # Model selection
    models_to_train: List[ModelType] = field(default_factory=lambda: [
        ModelType.RANDOM_FOREST,
        ModelType.GRADIENT_BOOST,
        ModelType.RIDGE
    ])
    
    # Data splitting
    train_size: float = 0.7
    validation_size: float = 0.15
    test_size: float = 0.15
    
    # Cross-validation
    cv_folds: int = 5
    use_time_series_cv: bool = True
    
    # Hyperparameter tuning
    enable_hyperparameter_tuning: bool = True
    tuning_method: str = 'grid_search'  # 'grid_search', 'random_search'
    max_trials: int = 50
    
    # Model evaluation
    metrics: List[str] = field(default_factory=lambda: ['mae', 'rmse', 'r2', 'mape'])
    
    # Training parameters
    random_state: int = 42
    n_jobs: int = -1
    verbose: bool = True
    
    # Output settings
    save_models: bool = True
    model_save_dir: str = "models"
    save_predictions: bool = True
    
    # Feature engineering
    feature_selection: bool = False
    max_features: Optional[int] = None

@dataclass
class ModelResult:
    """Results from model training."""
    
    model_type: ModelType
    model: AdvancedForecaster
    metrics: Dict[str, float]
    predictions: pd.DataFrame
    feature_importance: Optional[pd.DataFrame] = None
    training_time: float = 0.0
    hyperparameters: Dict[str, Any] = field(default_factory=dict)
    cv_scores: Optional[Dict[str, List[float]]] = None

class ModelTrainer:
    """Automated model training pipeline."""
    
    def __init__(self, config: TrainingConfig):
        """Initialize the trainer."""
        self.config = config
        self.results: Dict[str, ModelResult] = {}
        self.best_model: Optional[ModelResult] = None
        self.training_data: Optional[pd.DataFrame] = None
        self.validation_data: Optional[pd.DataFrame] = None
        self.test_data: Optional[pd.DataFrame] = None
        self.target_column: Optional[str] = None
        
        # Create model save directory
        if self.config.save_models:
            Path(self.config.model_save_dir).mkdir(parents=True, exist_ok=True)
        
        logger.info("ModelTrainer initialized")
    
    def prepare_data(
        self,
        data: pd.DataFrame,
        target_column: str,
        feature_columns: Optional[List[str]] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Prepare and split data for training."""
        
        self.target_column = target_column
        
        # Select features
        if feature_columns is None:
            feature_columns = [col for col in data.select_dtypes(include=[np.number]).columns 
                             if col != target_column]
        
        # Create feature matrix
        features_and_target = feature_columns + [target_column]
        data_subset = data[features_and_target].dropna()
        
        # Split data chronologically
        n_samples = len(data_subset)
        train_end = int(n_samples * self.config.train_size)
        val_end = int(n_samples * (self.config.train_size + self.config.validation_size))
        
        self.training_data = data_subset.iloc[:train_end].copy()
        self.validation_data = data_subset.iloc[train_end:val_end].copy()
        self.test_data = data_subset.iloc[val_end:].copy()
        
        if self.config.verbose:
            print(f"Data split:")
            print(f"  Training: {len(self.training_data)} samples")
            print(f"  Validation: {len(self.validation_data)} samples")
            print(f"  Test: {len(self.test_data)} samples")
            print(f"  Features: {len(feature_columns)}")
        
        return self.training_data, self.validation_data, self.test_data
    
    def _get_hyperparameter_grid(self, model_type: ModelType) -> List[Dict[str, Any]]:
        """Get hyperparameter grid for tuning."""
        
        grids = {
            ModelType.RANDOM_FOREST: [
                {'n_estimators': [50, 100, 200], 'max_depth': [5, 10, 15], 'min_samples_split': [2, 5, 10]},
            ],
            ModelType.GRADIENT_BOOST: [
                {'n_estimators': [50, 100, 200], 'max_depth': [3, 5, 7], 'learning_rate': [0.01, 0.1, 0.2]},
            ],
            ModelType.XGBOOST: [
                {'n_estimators': [50, 100, 200], 'max_depth': [3, 6, 9], 'learning_rate': [0.01, 0.1, 0.2]},
            ],
            ModelType.RIDGE: [
                {'alpha': [0.1, 1.0, 10.0, 100.0]},
            ],
            ModelType.LASSO: [
                {'alpha': [0.1, 1.0, 10.0, 100.0]},
            ],
            ModelType.ELASTIC_NET: [
                {'alpha': [0.1, 1.0, 10.0], 'l1_ratio': [0.1, 0.5, 0.9]},
            ],
            ModelType.SVR: [
                {'C': [0.1, 1.0, 10.0], 'gamma': ['scale', 'auto'], 'kernel': ['rbf', 'linear']},
            ],
            ModelType.LSTM: [
                {'units': [32, 64, 128], 'layers': [1, 2, 3], 'dropout': [0.1, 0.2, 0.3]},
            ],
            ModelType.PROPHET: [
                {'seasonality_mode': ['additive', 'multiplicative'], 'changepoint_prior_scale': [0.01, 0.1, 0.5]},
            ]
        }
        
        base_grid = grids.get(model_type, [{}])
        
        # Convert to list of parameter combinations
        param_combinations = []
        for grid in base_grid:
            param_combinations.extend(list(ParameterGrid(grid)))
        
        return param_combinations[:self.config.max_trials] if len(param_combinations) > self.config.max_trials else param_combinations
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate evaluation metrics."""
        
        metrics = {}
        
        if 'mae' in self.config.metrics:
            metrics['mae'] = mean_absolute_error(y_true, y_pred)
        
        if 'rmse' in self.config.metrics:
            metrics['rmse'] = np.sqrt(mean_squared_error(y_true, y_pred))
        
        if 'r2' in self.config.metrics:
            metrics['r2'] = r2_score(y_true, y_pred)
        
        if 'mape' in self.config.metrics:
            # Mean Absolute Percentage Error
            mask = y_true != 0
            if mask.any():
                metrics['mape'] = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
            else:
                metrics['mape'] = np.inf
        
        return metrics
    
    def _cross_validate_model(
        self,
        model_config: ModelConfig,
        hyperparameters: Dict[str, Any]
    ) -> Dict[str, List[float]]:
        """Perform cross-validation."""
        
        if not SKLEARN_AVAILABLE:
            return {'mae': [0.0]}
        
        # Combine training and validation data for CV
        cv_data = pd.concat([self.training_data, self.validation_data], ignore_index=True)
        
        # Prepare features and target
        feature_cols = [col for col in cv_data.columns if col != self.target_column]
        X = cv_data[feature_cols].values
        y = cv_data[self.target_column].values
        
        # Setup cross-validation
        if self.config.use_time_series_cv:
            cv_splitter = TimeSeriesSplit(n_splits=self.config.cv_folds)
        else:
            # For non-time series models, use regular splits (though not recommended for time series)
            from sklearn.model_selection import KFold
            cv_splitter = KFold(n_splits=self.config.cv_folds, shuffle=False, random_state=self.config.random_state)
        
        cv_scores = {metric: [] for metric in self.config.metrics}
        
        for train_idx, val_idx in cv_splitter.split(X):
            try:
                # Split data
                X_train_cv, X_val_cv = X[train_idx], X[val_idx]
                y_train_cv, y_val_cv = y[train_idx], y[val_idx]
                
                # Create temporary dataframes
                train_df_cv = pd.DataFrame(X_train_cv, columns=feature_cols)
                train_df_cv[self.target_column] = y_train_cv
                
                val_df_cv = pd.DataFrame(X_val_cv, columns=feature_cols)
                
                # Create and train model
                temp_config = ModelConfig(
                    model_type=model_config.model_type,
                    hyperparameters=hyperparameters,
                    random_state=self.config.random_state
                )
                
                forecaster = AdvancedForecaster(temp_config)
                forecaster.fit(train_df_cv, self.target_column)
                
                # Make predictions
                predictions = forecaster.predict(val_df_cv)
                y_pred_cv = predictions['forecast'].values
                
                # Calculate metrics
                fold_metrics = self._calculate_metrics(y_val_cv, y_pred_cv)
                
                for metric, value in fold_metrics.items():
                    cv_scores[metric].append(value)
                    
            except Exception as e:
                logger.warning(f"CV fold failed: {e}")
                # Add default scores for failed folds
                for metric in self.config.metrics:
                    cv_scores[metric].append(np.inf)
        
        return cv_scores
    
    def train_model(
        self,
        model_type: ModelType,
        hyperparameters: Optional[Dict[str, Any]] = None
    ) -> ModelResult:
        """Train a single model."""
        
        start_time = datetime.now()
        
        if self.config.verbose:
            print(f"\nTraining {model_type.value} model...")
        
        # Get default hyperparameters if not provided
        if hyperparameters is None:
            hyperparameters = get_default_hyperparameters(model_type)
        
        # Create model configuration
        model_config = ModelConfig(
            model_type=model_type,
            hyperparameters=hyperparameters,
            random_state=self.config.random_state
        )
        
        # Create and train model
        forecaster = AdvancedForecaster(model_config)
        
        try:
            # Train on training data
            train_info = forecaster.fit(
                self.training_data,
                self.target_column,
                validation_data=self.validation_data
            )
            
            # Make predictions on test data
            test_predictions = forecaster.predict(self.test_data)
            
            # Calculate metrics
            y_true = self.test_data[self.target_column].values
            y_pred = test_predictions['forecast'].values
            
            metrics = self._calculate_metrics(y_true, y_pred)
            
            # Cross-validation scores
            cv_scores = None
            if self.config.cv_folds > 1:
                try:
                    cv_scores = self._cross_validate_model(model_config, hyperparameters)
                except Exception as e:
                    logger.warning(f"Cross-validation failed for {model_type.value}: {e}")
            
            # Feature importance
            feature_importance = None
            try:
                feature_importance = forecaster.get_feature_importance()
            except:
                pass
            
            # Training time
            training_time = (datetime.now() - start_time).total_seconds()
            
            # Create result
            result = ModelResult(
                model_type=model_type,
                model=forecaster,
                metrics=metrics,
                predictions=test_predictions,
                feature_importance=feature_importance,
                training_time=training_time,
                hyperparameters=hyperparameters,
                cv_scores=cv_scores
            )
            
            # Save model if configured
            if self.config.save_models:
                model_path = os.path.join(
                    self.config.model_save_dir,
                    f"{model_type.value}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
                )
                forecaster.save_model(model_path)
            
            if self.config.verbose:
                print(f"✅ {model_type.value} trained successfully")
                print(f"   Training time: {training_time:.2f}s")
                for metric, value in metrics.items():
                    print(f"   {metric.upper()}: {value:.4f}")
            
            return result
            
        except Exception as e:
            logger.error(f"Failed to train {model_type.value}: {e}")
            # Return empty result for failed models
            return ModelResult(
                model_type=model_type,
                model=None,
                metrics={metric: np.inf for metric in self.config.metrics},
                predictions=pd.DataFrame(),
                training_time=(datetime.now() - start_time).total_seconds()
            )
    
    def train_with_hyperparameter_tuning(self, model_type: ModelType) -> ModelResult:
        """Train model with hyperparameter tuning."""
        
        if not self.config.enable_hyperparameter_tuning:
            return self.train_model(model_type)
        
        if self.config.verbose:
            print(f"\nHyperparameter tuning for {model_type.value}...")
        
        # Get parameter grid
        param_grid = self._get_hyperparameter_grid(model_type)
        
        if len(param_grid) <= 1:
            # No tuning needed
            return self.train_model(model_type, param_grid[0] if param_grid else None)
        
        best_score = np.inf
        best_params = None
        best_result = None
        
        for i, params in enumerate(param_grid):
            if self.config.verbose and i % 5 == 0:
                print(f"  Testing parameter set {i+1}/{len(param_grid)}")
            
            try:
                # Train model with current parameters
                result = self.train_model(model_type, params)
                
                # Use primary metric for comparison (first metric in config)
                primary_metric = self.config.metrics[0]
                score = result.metrics.get(primary_metric, np.inf)
                
                if score < best_score:
                    best_score = score
                    best_params = params
                    best_result = result
                    
            except Exception as e:
                logger.warning(f"Parameter combination failed: {params}, error: {e}")
                continue
        
        if best_result is None:
            # Fallback to default parameters
            return self.train_model(model_type)
        
        if self.config.verbose:
            print(f"✅ Best parameters for {model_type.value}: {best_params}")
            print(f"   Best {self.config.metrics[0].upper()}: {best_score:.4f}")
        
        return best_result
    
    def train_all_models(
        self,
        data: pd.DataFrame,
        target_column: str,
        feature_columns: Optional[List[str]] = None
    ) -> Dict[str, ModelResult]:
        """Train all configured models."""
        
        if self.config.verbose:
            print("🚀 Starting automated model training pipeline")
            print(f"Models to train: {[model.value for model in self.config.models_to_train]}")
        
        # Prepare data
        self.prepare_data(data, target_column, feature_columns)
        
        # Train each model
        for model_type in self.config.models_to_train:
            try:
                result = self.train_with_hyperparameter_tuning(model_type)
                self.results[model_type.value] = result
                
            except Exception as e:
                logger.error(f"Failed to train {model_type.value}: {e}")
                continue
        
        # Find best model
        self._select_best_model()
        
        # Save results
        if self.config.save_predictions:
            self._save_results()
        
        if self.config.verbose:
            self._print_summary()
        
        return self.results
    
    def _select_best_model(self):
        """Select the best performing model."""
        
        if not self.results:
            return
        
        primary_metric = self.config.metrics[0]
        best_score = np.inf
        
        for model_name, result in self.results.items():
            score = result.metrics.get(primary_metric, np.inf)
            if score < best_score:
                best_score = score
                self.best_model = result
    
    def _save_results(self):
        """Save training results."""
        
        results_dir = Path(self.config.model_save_dir) / "results"
        results_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save metrics summary
        metrics_summary = {}
        for model_name, result in self.results.items():
            metrics_summary[model_name] = {
                'metrics': result.metrics,
                'training_time': result.training_time,
                'hyperparameters': result.hyperparameters
            }
        
        with open(results_dir / f"metrics_summary_{timestamp}.json", 'w') as f:
            json.dump(metrics_summary, f, indent=2, default=str)
        
        # Save predictions
        for model_name, result in self.results.items():
            if not result.predictions.empty:
                result.predictions.to_csv(
                    results_dir / f"predictions_{model_name}_{timestamp}.csv",
                    index=False
                )
    
    def _print_summary(self):
        """Print training summary."""
        
        print("\n" + "="*60)
        print("🎯 TRAINING SUMMARY")
        print("="*60)
        
        if not self.results:
            print("❌ No models trained successfully")
            return
        
        # Create summary table
        summary_data = []
        for model_name, result in self.results.items():
            row = [model_name]
            for metric in self.config.metrics:
                value = result.metrics.get(metric, np.inf)
                row.append(f"{value:.4f}" if value != np.inf else "FAILED")
            row.append(f"{result.training_time:.2f}s")
            summary_data.append(row)
        
        # Print table
        headers = ['Model'] + [m.upper() for m in self.config.metrics] + ['Time']
        
        # Calculate column widths
        col_widths = [max(len(str(item)) for item in col) for col in zip(headers, *summary_data)]
        
        # Print header
        print(" | ".join(h.ljust(w) for h, w in zip(headers, col_widths)))
        print("-" * (sum(col_widths) + 3 * (len(headers) - 1)))
        
        # Print rows
        for row in summary_data:
            print(" | ".join(str(item).ljust(w) for item, w in zip(row, col_widths)))
        
        # Best model
        if self.best_model:
            print(f"\n🏆 Best Model: {self.best_model.model_type.value}")
            print(f"   {self.config.metrics[0].upper()}: {self.best_model.metrics[self.config.metrics[0]]:.4f}")
    
    def get_model_comparison(self) -> pd.DataFrame:
        """Get model comparison DataFrame."""
        
        comparison_data = []
        for model_name, result in self.results.items():
            row = {'model': model_name}
            row.update(result.metrics)
            row['training_time'] = result.training_time
            comparison_data.append(row)
        
        return pd.DataFrame(comparison_data)


def create_model_trainer(
    models: Optional[List[ModelType]] = None,
    enable_tuning: bool = True,
    cv_folds: int = 5,
    **kwargs
) -> ModelTrainer:
    """Create a model trainer with common settings."""
    
    if models is None:
        models = [ModelType.RANDOM_FOREST, ModelType.GRADIENT_BOOST, ModelType.RIDGE]
    
    config = TrainingConfig(
        models_to_train=models,
        enable_hyperparameter_tuning=enable_tuning,
        cv_folds=cv_folds,
        **kwargs
    )
    
    return ModelTrainer(config)
