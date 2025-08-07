"""
Ensemble Forecasting Module
Combines multiple models for improved prediction accuracy.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple, Union, Callable
import logging
from datetime import datetime
from dataclasses import dataclass, field
from enum import Enum
import pickle
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ML imports with fallbacks
try:
    from sklearn.ensemble import VotingRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

logger = logging.getLogger(__name__)

class EnsembleMethod(Enum):
    """Ensemble combination methods."""
    SIMPLE_AVERAGE = "simple_average"
    WEIGHTED_AVERAGE = "weighted_average"
    MEDIAN = "median"
    VOTING = "voting"
    STACKING = "stacking"
    BLENDING = "blending"
    DYNAMIC_WEIGHTS = "dynamic_weights"

@dataclass
class ModelWeight:
    """Model weight configuration."""
    model_name: str
    weight: float
    last_performance: Optional[float] = None
    performance_history: List[float] = field(default_factory=list)

@dataclass
class EnsembleConfig:
    """Configuration for ensemble forecasting."""
    
    # Ensemble method
    method: EnsembleMethod = EnsembleMethod.WEIGHTED_AVERAGE
    
    # Model weights (for weighted methods)
    model_weights: List[ModelWeight] = field(default_factory=list)
    
    # Performance-based weighting
    use_performance_weighting: bool = True
    performance_metric: str = "mae"  # mae, rmse, r2
    performance_window: int = 50  # recent predictions to consider
    
    # Dynamic weight adjustment
    enable_dynamic_weights: bool = True
    weight_adjustment_factor: float = 0.1
    min_weight: float = 0.01
    max_weight: float = 0.8
    
    # Stacking configuration
    stacking_meta_model: str = "linear"  # linear, ridge, lasso
    stacking_cv_folds: int = 5
    
    # Blending configuration
    blending_holdout_ratio: float = 0.2
    
    # Outlier handling
    enable_outlier_detection: bool = True
    outlier_threshold: float = 3.0  # standard deviations
    
    # Confidence intervals
    enable_confidence_intervals: bool = True
    confidence_level: float = 0.95

class EnsembleForecaster:
    """Ensemble forecasting combining multiple models."""
    
    def __init__(self, config: EnsembleConfig):
        """Initialize ensemble forecaster."""
        self.config = config
        self.models: Dict[str, Any] = {}
        self.model_weights: Dict[str, float] = {}
        self.performance_history: Dict[str, List[float]] = {}
        self.meta_model = None
        
        # Initialize weights
        for weight_config in config.model_weights:
            self.model_weights[weight_config.model_name] = weight_config.weight
            self.performance_history[weight_config.model_name] = weight_config.performance_history.copy()
        
        logger.info(f"EnsembleForecaster initialized with method: {config.method.value}")
    
    def add_model(self, name: str, model: Any, weight: float = 1.0):
        """Add a model to the ensemble."""
        
        self.models[name] = model
        self.model_weights[name] = weight
        
        if name not in self.performance_history:
            self.performance_history[name] = []
        
        logger.info(f"Model '{name}' added to ensemble with weight: {weight}")
    
    def remove_model(self, name: str):
        """Remove a model from the ensemble."""
        
        if name in self.models:
            del self.models[name]
            del self.model_weights[name]
            del self.performance_history[name]
            logger.info(f"Model '{name}' removed from ensemble")
        else:
            logger.warning(f"Model '{name}' not found in ensemble")
    
    def update_model_performance(self, name: str, performance_score: float):
        """Update performance history for a model."""
        
        if name not in self.performance_history:
            self.performance_history[name] = []
        
        self.performance_history[name].append(performance_score)
        
        # Keep only recent performance scores
        if len(self.performance_history[name]) > self.config.performance_window:
            self.performance_history[name] = self.performance_history[name][-self.config.performance_window:]
        
        # Update weights if dynamic weighting is enabled
        if self.config.enable_dynamic_weights:
            self._update_dynamic_weights()
    
    def _update_dynamic_weights(self):
        """Update model weights based on recent performance."""
        
        if not self.config.use_performance_weighting:
            return
        
        # Calculate average performance for each model
        avg_performances = {}
        for name, history in self.performance_history.items():
            if history:
                avg_performances[name] = np.mean(history[-self.config.performance_window:])
        
        if not avg_performances:
            return
        
        # Convert to weights (lower performance scores = higher weights for mae/rmse)
        if self.config.performance_metric in ['mae', 'rmse']:
            # Invert scores (better models have lower error)
            max_score = max(avg_performances.values())
            scores = {name: max_score - score + 1e-6 for name, score in avg_performances.items()}
        else:
            # Higher scores are better (e.g., r2)
            scores = avg_performances
        
        # Normalize to weights
        total_score = sum(scores.values())
        if total_score > 0:
            new_weights = {name: score / total_score for name, score in scores.items()}
            
            # Apply weight adjustment factor and constraints
            for name in new_weights:
                current_weight = self.model_weights.get(name, 1.0 / len(self.models))
                adjustment = (new_weights[name] - current_weight) * self.config.weight_adjustment_factor
                new_weight = current_weight + adjustment
                
                # Apply constraints
                new_weight = max(self.config.min_weight, min(self.config.max_weight, new_weight))
                self.model_weights[name] = new_weight
            
            # Renormalize weights
            total_weight = sum(self.model_weights.values())
            if total_weight > 0:
                self.model_weights = {name: weight / total_weight 
                                    for name, weight in self.model_weights.items()}
        
        logger.debug(f"Updated model weights: {self.model_weights}")
    
    def _get_model_predictions(self, features: np.ndarray) -> Dict[str, np.ndarray]:
        """Get predictions from all models."""
        
        predictions = {}
        
        for name, model in self.models.items():
            try:
                if hasattr(model, 'predict'):
                    pred = model.predict(features)
                elif hasattr(model, 'forecast'):
                    pred = model.forecast(features)
                elif callable(model):
                    pred = model(features)
                else:
                    logger.warning(f"Model '{name}' doesn't have predict/forecast method")
                    continue
                
                # Ensure prediction is numpy array
                if not isinstance(pred, np.ndarray):
                    pred = np.array(pred)
                
                predictions[name] = pred
                
            except Exception as e:
                logger.error(f"Failed to get prediction from model '{name}': {e}")
                continue
        
        return predictions
    
    def _simple_average_ensemble(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """Simple average ensemble."""
        
        if not predictions:
            raise ValueError("No valid predictions available")
        
        pred_arrays = list(predictions.values())
        return np.mean(pred_arrays, axis=0)
    
    def _weighted_average_ensemble(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """Weighted average ensemble."""
        
        if not predictions:
            raise ValueError("No valid predictions available")
        
        weighted_sum = None
        total_weight = 0
        
        for name, pred in predictions.items():
            weight = self.model_weights.get(name, 1.0)
            
            if weighted_sum is None:
                weighted_sum = weight * pred
            else:
                weighted_sum += weight * pred
            
            total_weight += weight
        
        if total_weight == 0:
            return self._simple_average_ensemble(predictions)
        
        return weighted_sum / total_weight
    
    def _median_ensemble(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """Median ensemble."""
        
        if not predictions:
            raise ValueError("No valid predictions available")
        
        pred_arrays = list(predictions.values())
        return np.median(pred_arrays, axis=0)
    
    def _voting_ensemble(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """Voting ensemble (using scikit-learn if available)."""
        
        if not SKLEARN_AVAILABLE:
            logger.warning("Scikit-learn not available, falling back to weighted average")
            return self._weighted_average_ensemble(predictions)
        
        # For regression, voting is essentially weighted averaging
        return self._weighted_average_ensemble(predictions)
    
    def _stacking_ensemble(self, features: np.ndarray, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """Stacking ensemble using meta-model."""
        
        if not SKLEARN_AVAILABLE:
            logger.warning("Scikit-learn not available, falling back to weighted average")
            return self._weighted_average_ensemble(predictions)
        
        if self.meta_model is None:
            logger.warning("Meta-model not trained, falling back to weighted average")
            return self._weighted_average_ensemble(predictions)
        
        # Create feature matrix from predictions
        pred_matrix = np.column_stack(list(predictions.values()))
        
        try:
            return self.meta_model.predict(pred_matrix)
        except Exception as e:
            logger.error(f"Stacking prediction failed: {e}")
            return self._weighted_average_ensemble(predictions)
    
    def _detect_outliers(self, predictions: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Detect and handle outlier predictions."""
        
        if not self.config.enable_outlier_detection or len(predictions) < 3:
            return predictions
        
        pred_matrix = np.column_stack(list(predictions.values()))
        
        # Calculate z-scores for each prediction
        mean_pred = np.mean(pred_matrix, axis=1, keepdims=True)
        std_pred = np.std(pred_matrix, axis=1, keepdims=True)
        
        # Avoid division by zero
        std_pred = np.where(std_pred == 0, 1, std_pred)
        
        z_scores = np.abs((pred_matrix - mean_pred) / std_pred)
        
        # Identify outliers
        outlier_mask = z_scores > self.config.outlier_threshold
        
        # Replace outliers with median of non-outliers
        cleaned_predictions = {}
        model_names = list(predictions.keys())
        
        for i, name in enumerate(model_names):
            pred = predictions[name].copy()
            outliers = outlier_mask[:, i]
            
            if np.any(outliers):
                # Calculate median from non-outlier predictions
                non_outlier_preds = pred_matrix[:, ~outlier_mask[np.arange(len(pred)), :].any(axis=1)]
                
                if non_outlier_preds.size > 0:
                    median_pred = np.median(non_outlier_preds, axis=1)
                    pred[outliers] = median_pred[outliers]
                
                logger.debug(f"Replaced {np.sum(outliers)} outliers in model '{name}'")
            
            cleaned_predictions[name] = pred
        
        return cleaned_predictions
    
    def predict(self, features: np.ndarray) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Generate ensemble predictions."""
        
        if not self.models:
            raise ValueError("No models in ensemble")
        
        # Get predictions from all models
        predictions = self._get_model_predictions(features)
        
        if not predictions:
            raise ValueError("No valid predictions from any model")
        
        # Handle outliers
        predictions = self._detect_outliers(predictions)
        
        # Apply ensemble method
        if self.config.method == EnsembleMethod.SIMPLE_AVERAGE:
            ensemble_pred = self._simple_average_ensemble(predictions)
        
        elif self.config.method == EnsembleMethod.WEIGHTED_AVERAGE:
            ensemble_pred = self._weighted_average_ensemble(predictions)
        
        elif self.config.method == EnsembleMethod.MEDIAN:
            ensemble_pred = self._median_ensemble(predictions)
        
        elif self.config.method == EnsembleMethod.VOTING:
            ensemble_pred = self._voting_ensemble(predictions)
        
        elif self.config.method == EnsembleMethod.STACKING:
            ensemble_pred = self._stacking_ensemble(features, predictions)
        
        elif self.config.method == EnsembleMethod.DYNAMIC_WEIGHTS:
            self._update_dynamic_weights()
            ensemble_pred = self._weighted_average_ensemble(predictions)
        
        else:
            ensemble_pred = self._weighted_average_ensemble(predictions)
        
        # Calculate confidence intervals if enabled
        if self.config.enable_confidence_intervals:
            confidence_intervals = self._calculate_confidence_intervals(predictions, ensemble_pred)
            return ensemble_pred, confidence_intervals
        
        return ensemble_pred
    
    def _calculate_confidence_intervals(
        self, 
        predictions: Dict[str, np.ndarray], 
        ensemble_pred: np.ndarray
    ) -> np.ndarray:
        """Calculate confidence intervals from prediction variance."""
        
        pred_matrix = np.column_stack(list(predictions.values()))
        
        # Calculate prediction standard deviation
        pred_std = np.std(pred_matrix, axis=1)
        
        # Calculate confidence interval multiplier
        from scipy import stats
        alpha = 1 - self.config.confidence_level
        z_score = stats.norm.ppf(1 - alpha/2)
        
        # Calculate confidence intervals
        margin_of_error = z_score * pred_std
        
        lower_bound = ensemble_pred - margin_of_error
        upper_bound = ensemble_pred + margin_of_error
        
        return np.column_stack([lower_bound, upper_bound])
    
    def train_meta_model(self, X_train: np.ndarray, y_train: np.ndarray):
        """Train meta-model for stacking ensemble."""
        
        if not SKLEARN_AVAILABLE:
            logger.warning("Scikit-learn not available, cannot train meta-model")
            return
        
        if self.config.method != EnsembleMethod.STACKING:
            logger.warning("Meta-model training only applies to stacking ensemble")
            return
        
        # Get base model predictions using cross-validation
        from sklearn.model_selection import cross_val_predict
        
        try:
            # Get predictions from each base model
            base_predictions = []
            
            for name, model in self.models.items():
                if hasattr(model, 'predict'):
                    # Use cross-validation to get unbiased predictions
                    cv_pred = cross_val_predict(
                        model, X_train, y_train, 
                        cv=self.config.stacking_cv_folds
                    )
                    base_predictions.append(cv_pred)
            
            if not base_predictions:
                logger.error("No valid base model predictions for meta-model training")
                return
            
            # Create feature matrix for meta-model
            meta_features = np.column_stack(base_predictions)
            
            # Initialize meta-model
            if self.config.stacking_meta_model == "linear":
                self.meta_model = LinearRegression()
            elif self.config.stacking_meta_model == "ridge":
                from sklearn.linear_model import Ridge
                self.meta_model = Ridge(alpha=1.0)
            elif self.config.stacking_meta_model == "lasso":
                from sklearn.linear_model import Lasso
                self.meta_model = Lasso(alpha=1.0)
            else:
                self.meta_model = LinearRegression()
            
            # Train meta-model
            self.meta_model.fit(meta_features, y_train)
            
            logger.info(f"Meta-model trained with {self.config.stacking_meta_model}")
            
        except Exception as e:
            logger.error(f"Failed to train meta-model: {e}")
    
    def get_model_importance(self) -> Dict[str, float]:
        """Get model importance scores."""
        
        if self.config.method == EnsembleMethod.STACKING and self.meta_model is not None:
            # Use meta-model coefficients
            if hasattr(self.meta_model, 'coef_'):
                coef = np.abs(self.meta_model.coef_)
                model_names = list(self.models.keys())
                
                # Normalize coefficients
                total_coef = np.sum(coef)
                if total_coef > 0:
                    importance = {name: coef[i] / total_coef 
                                for i, name in enumerate(model_names)}
                else:
                    importance = {name: 1.0 / len(model_names) for name in model_names}
                
                return importance
        
        # Use current weights
        total_weight = sum(self.model_weights.values())
        if total_weight > 0:
            return {name: weight / total_weight 
                   for name, weight in self.model_weights.items()}
        else:
            return {name: 1.0 / len(self.models) for name in self.models.keys()}
    
    def save_ensemble(self, filepath: str):
        """Save ensemble configuration and models."""
        
        ensemble_data = {
            'config': {
                'method': self.config.method.value,
                'model_weights': [
                    {
                        'model_name': name,
                        'weight': weight,
                        'performance_history': self.performance_history.get(name, [])
                    }
                    for name, weight in self.model_weights.items()
                ],
                'use_performance_weighting': self.config.use_performance_weighting,
                'performance_metric': self.config.performance_metric,
                'enable_dynamic_weights': self.config.enable_dynamic_weights,
                'enable_confidence_intervals': self.config.enable_confidence_intervals
            },
            'performance_history': self.performance_history,
            'model_names': list(self.models.keys())
        }
        
        # Save ensemble data
        with open(filepath, 'wb') as f:
            pickle.dump(ensemble_data, f)
        
        # Save meta-model separately if it exists
        if self.meta_model is not None:
            meta_model_path = str(Path(filepath).with_suffix('.meta_model.pkl'))
            with open(meta_model_path, 'wb') as f:
                pickle.dump(self.meta_model, f)
        
        logger.info(f"Ensemble saved to {filepath}")
    
    def load_ensemble(self, filepath: str):
        """Load ensemble configuration."""
        
        try:
            with open(filepath, 'rb') as f:
                ensemble_data = pickle.load(f)
            
            # Restore configuration
            config_data = ensemble_data['config']
            self.config.method = EnsembleMethod(config_data['method'])
            
            # Restore weights and performance history
            self.model_weights = {}
            self.performance_history = ensemble_data.get('performance_history', {})
            
            for weight_info in config_data['model_weights']:
                self.model_weights[weight_info['model_name']] = weight_info['weight']
            
            # Load meta-model if it exists
            meta_model_path = str(Path(filepath).with_suffix('.meta_model.pkl'))
            if Path(meta_model_path).exists():
                with open(meta_model_path, 'rb') as f:
                    self.meta_model = pickle.load(f)
            
            logger.info(f"Ensemble loaded from {filepath}")
            
        except Exception as e:
            logger.error(f"Failed to load ensemble: {e}")


def create_ensemble_forecaster(
    method: str = "weighted_average",
    enable_dynamic_weights: bool = True,
    **kwargs
) -> EnsembleForecaster:
    """Create an ensemble forecaster with common settings."""
    
    config = EnsembleConfig(
        method=EnsembleMethod(method),
        enable_dynamic_weights=enable_dynamic_weights,
        **kwargs
    )
    
    return EnsembleForecaster(config)
