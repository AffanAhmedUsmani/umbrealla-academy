"""
ML Pipeline Module
Orchestrates the complete machine learning workflow for weather forecasting.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple, Union
import logging
from datetime import datetime, timedelta
from dataclasses import dataclass, field
import json
import pickle
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from .advanced_models import ModelType, AdvancedForecaster, create_advanced_forecaster
from .model_trainer import ModelTrainer, TrainingConfig, ModelResult
from .feature_selector import FeatureSelector, SelectionMethod, create_feature_selector

logger = logging.getLogger(__name__)

@dataclass
class PipelineConfig:
    """Configuration for ML pipeline."""
    
    # Data processing
    target_column: str = 'temperature'
    feature_engineering: bool = True
    feature_selection: bool = True
    
    # Feature selection
    selection_method: SelectionMethod = SelectionMethod.CORRELATION
    max_features: Optional[int] = 50
    selection_threshold: float = 0.1
    
    # Model training
    models_to_train: List[ModelType] = field(default_factory=lambda: [
        ModelType.RANDOM_FOREST,
        ModelType.GRADIENT_BOOST,
        ModelType.RIDGE,
        ModelType.LASSO
    ])
    
    # Training parameters
    train_size: float = 0.7
    validation_size: float = 0.15
    test_size: float = 0.15
    
    # Hyperparameter tuning
    enable_hyperparameter_tuning: bool = True
    cv_folds: int = 5
    
    # Evaluation
    metrics: List[str] = field(default_factory=lambda: ['mae', 'rmse', 'r2'])
    
    # Pipeline settings
    random_state: int = 42
    verbose: bool = True
    save_results: bool = True
    results_dir: str = "ml_results"

class MLPipeline:
    """Complete ML pipeline for weather forecasting."""
    
    def __init__(self, config: PipelineConfig):
        """Initialize the ML pipeline."""
        self.config = config
        
        # Pipeline components
        self.feature_engineer = None
        self.feature_selector = None
        self.model_trainer = None
        
        # Results
        self.processed_data: Optional[pd.DataFrame] = None
        self.selected_features: Optional[List[str]] = None
        self.training_results: Optional[Dict[str, ModelResult]] = None
        self.best_model: Optional[ModelResult] = None
        
        # Create results directory
        if self.config.save_results:
            Path(self.config.results_dir).mkdir(parents=True, exist_ok=True)
        
        logger.info("MLPipeline initialized")
    
    def run_feature_engineering(self, data: pd.DataFrame) -> pd.DataFrame:
        """Run feature engineering step."""
        
        if not self.config.feature_engineering:
            return data
        
        if self.config.verbose:
            print("🔧 Running feature engineering...")
        
        try:
            from src.analytics.feature_engineering import WeatherFeatureEngineer
            
            self.feature_engineer = WeatherFeatureEngineer()
            engineered_data = self.feature_engineer.engineer_features(
                data, 
                target_column=self.config.target_column
            )
            
            if self.config.verbose:
                original_features = data.shape[1]
                new_features = engineered_data.shape[1]
                print(f"✅ Feature engineering complete:")
                print(f"   Original features: {original_features}")
                print(f"   Engineered features: {new_features}")
                print(f"   New features added: {new_features - original_features}")
            
            return engineered_data
            
        except ImportError:
            if self.config.verbose:
                print("⚠️  Feature engineering module not available, using original data")
            return data
        except Exception as e:
            logger.error(f"Feature engineering failed: {e}")
            if self.config.verbose:
                print(f"❌ Feature engineering failed: {e}")
            return data
    
    def run_feature_selection(self, data: pd.DataFrame) -> pd.DataFrame:
        """Run feature selection step."""
        
        if not self.config.feature_selection:
            self.selected_features = [col for col in data.columns if col != self.config.target_column]
            return data
        
        if self.config.verbose:
            print("🎯 Running feature selection...")
        
        try:
            # Prepare data for feature selection
            feature_cols = [col for col in data.columns if col != self.config.target_column]
            X = data[feature_cols]
            y = data[self.config.target_column]
            
            # Create and fit feature selector
            self.feature_selector = create_feature_selector(
                method=self.config.selection_method,
                max_features=self.config.max_features,
                threshold=self.config.selection_threshold
            )
            
            selected_data = self.feature_selector.fit_transform(X, y)
            self.selected_features = self.feature_selector.get_selected_features()
            
            # Combine with target column
            result_data = selected_data.copy()
            result_data[self.config.target_column] = y
            
            if self.config.verbose:
                print(f"✅ Feature selection complete:")
                print(f"   Original features: {len(feature_cols)}")
                print(f"   Selected features: {len(self.selected_features)}")
                print(f"   Selection method: {self.config.selection_method.value}")
            
            return result_data
            
        except Exception as e:
            logger.error(f"Feature selection failed: {e}")
            if self.config.verbose:
                print(f"❌ Feature selection failed: {e}, using all features")
            self.selected_features = [col for col in data.columns if col != self.config.target_column]
            return data
    
    def run_model_training(self, data: pd.DataFrame) -> Dict[str, ModelResult]:
        """Run model training step."""
        
        if self.config.verbose:
            print("🤖 Running model training...")
        
        # Configure model trainer
        training_config = TrainingConfig(
            models_to_train=self.config.models_to_train,
            train_size=self.config.train_size,
            validation_size=self.config.validation_size,
            test_size=self.config.test_size,
            enable_hyperparameter_tuning=self.config.enable_hyperparameter_tuning,
            cv_folds=self.config.cv_folds,
            metrics=self.config.metrics,
            random_state=self.config.random_state,
            verbose=self.config.verbose,
            save_models=self.config.save_results,
            model_save_dir=str(Path(self.config.results_dir) / "models")
        )
        
        # Create and run trainer
        self.model_trainer = ModelTrainer(training_config)
        
        try:
            self.training_results = self.model_trainer.train_all_models(
                data,
                self.config.target_column,
                self.selected_features
            )
            
            # Get best model
            self.best_model = self.model_trainer.best_model
            
            if self.config.verbose:
                print(f"✅ Model training complete:")
                print(f"   Models trained: {len(self.training_results)}")
                if self.best_model:
                    print(f"   Best model: {self.best_model.model_type.value}")
                    primary_metric = self.config.metrics[0]
                    print(f"   Best {primary_metric.upper()}: {self.best_model.metrics[primary_metric]:.4f}")
            
            return self.training_results
            
        except Exception as e:
            logger.error(f"Model training failed: {e}")
            if self.config.verbose:
                print(f"❌ Model training failed: {e}")
            return {}
    
    def run_pipeline(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Run the complete ML pipeline."""
        
        if self.config.verbose:
            print("🚀 Starting ML Pipeline")
            print("=" * 50)
            print(f"Input data shape: {data.shape}")
            print(f"Target column: {self.config.target_column}")
            print(f"Models to train: {[m.value for m in self.config.models_to_train]}")
            print()
        
        pipeline_start = datetime.now()
        
        try:
            # Step 1: Feature Engineering
            step_start = datetime.now()
            engineered_data = self.run_feature_engineering(data)
            fe_time = (datetime.now() - step_start).total_seconds()
            
            # Step 2: Feature Selection
            step_start = datetime.now()
            selected_data = self.run_feature_selection(engineered_data)
            fs_time = (datetime.now() - step_start).total_seconds()
            
            # Step 3: Model Training
            step_start = datetime.now()
            training_results = self.run_model_training(selected_data)
            training_time = (datetime.now() - step_start).total_seconds()
            
            # Calculate total time
            total_time = (datetime.now() - pipeline_start).total_seconds()
            
            # Store processed data
            self.processed_data = selected_data
            
            # Prepare results
            pipeline_results = {
                'feature_engineering_time': fe_time,
                'feature_selection_time': fs_time,
                'model_training_time': training_time,
                'total_time': total_time,
                'original_features': data.shape[1] - 1,  # Exclude target
                'engineered_features': engineered_data.shape[1] - 1,
                'selected_features': len(self.selected_features) if self.selected_features else 0,
                'models_trained': len(training_results),
                'best_model': self.best_model.model_type.value if self.best_model else None,
                'best_model_metrics': self.best_model.metrics if self.best_model else {},
                'training_results': training_results
            }
            
            # Save results
            if self.config.save_results:
                self._save_pipeline_results(pipeline_results)
            
            if self.config.verbose:
                self._print_pipeline_summary(pipeline_results)
            
            return pipeline_results
            
        except Exception as e:
            logger.error(f"Pipeline execution failed: {e}")
            if self.config.verbose:
                print(f"❌ Pipeline failed: {e}")
            raise
    
    def _save_pipeline_results(self, results: Dict[str, Any]):
        """Save pipeline results to disk."""
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        results_file = Path(self.config.results_dir) / f"pipeline_results_{timestamp}.json"
        
        # Prepare results for JSON serialization
        json_results = results.copy()
        json_results.pop('training_results', None)  # Remove complex objects
        
        # Save main results
        with open(results_file, 'w') as f:
            json.dump(json_results, f, indent=2, default=str)
        
        # Save feature selection results
        if self.feature_selector and self.feature_selector.feature_scores_ is not None:
            feature_scores_file = Path(self.config.results_dir) / f"feature_scores_{timestamp}.csv"
            self.feature_selector.feature_scores_.to_csv(feature_scores_file, index=False)
        
        # Save model comparison
        if self.model_trainer and self.training_results:
            comparison_df = self.model_trainer.get_model_comparison()
            comparison_file = Path(self.config.results_dir) / f"model_comparison_{timestamp}.csv"
            comparison_df.to_csv(comparison_file, index=False)
        
        logger.info(f"Pipeline results saved to {self.config.results_dir}")
    
    def _print_pipeline_summary(self, results: Dict[str, Any]):
        """Print pipeline execution summary."""
        
        print("\n" + "=" * 60)
        print("🎯 ML PIPELINE SUMMARY")
        print("=" * 60)
        
        print(f"📊 Data Processing:")
        print(f"   Original features: {results['original_features']}")
        print(f"   Engineered features: {results['engineered_features']}")
        print(f"   Selected features: {results['selected_features']}")
        
        print(f"\n🤖 Model Training:")
        print(f"   Models trained: {results['models_trained']}")
        if results['best_model']:
            print(f"   Best model: {results['best_model']}")
            for metric, value in results['best_model_metrics'].items():
                print(f"   Best {metric.upper()}: {value:.4f}")
        
        print(f"\n⏱️  Execution Times:")
        print(f"   Feature engineering: {results['feature_engineering_time']:.2f}s")
        print(f"   Feature selection: {results['feature_selection_time']:.2f}s")
        print(f"   Model training: {results['model_training_time']:.2f}s")
        print(f"   Total time: {results['total_time']:.2f}s")
        
        print(f"\n✅ Pipeline completed successfully!")
    
    def predict_with_best_model(
        self,
        data: pd.DataFrame,
        steps: Optional[int] = None
    ) -> pd.DataFrame:
        """Make predictions using the best trained model."""
        
        if self.best_model is None or self.best_model.model is None:
            raise ValueError("No trained model available for prediction")
        
        # Process input data through the same pipeline
        if self.config.feature_engineering and self.feature_engineer:
            data = self.feature_engineer.engineer_features(data, self.config.target_column)
        
        if self.config.feature_selection and self.feature_selector:
            feature_data = data[self.selected_features]
            data = feature_data.copy()
            data[self.config.target_column] = data.get(self.config.target_column, 0)
        
        # Make prediction
        return self.best_model.model.predict(data, steps)
    
    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """Get feature importance from the best model."""
        
        if self.best_model is None or self.best_model.model is None:
            return None
        
        return self.best_model.feature_importance
    
    def save_pipeline(self, filepath: str):
        """Save the entire pipeline to disk."""
        
        pipeline_data = {
            'config': self.config,
            'feature_engineer': self.feature_engineer,
            'feature_selector': self.feature_selector,
            'selected_features': self.selected_features,
            'best_model': self.best_model
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(pipeline_data, f)
        
        logger.info(f"Pipeline saved to {filepath}")
    
    @classmethod
    def load_pipeline(cls, filepath: str) -> 'MLPipeline':
        """Load a saved pipeline."""
        
        with open(filepath, 'rb') as f:
            pipeline_data = pickle.load(f)
        
        pipeline = cls(pipeline_data['config'])
        pipeline.feature_engineer = pipeline_data['feature_engineer']
        pipeline.feature_selector = pipeline_data['feature_selector']
        pipeline.selected_features = pipeline_data['selected_features']
        pipeline.best_model = pipeline_data['best_model']
        
        logger.info(f"Pipeline loaded from {filepath}")
        return pipeline


def create_ml_pipeline(
    target_column: str = 'temperature',
    models: Optional[List[ModelType]] = None,
    feature_selection: bool = True,
    hyperparameter_tuning: bool = True,
    **kwargs
) -> MLPipeline:
    """Create an ML pipeline with common settings."""
    
    if models is None:
        models = [
            ModelType.RANDOM_FOREST,
            ModelType.GRADIENT_BOOST,
            ModelType.RIDGE
        ]
    
    config = PipelineConfig(
        target_column=target_column,
        models_to_train=models,
        feature_selection=feature_selection,
        enable_hyperparameter_tuning=hyperparameter_tuning,
        **kwargs
    )
    
    return MLPipeline(config)


def run_automated_ml(
    data: pd.DataFrame,
    target_column: str = 'temperature',
    models: Optional[List[ModelType]] = None,
    **kwargs
) -> Dict[str, Any]:
    """Run automated ML pipeline with default settings."""
    
    pipeline = create_ml_pipeline(
        target_column=target_column,
        models=models,
        **kwargs
    )
    
    return pipeline.run_pipeline(data)
