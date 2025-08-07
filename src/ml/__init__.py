"""
Machine Learning Module
Advanced ML capabilities for weather time-series prediction and analysis.

Step 5: Machine Learning & Advanced Analytics
- Automated model training pipeline
- Advanced forecasting algorithms (LSTM, Prophet, XGBoost)
- Feature selection optimization
- Model performance monitoring
- Real-time prediction accuracy tracking
- Ensemble methods and model stacking
- Hyperparameter optimization
- Model deployment utilities
"""

# Version info
__version__ = "1.0.0"

# ML components
try:
    from .model_trainer import ModelTrainer, TrainingConfig
    MODEL_TRAINER_AVAILABLE = True
except ImportError as e:
    print(f"Model trainer not available: {e}")
    MODEL_TRAINER_AVAILABLE = False

try:
    from .advanced_models import AdvancedForecaster, ModelType as AdvancedModelType
    ADVANCED_MODELS_AVAILABLE = True
except ImportError as e:
    print(f"Advanced models not available: {e}")
    ADVANCED_MODELS_AVAILABLE = False

try:
    from .feature_selector import FeatureSelector, SelectionMethod
    FEATURE_SELECTOR_AVAILABLE = True
except ImportError as e:
    print(f"Feature selector not available: {e}")
    FEATURE_SELECTOR_AVAILABLE = False

try:
    from .model_pipeline import MLPipeline, PipelineConfig
    ML_PIPELINE_AVAILABLE = True
except ImportError as e:
    print(f"ML pipeline not available: {e}")
    ML_PIPELINE_AVAILABLE = False

try:
    from .model_monitoring import ModelMonitor, PerformanceTracker
    MODEL_MONITORING_AVAILABLE = True
except ImportError as e:
    print(f"Model monitoring not available: {e}")
    MODEL_MONITORING_AVAILABLE = False

try:
    from .ensemble_methods import EnsembleForecaster, EnsembleMethod
    ENSEMBLE_AVAILABLE = True
except ImportError as e:
    print(f"Ensemble methods not available: {e}")
    ENSEMBLE_AVAILABLE = False

# Convenience imports
__all__ = [
    'ModelTrainer',
    'TrainingConfig',
    'AdvancedForecaster',
    'AdvancedModelType',
    'FeatureSelector',
    'SelectionMethod',
    'MLPipeline',
    'PipelineConfig',
    'ModelMonitor',
    'PerformanceTracker',
    'EnsembleForecaster',
    'EnsembleMethod'
]

def get_ml_status():
    """Get status of ML components."""
    return {
        'model_trainer': MODEL_TRAINER_AVAILABLE,
        'advanced_models': ADVANCED_MODELS_AVAILABLE,
        'feature_selector': FEATURE_SELECTOR_AVAILABLE,
        'ml_pipeline': ML_PIPELINE_AVAILABLE,
        'model_monitoring': MODEL_MONITORING_AVAILABLE,
        'ensemble_methods': ENSEMBLE_AVAILABLE
    }

def print_ml_info():
    """Print ML module information."""
    print("🤖 Weather ML Module")
    print("=" * 40)
    print(f"Version: {__version__}")
    print("Components:")
    
    status = get_ml_status()
    for component, available in status.items():
        status_icon = "✅" if available else "❌"
        print(f"  {status_icon} {component.replace('_', ' ').title()}")
    
    print("\nFeatures:")
    print("  • Advanced forecasting models")
    print("  • Automated training pipeline")
    print("  • Feature selection optimization")
    print("  • Model performance monitoring")
    print("  • Ensemble methods")
    print("  • Hyperparameter tuning")
    
    if not all(status.values()):
        print("\n💡 Missing dependencies? Run:")
        print("   python setup_step5.py")
