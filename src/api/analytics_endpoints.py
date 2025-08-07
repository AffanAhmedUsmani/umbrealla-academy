"""
Analytics API Endpoints
Provides REST API endpoints for weather analytics and forecasting.
"""

from fastapi import APIRouter, HTTPException, Query, Depends
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
import logging
from pydantic import BaseModel, Field

from ..analytics.analytics_orchestrator import get_analytics_orchestrator
from ..models.weather_models import LocationModel

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/analytics", tags=["analytics"])


# Request/Response Models
class AnalysisRequest(BaseModel):
    """Request model for weather analysis."""
    location: str = Field(..., description="Location identifier")
    target_variable: str = Field("temperature", description="Target variable for analysis")
    days_back: int = Field(30, ge=1, le=365, description="Number of days of historical data")


class ForecastRequest(BaseModel):
    """Request model for weather forecasting."""
    location: str = Field(..., description="Location identifier")
    model_type: str = Field("ensemble", description="Forecasting model type")
    target_variable: str = Field("temperature", description="Variable to forecast")
    forecast_horizon: int = Field(24, ge=1, le=168, description="Forecast horizon in hours")
    training_days: int = Field(30, ge=7, le=365, description="Days of training data")


class AnalysisResponse(BaseModel):
    """Response model for analysis results."""
    status: str
    location: str
    analysis_type: str
    results: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    timestamp: datetime


class ForecastResponse(BaseModel):
    """Response model for forecast results."""
    status: str
    location: str
    model_type: str
    forecast: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    timestamp: datetime


@router.get("/health")
async def health_check():
    """Check analytics service health."""
    try:
        orchestrator = await get_analytics_orchestrator()
        return {
            "status": "healthy",
            "service": "weather_analytics",
            "timestamp": datetime.utcnow().isoformat(),
            "components": {
                "orchestrator": orchestrator is not None,
                "feature_engineer": orchestrator.feature_engineer is not None if orchestrator else False,
                "statistical_analyzer": orchestrator.statistical_analyzer is not None if orchestrator else False,
                "forecasters": len(orchestrator.forecasters) if orchestrator else 0
            }
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=503, detail="Analytics service unavailable")


@router.post("/patterns", response_model=AnalysisResponse)
async def analyze_weather_patterns(request: AnalysisRequest):
    """
    Analyze weather patterns for a specific location.
    
    Performs comprehensive statistical analysis including:
    - Descriptive statistics
    - Stationarity tests
    - Normality tests
    - Autocorrelation analysis
    - Seasonal decomposition
    - Trend analysis
    - Outlier detection
    """
    try:
        orchestrator = await get_analytics_orchestrator()
        
        # Perform pattern analysis
        results = await orchestrator.analyze_weather_patterns(
            location=request.location,
            target_variable=request.target_variable,
            days_back=request.days_back
        )
        
        # Check for errors
        if 'error' in results:
            return AnalysisResponse(
                status="error",
                location=request.location,
                analysis_type="patterns",
                error=results['error'],
                timestamp=datetime.utcnow()
            )
        
        # Save results
        await orchestrator.save_analysis_results(
            analysis_type="patterns",
            location=request.location,
            results=results
        )
        
        return AnalysisResponse(
            status="success",
            location=request.location,
            analysis_type="patterns",
            results=results,
            timestamp=datetime.utcnow()
        )
        
    except Exception as e:
        logger.error(f"Pattern analysis failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Pattern analysis failed: {str(e)}"
        )


@router.post("/features/{location}")
async def generate_features(
    location: str,
    days_back: int = Query(30, ge=1, le=365, description="Days of historical data")
):
    """
    Generate engineered features for weather data.
    
    Creates features including:
    - Temporal features (hour, day, month, etc.)
    - Statistical features (rolling statistics)
    - Trend features
    - Seasonal features
    - Lag features
    - Fourier transform features
    """
    try:
        orchestrator = await get_analytics_orchestrator()
        
        # Generate features
        features = await orchestrator.generate_features(location, days_back)
        
        if features is None:
            raise HTTPException(
                status_code=404,
                detail=f"No data available for feature generation: {location}"
            )
        
        # Convert to dict for JSON response
        feature_data = {
            "location": location,
            "features": features.to_dict('records'),
            "feature_columns": list(features.columns),
            "n_samples": len(features),
            "n_features": len(features.columns),
            "generation_timestamp": datetime.utcnow().isoformat()
        }
        
        return feature_data
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Feature generation failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Feature generation failed: {str(e)}"
        )


@router.post("/forecast", response_model=ForecastResponse)
async def create_forecast(request: ForecastRequest):
    """
    Create weather forecast using specified model.
    
    Available models:
    - prophet: Facebook Prophet model
    - arima: ARIMA/SARIMA model
    - lstm: LSTM neural network
    - ensemble: Ensemble of multiple models
    """
    try:
        orchestrator = await get_analytics_orchestrator()
        
        # Create forecast
        forecast_results = await orchestrator.create_forecast(
            location=request.location,
            model_type=request.model_type,
            target_variable=request.target_variable,
            forecast_horizon=request.forecast_horizon,
            training_days=request.training_days
        )
        
        # Check for errors
        if 'error' in forecast_results:
            return ForecastResponse(
                status="error",
                location=request.location,
                model_type=request.model_type,
                error=forecast_results['error'],
                timestamp=datetime.utcnow()
            )
        
        # Save results
        await orchestrator.save_analysis_results(
            analysis_type="forecast",
            location=request.location,
            results=forecast_results
        )
        
        return ForecastResponse(
            status="success",
            location=request.location,
            model_type=request.model_type,
            forecast=forecast_results,
            timestamp=datetime.utcnow()
        )
        
    except Exception as e:
        logger.error(f"Forecast creation failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Forecast creation failed: {str(e)}"
        )


@router.get("/forecast/{location}")
async def get_latest_forecast(
    location: str,
    model_type: Optional[str] = Query(None, description="Filter by model type"),
    days_back: int = Query(1, ge=1, le=30, description="Days of forecast history")
):
    """Get latest forecast results for a location."""
    try:
        orchestrator = await get_analytics_orchestrator()
        
        # Get forecast history
        history = await orchestrator.get_analysis_history(
            location=location,
            analysis_type="forecast",
            days_back=days_back
        )
        
        # Filter by model type if specified
        if model_type:
            history = [h for h in history if h.get('results', {}).get('model_type') == model_type]
        
        return {
            "location": location,
            "forecasts": history,
            "count": len(history),
            "query_timestamp": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Failed to get forecast history: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get forecast history: {str(e)}"
        )


@router.post("/evaluate/{location}")
async def evaluate_models(
    location: str,
    target_variable: str = Query("temperature", description="Target variable"),
    training_days: int = Query(30, ge=7, le=365, description="Days of training data")
):
    """
    Evaluate and compare forecasting models.
    
    Compares performance of all available models using cross-validation
    and returns accuracy metrics for each model.
    """
    try:
        orchestrator = await get_analytics_orchestrator()
        
        # Evaluate models
        evaluation_results = await orchestrator.evaluate_models(
            location=location,
            target_variable=target_variable,
            training_days=training_days
        )
        
        # Check for errors
        if 'error' in evaluation_results:
            raise HTTPException(
                status_code=400,
                detail=evaluation_results['error']
            )
        
        # Save results
        await orchestrator.save_analysis_results(
            analysis_type="evaluation",
            location=location,
            results=evaluation_results
        )
        
        return evaluation_results
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Model evaluation failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Model evaluation failed: {str(e)}"
        )


@router.get("/models")
async def get_available_models():
    """Get list of available forecasting models."""
    try:
        orchestrator = await get_analytics_orchestrator()
        
        available_models = list(orchestrator.forecasters.keys()) if orchestrator.forecasters else []
        
        model_info = {}
        for model_name in available_models:
            model = orchestrator.forecasters[model_name]
            model_info[model_name] = {
                "type": model.model_type.value if hasattr(model, 'model_type') else model_name,
                "is_fitted": getattr(model, 'is_fitted', False),
                "description": _get_model_description(model_name)
            }
        
        return {
            "available_models": available_models,
            "model_details": model_info,
            "total_models": len(available_models)
        }
        
    except Exception as e:
        logger.error(f"Failed to get available models: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get available models: {str(e)}"
        )


def _get_model_description(model_name: str) -> str:
    """Get description for a model type."""
    descriptions = {
        "prophet": "Facebook Prophet - Good for data with strong seasonal patterns",
        "arima": "ARIMA/SARIMA - Traditional statistical time series model",
        "lstm": "LSTM Neural Network - Deep learning approach for complex patterns",
        "ensemble": "Ensemble Model - Combines multiple models for better accuracy"
    }
    return descriptions.get(model_name, f"{model_name} forecasting model")


@router.get("/history/{location}")
async def get_analysis_history(
    location: str,
    analysis_type: Optional[str] = Query(None, description="Filter by analysis type"),
    days_back: int = Query(7, ge=1, le=90, description="Days of history")
):
    """Get historical analysis results for a location."""
    try:
        orchestrator = await get_analytics_orchestrator()
        
        history = await orchestrator.get_analysis_history(
            location=location,
            analysis_type=analysis_type,
            days_back=days_back
        )
        
        return {
            "location": location,
            "analysis_type": analysis_type,
            "history": history,
            "count": len(history),
            "query_timestamp": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Failed to get analysis history: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get analysis history: {str(e)}"
        )


@router.delete("/cache")
async def clear_analysis_cache():
    """Clear the analysis cache."""
    try:
        orchestrator = await get_analytics_orchestrator()
        await orchestrator.cleanup_old_cache(max_age_hours=0)  # Clear all cache
        
        return {
            "status": "success",
            "message": "Analysis cache cleared",
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Failed to clear cache: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to clear cache: {str(e)}"
        )


@router.get("/statistics/{location}")
async def get_basic_statistics(
    location: str,
    days_back: int = Query(30, ge=1, le=365, description="Days of historical data")
):
    """Get basic descriptive statistics for weather data."""
    try:
        orchestrator = await get_analytics_orchestrator()
        
        # Get data
        end_time = datetime.utcnow()
        start_time = end_time - timedelta(days=days_back)
        
        data = await orchestrator.get_weather_data(location, start_time, end_time)
        
        if data is None or data.empty:
            raise HTTPException(
                status_code=404,
                detail=f"No data available for location: {location}"
            )
        
        # Calculate basic statistics
        if orchestrator.statistical_analyzer:
            stats = orchestrator.statistical_analyzer.descriptive_statistics(data)
            stats_dict = stats.to_dict('index') if hasattr(stats, 'to_dict') else {}
        else:
            # Fallback to basic pandas describe
            stats_dict = data.describe().to_dict()
        
        return {
            "location": location,
            "period": {
                "start": start_time.isoformat(),
                "end": end_time.isoformat(),
                "days": days_back
            },
            "statistics": stats_dict,
            "data_points": len(data),
            "variables": list(data.columns),
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get statistics: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get statistics: {str(e)}"
        )
