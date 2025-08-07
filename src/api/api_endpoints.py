"""
FastAPI endpoints for Step 2: Data Ingestion & API Integration
Exposes the weather data collection service via REST API.
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import asyncio
import logging

from config.settings import get_settings
from config.logging_config import setup_logging
from src.models.weather_models import (
    Location, WeatherReading, BatchWeatherData, 
    LocationResponse, WeatherResponse, ErrorResponse
)
from src.data_pipeline.collector_service import DataCollectionService
from src.data_pipeline.weather_api_client import WeatherAPIManager
from src.data_pipeline.data_validator import WeatherDataValidator, DataQualityMonitor
from src.analytics.analytics_orchestrator import get_analytics_orchestrator, shutdown_analytics

# Setup logging
setup_logging()
logger = logging.getLogger("weather.api")

# Load settings
settings = get_settings()

# Initialize FastAPI app
app = FastAPI(
    title="Weather Time-Series Data API",
    description="Step 2: Data Ingestion & API Integration",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global services (initialized on startup)
collector_service: Optional[DataCollectionService] = None
api_manager: Optional[WeatherAPIManager] = None
validator: Optional[WeatherDataValidator] = None
quality_monitor: Optional[DataQualityMonitor] = None


@app.on_event("startup")
async def startup_event():
    """Initialize services on startup."""
    global collector_service, api_manager, validator, quality_monitor
    
    logger.info("🚀 Starting Weather Data API...")
    
    try:
        # Initialize services
        api_manager = WeatherAPIManager()
        await api_manager.initialize_all()
        
        validator = WeatherDataValidator()
        quality_monitor = DataQualityMonitor()
        collector_service = DataCollectionService()
        
        logger.info("✅ Weather Data API started successfully")
        
    except Exception as e:
        logger.error(f"❌ Failed to start Weather Data API: {e}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup services on shutdown."""
    global collector_service, api_manager
    
    logger.info("🛑 Shutting down Weather Data API...")
    
    try:
        if api_manager:
            await api_manager.close_all()
        
        if collector_service:
            await collector_service.stop()
        
        logger.info("✅ Weather Data API shutdown complete")
        
    except Exception as e:
        logger.error(f"❌ Error during shutdown: {e}")


# Dependency to get services
async def get_collector_service() -> DataCollectionService:
    """Get the collector service dependency."""
    if collector_service is None:
        raise HTTPException(status_code=503, detail="Collection service not available")
    return collector_service


async def get_api_manager() -> WeatherAPIManager:
    """Get the API manager dependency."""
    if api_manager is None:
        raise HTTPException(status_code=503, detail="API manager not available")
    return api_manager


async def get_validator() -> WeatherDataValidator:
    """Get the validator dependency."""
    if validator is None:
        raise HTTPException(status_code=503, detail="Validator not available")
    return validator


async def get_quality_monitor() -> DataQualityMonitor:
    """Get the quality monitor dependency."""
    if quality_monitor is None:
        raise HTTPException(status_code=503, detail="Quality monitor not available")
    return quality_monitor


# Root endpoint
@app.get("/", response_model=Dict[str, Any])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Weather Time-Series Data API",
        "version": "1.0.0",
        "step": "2 - Data Ingestion & API Integration",
        "endpoints": {
            "health": "/health",
            "current_weather": "/weather/current",
            "batch_collection": "/weather/batch",
            "quality_analysis": "/quality/analysis",
            "service_stats": "/stats"
        },
        "documentation": {
            "swagger": "/docs",
            "redoc": "/redoc"
        }
    }


# Health check endpoint
@app.get("/health", response_model=Dict[str, Any])
async def health_check(
    collector: DataCollectionService = Depends(get_collector_service),
    api_mgr: WeatherAPIManager = Depends(get_api_manager)
):
    """Check the health of all services."""
    try:
        # Check collector service
        collector_health = await collector.health_check()
        
        # Check API manager
        available_clients = api_mgr.get_available_clients()
        api_health = {
            "status": "healthy" if available_clients else "degraded",
            "available_clients": available_clients,
            "client_count": len(available_clients)
        }
        
        # Overall health
        overall_status = "healthy" if (
            collector_health["status"] == "healthy" and 
            api_health["status"] in ["healthy", "degraded"]
        ) else "unhealthy"
        
        return {
            "status": overall_status,
            "timestamp": datetime.utcnow().isoformat(),
            "services": {
                "collector": collector_health,
                "api_manager": api_health
            }
        }
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=503, detail=f"Health check failed: {str(e)}")


# Current weather endpoint
@app.post("/weather/current", response_model=WeatherResponse)
async def get_current_weather(
    location: Location,
    source: Optional[str] = None,
    api_mgr: WeatherAPIManager = Depends(get_api_manager)
):
    """Get current weather for a specific location."""
    try:
        logger.info(f"Getting current weather for {location.name}")
        
        # Get weather data
        if source:
            # Use specific source
            response = await api_mgr.get_current_weather(location, preferred_source=source)
        else:
            # Use any available source
            response = await api_mgr.get_current_weather(location)
        
        if not response.success:
            raise HTTPException(
                status_code=503,
                detail=f"Failed to get weather data: {response.error}"
            )
        
        return WeatherResponse(
            success=True,
            data=response.data,
            message="Weather data retrieved successfully"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting current weather: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


# Batch collection endpoint
@app.post("/weather/batch", response_model=BatchWeatherData)
async def collect_batch_weather(
    locations: List[Location],
    min_quality_score: float = 0.7,
    max_concurrent: int = 5,
    collector: DataCollectionService = Depends(get_collector_service),
    validator: WeatherDataValidator = Depends(get_validator)
):
    """Collect weather data for multiple locations concurrently."""
    try:
        logger.info(f"Starting batch collection for {len(locations)} locations")
        
        # Collect data for all locations
        all_readings = []
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def collect_single(location: Location):
            async with semaphore:
                return await collector.collect_single_location(location)
        
        # Concurrent collection
        tasks = [collect_single(loc) for loc in locations]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Process results
        successful_collections = 0
        failed_collections = 0
        
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.warning(f"Collection failed for {locations[i].name}: {result}")
                failed_collections += 1
            elif result is not None:
                all_readings.append(result)
                successful_collections += 1
            else:
                failed_collections += 1
        
        # Validate readings
        valid_readings = validator.filter_valid_readings(
            all_readings, 
            min_quality_score=min_quality_score
        )
        
        # Calculate statistics
        collection_stats = {
            "total_locations": len(locations),
            "successful_collections": successful_collections,
            "failed_collections": failed_collections,
            "valid_readings": len(valid_readings),
            "filtered_readings": len(all_readings) - len(valid_readings),
            "success_rate": successful_collections / len(locations) if locations else 0,
            "quality_pass_rate": len(valid_readings) / len(all_readings) if all_readings else 0
        }
        
        logger.info(
            f"Batch collection complete: {successful_collections}/{len(locations)} successful, "
            f"{len(valid_readings)} valid readings"
        )
        
        return BatchWeatherData(
            readings=valid_readings,
            collection_timestamp=datetime.utcnow(),
            source="batch_collection",
            metadata={
                "collection_stats": collection_stats,
                "min_quality_score": min_quality_score,
                "max_concurrent": max_concurrent
            }
        )
        
    except Exception as e:
        logger.error(f"Batch collection failed: {e}")
        raise HTTPException(status_code=500, detail=f"Batch collection failed: {str(e)}")


# Quality analysis endpoint
@app.post("/quality/analysis", response_model=Dict[str, Any])
async def analyze_data_quality(
    readings: List[WeatherReading],
    quality_monitor: DataQualityMonitor = Depends(get_quality_monitor)
):
    """Analyze the quality of weather data readings."""
    try:
        logger.info(f"Analyzing quality of {len(readings)} readings")
        
        # Perform quality analysis
        quality_analysis = quality_monitor.analyze_batch_quality(readings)
        
        # Get recent quality trends
        quality_trends = quality_monitor.get_quality_trends(hours=24)
        
        return {
            "analysis": quality_analysis,
            "trends": quality_trends,
            "analysis_timestamp": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Quality analysis failed: {e}")
        raise HTTPException(status_code=500, detail=f"Quality analysis failed: {str(e)}")


# Service statistics endpoint
@app.get("/stats", response_model=Dict[str, Any])
async def get_service_stats(
    collector: DataCollectionService = Depends(get_collector_service),
    api_mgr: WeatherAPIManager = Depends(get_api_manager),
    quality_monitor: DataQualityMonitor = Depends(get_quality_monitor)
):
    """Get comprehensive service statistics."""
    try:
        # Collector stats
        collector_stats = collector.get_stats()
        
        # API manager stats
        api_stats = {
            "available_clients": api_mgr.get_available_clients(),
            "client_count": len(api_mgr.get_available_clients())
        }
        
        # Quality trends
        quality_trends = quality_monitor.get_quality_trends(hours=1)
        
        return {
            "collector": collector_stats,
            "api_manager": api_stats,
            "quality": quality_trends,
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Failed to get service stats: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}")


# Background task endpoint
@app.post("/tasks/start-collection", response_model=Dict[str, Any])
async def start_background_collection(
    locations: List[Location],
    interval_minutes: int = 15,
    background_tasks: BackgroundTasks = BackgroundTasks(),
    collector: DataCollectionService = Depends(get_collector_service)
):
    """Start background collection task for specified locations."""
    try:
        logger.info(f"Starting background collection for {len(locations)} locations")
        
        # Add locations to collector
        for location in locations:
            collector.add_location(location)
        
        # Start continuous collection (this would be enhanced in production)
        background_tasks.add_task(
            _run_background_collection,
            collector,
            interval_minutes
        )
        
        return {
            "message": "Background collection started",
            "locations": len(locations),
            "interval_minutes": interval_minutes,
            "started_at": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Failed to start background collection: {e}")
        raise HTTPException(
            status_code=500, 
            detail=f"Failed to start background collection: {str(e)}"
        )


async def _run_background_collection(
    collector: DataCollectionService,
    interval_minutes: int
):
    """Background task for continuous data collection."""
    try:
        while True:
            logger.info("Running background collection cycle")
            
            # This is a simplified version - in production, this would be more sophisticated
            stats = collector.get_stats()
            if stats["locations_count"] > 0:
                logger.info(f"Background collection cycle complete")
            
            # Wait for next cycle
            await asyncio.sleep(interval_minutes * 60)
            
    except Exception as e:
        logger.error(f"Background collection task failed: {e}")


# Error handler
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc),
            "timestamp": datetime.utcnow().isoformat()
        }
    )


if __name__ == "__main__":
    import uvicorn
    
    print("🌤️  Starting Weather Data API...")
    print("Step 2: Data Ingestion & API Integration")
    print("=" * 50)
    print(f"Docs: http://localhost:{settings.api.port}/docs")
    print(f"Health: http://localhost:{settings.api.port}/health")
    
    uvicorn.run(
        "api_endpoints:app",
        host=settings.api.host,
        port=settings.api.port,
        reload=settings.api.debug,
        log_level="info"
    )
