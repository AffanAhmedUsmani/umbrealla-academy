"""
Main application entry point for the Weather Time-Series System.
Orchestrates all services and provides centralized application startup.
"""

import asyncio
import sys
from pathlib import Path
import signal
from typing import Dict, Any
import uvicorn

# Add src to path for imports
sys.path.append(str(Path(__file__).parent))

from config.settings import get_settings
from config.logging_config import setup_logging, get_logger
from src.utils.health_check import HealthChecker
from src.utils.startup import StartupManager


class WeatherTimeSeriesSystem:
    """Main application class for the Weather Time-Series System."""
    
    def __init__(self):
        """Initialize the application."""
        self.settings = get_settings()
        
        # Setup logging
        setup_logging(
            log_level=self.settings.log_level,
            log_dir="logs",
            enable_json=self.settings.environment.value == "production"
        )
        
        self.logger = get_logger("weather.main")
        self.logger.info("Initializing Weather Time-Series System...")
        
        # Initialize components
        self.health_checker = HealthChecker()
        self.startup_manager = StartupManager()
        self.services = {}
        
        # Setup signal handlers
        self._setup_signal_handlers()
    
    def _setup_signal_handlers(self):
        """Setup signal handlers for graceful shutdown."""
        def signal_handler(signum, frame):
            self.logger.info(f"Received signal {signum}. Initiating graceful shutdown...")
            asyncio.create_task(self.shutdown())
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
    
    async def startup(self):
        """Start all application services."""
        self.logger.info("Starting Weather Time-Series System...")
        
        try:
            # Check system requirements
            await self._check_system_requirements()
            
            # Initialize database connections
            await self._initialize_databases()
            
            # Start data collection service
            if self.settings.data_collection:
                await self._start_data_collection()
            
            # Start ML service
            if self.settings.enable_ml_predictions:
                await self._start_ml_service()
            
            # Start API service
            await self._start_api_service()
            
            self.logger.info("All services started successfully!")
            
        except Exception as e:
            self.logger.error(f"Failed to start application: {str(e)}")
            await self.shutdown()
            raise
    
    async def _check_system_requirements(self):
        """Check if all system requirements are met."""
        self.logger.info("Checking system requirements...")
        
        # Check if required services are available
        checks = {
            "influxdb": self.health_checker.check_influxdb(),
            "redis": self.health_checker.check_redis(),
            "postgres": self.health_checker.check_postgres()
        }
        
        for service, check in checks.items():
            if not await check:
                raise RuntimeError(f"Required service {service} is not available")
        
        self.logger.info("All system requirements met")
    
    async def _initialize_databases(self):
        """Initialize database connections and schemas."""
        self.logger.info("Initializing database connections...")
        
        # Initialize InfluxDB
        from src.database.influxdb_client import InfluxDBClient
        influx_client = InfluxDBClient()
        await influx_client.initialize()
        self.services['influxdb'] = influx_client
        
        # Initialize PostgreSQL
        from src.database.postgres_client import PostgreSQLClient
        postgres_client = PostgreSQLClient()
        await postgres_client.initialize()
        self.services['postgres'] = postgres_client
        
        # Initialize Redis
        from src.database.redis_client import RedisClient
        redis_client = RedisClient()
        await redis_client.initialize()
        self.services['redis'] = redis_client
        
        self.logger.info("Database connections initialized")
    
    async def _start_data_collection(self):
        """Start the data collection service."""
        self.logger.info("Starting data collection service...")
        
        from src.data_pipeline.collector_service import CollectorService
        collector = CollectorService()
        await collector.start()
        self.services['collector'] = collector
        
        self.logger.info("Data collection service started")
    
    async def _start_ml_service(self):
        """Start the machine learning service."""
        self.logger.info("Starting ML prediction service...")
        
        from src.models.prediction_service import PredictionService
        ml_service = PredictionService()
        await ml_service.start()
        self.services['ml_service'] = ml_service
        
        self.logger.info("ML prediction service started")
    
    async def _start_api_service(self):
        """Start the FastAPI service."""
        self.logger.info("Starting API service...")
        
        from src.api.main import create_app
        app = create_app()
        self.services['api'] = app
        
        # Start API server
        config = uvicorn.Config(
            app,
            host=self.settings.api.host,
            port=self.settings.api.port,
            log_level=self.settings.log_level.lower(),
            reload=self.settings.api.reload and self.settings.debug
        )
        
        server = uvicorn.Server(config)
        self.services['api_server'] = server
        
        # Start server in background
        asyncio.create_task(server.serve())
        
        self.logger.info(f"API service started on {self.settings.api.host}:{self.settings.api.port}")
    
    async def shutdown(self):
        """Gracefully shutdown all services."""
        self.logger.info("Shutting down Weather Time-Series System...")
        
        # Stop all services
        for service_name, service in self.services.items():
            try:
                if hasattr(service, 'stop'):
                    await service.stop()
                elif hasattr(service, 'close'):
                    await service.close()
                self.logger.info(f"Service {service_name} stopped")
            except Exception as e:
                self.logger.error(f"Error stopping service {service_name}: {str(e)}")
        
        self.logger.info("Shutdown complete")
    
    async def run(self):
        """Run the application."""
        try:
            await self.startup()
            
            # Keep the application running
            while True:
                await asyncio.sleep(1)
                
        except KeyboardInterrupt:
            self.logger.info("Received keyboard interrupt")
        except Exception as e:
            self.logger.error(f"Application error: {str(e)}")
        finally:
            await self.shutdown()


def main():
    """Main entry point."""
    print("🌤️  Weather Time-Series Monitoring System")
    print("=" * 50)
    
    # Create and run application
    app = WeatherTimeSeriesSystem()
    
    try:
        asyncio.run(app.run())
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    except Exception as e:
        print(f"❌ Application failed to start: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
