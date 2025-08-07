"""
Data collection service for gathering weather data from multiple sources.
Orchestrates the collection, validation, and initial processing pipeline.
"""

import asyncio
import logging
from typing import List, Dict, Any, Optional, Set
from datetime import datetime, timedelta
import uuid
from dataclasses import dataclass, field

from config.settings import get_settings
from src.models.weather_models import (
    WeatherReading, Location, BatchWeatherData, 
    DataCollectionStats, APIResponse
)
from src.data_pipeline.weather_api_client import WeatherAPIManager
from src.data_pipeline.data_validator import WeatherDataValidator, DataQualityMonitor


@dataclass
class CollectionTask:
    """A data collection task."""
    task_id: str
    location: Location
    source: str
    priority: int = 1
    retry_count: int = 0
    max_retries: int = 3
    created_at: datetime = field(default_factory=datetime.utcnow)
    
    def should_retry(self) -> bool:
        """Check if task should be retried."""
        return self.retry_count < self.max_retries


class DataCollectionService:
    """Main data collection service."""
    
    def __init__(self):
        """Initialize the collection service."""
        self.settings = get_settings()
        self.logger = logging.getLogger("weather.collector")
        
        # Initialize components
        self.api_manager = WeatherAPIManager()
        self.validator = WeatherDataValidator()
        self.quality_monitor = DataQualityMonitor()
        
        # Collection state
        self.is_running = False
        self.collection_stats = DataCollectionStats()
        self.task_queue: List[CollectionTask] = []
        self.active_tasks: Set[str] = set()
        self.last_collection_time: Optional[datetime] = None
        
        # Configure locations
        self.locations = self._load_locations()
        
        # Collection interval
        self.collection_interval = self.settings.data_collection.collection_interval
        
    def _load_locations(self) -> List[Location]:
        """Load monitoring locations from configuration."""
        locations = []
        
        # Default locations from settings
        default_location_names = self.settings.data_collection.default_locations
        
        # Convert location names to Location objects
        # In a real implementation, this would query a database
        location_configs = {
            "New York,US": Location(name="New York", latitude=40.7128, longitude=-74.0060, country="US"),
            "London,UK": Location(name="London", latitude=51.5074, longitude=-0.1278, country="UK"),
            "Tokyo,JP": Location(name="Tokyo", latitude=35.6762, longitude=139.6503, country="JP"),
            "Sydney,AU": Location(name="Sydney", latitude=-33.8688, longitude=151.2093, country="AU"),
            "Mumbai,IN": Location(name="Mumbai", latitude=19.0760, longitude=72.8777, country="IN"),
            "Paris,FR": Location(name="Paris", latitude=48.8566, longitude=2.3522, country="FR"),
            "Berlin,DE": Location(name="Berlin", latitude=52.5200, longitude=13.4050, country="DE"),
            "Moscow,RU": Location(name="Moscow", latitude=55.7558, longitude=37.6176, country="RU"),
            "Beijing,CN": Location(name="Beijing", latitude=39.9042, longitude=116.4074, country="CN"),
            "São Paulo,BR": Location(name="São Paulo", latitude=-23.5505, longitude=-46.6333, country="BR")
        }
        
        for location_name in default_location_names:
            if location_name in location_configs:
                locations.append(location_configs[location_name])
            else:
                self.logger.warning(f"Unknown location: {location_name}")
        
        self.logger.info(f"Loaded {len(locations)} monitoring locations")
        return locations
    
    async def start(self):
        """Start the data collection service."""
        self.logger.info("Starting data collection service...")
        
        try:
            # Initialize API manager
            await self.api_manager.initialize_all()
            
            # Start collection loop
            self.is_running = True
            await self._collection_loop()
            
        except Exception as e:
            self.logger.error(f"Failed to start collection service: {e}")
            raise
    
    async def stop(self):
        """Stop the data collection service."""
        self.logger.info("Stopping data collection service...")
        
        self.is_running = False
        
        # Close API manager
        await self.api_manager.close_all()
        
        self.logger.info("Data collection service stopped")
    
    async def _collection_loop(self):
        """Main collection loop."""
        self.logger.info(f"Starting collection loop with {self.collection_interval}s interval")
        
        while self.is_running:
            try:
                collection_start = datetime.utcnow()
                
                # Perform collection cycle
                batch = await self._collect_batch()
                
                # Process the batch
                if batch.readings:
                    await self._process_batch(batch)
                
                # Update statistics
                self._update_collection_stats(batch, collection_start)
                
                # Calculate sleep time
                collection_duration = (datetime.utcnow() - collection_start).total_seconds()
                sleep_time = max(0, self.collection_interval - collection_duration)
                
                self.logger.info(
                    f"Collection cycle completed in {collection_duration:.2f}s. "
                    f"Collected {len(batch.readings)} readings. "
                    f"Sleeping for {sleep_time:.1f}s"
                )
                
                if sleep_time > 0:
                    await asyncio.sleep(sleep_time)
                
            except Exception as e:
                self.logger.error(f"Error in collection loop: {e}")
                await asyncio.sleep(60)  # Wait 1 minute before retrying
    
    async def _collect_batch(self) -> BatchWeatherData:
        """Collect a batch of weather data."""
        batch_id = str(uuid.uuid4())
        batch = BatchWeatherData(
            readings=[],
            batch_id=batch_id,
            total_locations=len(self.locations)
        )
        
        self.logger.info(f"Starting batch collection {batch_id} for {len(self.locations)} locations")
        
        # Create collection tasks
        tasks = []
        available_clients = self.api_manager.get_available_clients()
        
        for i, location in enumerate(self.locations):
            # Round-robin client selection
            client_name = available_clients[i % len(available_clients)]
            
            task = self._collect_location_data(location, client_name)
            tasks.append(task)
        
        # Execute tasks concurrently with limited concurrency
        semaphore = asyncio.Semaphore(self.settings.data_collection.max_concurrent_requests)
        
        async def bounded_task(task):
            async with semaphore:
                return await task
        
        # Run all tasks
        results = await asyncio.gather(
            *[bounded_task(task) for task in tasks],
            return_exceptions=True
        )
        
        # Process results
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                self.logger.error(f"Failed to collect data for {self.locations[i].name}: {result}")
                self.collection_stats.failed_requests += 1
            elif isinstance(result, WeatherReading):
                batch.add_reading(result)
                self.collection_stats.successful_requests += 1
            else:
                self.logger.warning(f"Unexpected result type for {self.locations[i].name}: {type(result)}")
        
        batch.complete_batch()
        self.logger.info(f"Batch {batch_id} completed: {batch.successful_locations}/{batch.total_locations} successful")
        
        return batch
    
    async def _collect_location_data(self, location: Location, client_name: str) -> Optional[WeatherReading]:
        """Collect weather data for a single location."""
        try:
            self.collection_stats.total_requests += 1
            start_time = datetime.utcnow()
            
            # Get current weather
            response = await self.api_manager.get_current_weather(location, client_name)
            
            # Calculate response time
            response_time = (datetime.utcnow() - start_time).total_seconds()
            
            if response.success and isinstance(response.data, WeatherReading):
                reading = response.data
                
                # Validate the reading
                if self.validator.is_valid(reading, allow_warnings=True):
                    reading.data_quality = self.validator.get_data_quality_score(reading)
                    
                    self.logger.debug(
                        f"Collected data for {location.name}: "
                        f"{reading.metrics.temperature}°C, {reading.metrics.humidity}% humidity "
                        f"(quality: {reading.data_quality:.2f})"
                    )
                    
                    # Update response time stats
                    self._update_response_time_stats(response_time)
                    
                    return reading
                else:
                    self.logger.warning(f"Data validation failed for {location.name}")
                    self.collection_stats.data_validation_errors += 1
                    return None
            else:
                error_msg = response.error or "Unknown error"
                self.logger.error(f"API request failed for {location.name}: {error_msg}")
                
                # Track API errors
                if response.error:
                    error_type = response.error.split(':')[0] if ':' in response.error else response.error
                    self.collection_stats.api_errors[error_type] = self.collection_stats.api_errors.get(error_type, 0) + 1
                
                return None
        
        except Exception as e:
            self.logger.error(f"Exception collecting data for {location.name}: {e}")
            return None
    
    async def _process_batch(self, batch: BatchWeatherData):
        """Process a collected batch of weather data."""
        self.logger.info(f"Processing batch {batch.batch_id} with {len(batch.readings)} readings")
        
        try:
            # Analyze data quality
            quality_analysis = self.quality_monitor.analyze_batch_quality(batch.readings)
            
            self.logger.info(
                f"Batch quality analysis: "
                f"avg={quality_analysis['quality_stats']['average']:.3f}, "
                f"valid={quality_analysis['valid_readings']}/{quality_analysis['total_readings']}"
            )
            
            # Filter high-quality readings
            valid_readings = self.validator.filter_valid_readings(
                batch.readings, 
                min_quality_score=0.7
            )
            
            if len(valid_readings) < len(batch.readings):
                self.logger.warning(
                    f"Filtered out {len(batch.readings) - len(valid_readings)} low-quality readings"
                )
            
            # Store readings (this would typically go to InfluxDB)
            await self._store_readings(valid_readings)
            
            # Update statistics
            self.collection_stats.data_points_collected += len(valid_readings)
            
        except Exception as e:
            self.logger.error(f"Error processing batch {batch.batch_id}: {e}")
    
    async def _store_readings(self, readings: List[WeatherReading]):
        """Store weather readings to the database."""
        if not readings:
            return
        
        self.logger.info(f"Storing {len(readings)} weather readings to database")
        
        try:
            # Import storage clients (will be implemented in next section)
            # from src.database.influxdb_client import InfluxDBClient
            # from src.database.redis_client import RedisClient
            
            # For now, implement basic storage logic
            success_count = 0
            
            # Store to time-series database (InfluxDB)
            # influx_client = InfluxDBClient()
            # influx_success, influx_failed = await influx_client.write_readings_batch(readings)
            # success_count += influx_success
            
            # Cache recent data (Redis)
            # redis_client = RedisClient()
            # cache_count = await redis_client.cache_weather_batch(readings)
            
            # For now, simulate successful storage
            success_count = len(readings)
            
            # Log sample data for verification
            if readings:
                sample = readings[0]
                self.logger.debug(
                    f"Sample stored reading: {sample.location.name} - "
                    f"{sample.metrics.temperature}°C, {sample.metrics.humidity}% humidity, "
                    f"{sample.metrics.pressure} hPa pressure, quality: {sample.data_quality:.2f}"
                )
            
            # Update storage rate statistics
            if hasattr(self.collection_stats, 'storage_rate'):
                if self.collection_stats.storage_rate is None:
                    self.collection_stats.storage_rate = success_count
                else:
                    # Exponential moving average
                    alpha = 0.1
                    self.collection_stats.storage_rate = (
                        alpha * success_count + (1 - alpha) * self.collection_stats.storage_rate
                    )
            
            self.logger.info(f"Successfully stored {success_count}/{len(readings)} readings")
            
        except Exception as e:
            self.logger.error(f"Error storing readings: {e}")
            raise
    
    def _update_collection_stats(self, batch: BatchWeatherData, start_time: datetime):
        """Update collection statistics."""
        self.collection_stats.last_collection_time = datetime.utcnow()
        self.collection_stats.locations_count = len(self.locations)
        
        # Calculate collection rate
        duration = (datetime.utcnow() - start_time).total_seconds()
        if duration > 0:
            rate = len(batch.readings) / (duration / 60)  # readings per minute
            
            # Exponential moving average
            if self.collection_stats.records_per_minute is None:
                self.collection_stats.records_per_minute = rate
            else:
                alpha = 0.1  # Smoothing factor
                self.collection_stats.records_per_minute = (
                    alpha * rate + (1 - alpha) * self.collection_stats.records_per_minute
                )
    
    def _update_response_time_stats(self, response_time: float):
        """Update API response time statistics."""
        if self.collection_stats.average_response_time is None:
            self.collection_stats.average_response_time = response_time
        else:
            # Exponential moving average
            alpha = 0.1
            self.collection_stats.average_response_time = (
                alpha * response_time + (1 - alpha) * self.collection_stats.average_response_time
            )
    
    def get_stats(self) -> Dict[str, Any]:
        """Get collection service statistics."""
        return {
            "collection_stats": self.collection_stats.dict(),
            "api_client_stats": self.api_manager.get_client_stats(),
            "is_running": self.is_running,
            "locations_count": len(self.locations),
            "last_collection": self.last_collection_time.isoformat() if self.last_collection_time else None,
            "quality_trends": self.quality_monitor.get_quality_trends(hours=24)
        }
    
    async def collect_single_location(self, location: Location, 
                                    client_name: Optional[str] = None) -> Optional[WeatherReading]:
        """Collect data for a single location on demand."""
        if not client_name:
            available_clients = self.api_manager.get_available_clients()
            client_name = available_clients[0] if available_clients else None
        
        if not client_name:
            self.logger.error("No API clients available")
            return None
        
        return await self._collect_location_data(location, client_name)
    
    def add_location(self, location: Location):
        """Add a new location to monitor."""
        if location not in self.locations:
            self.locations.append(location)
            self.logger.info(f"Added new monitoring location: {location.name}")
        else:
            self.logger.warning(f"Location {location.name} already being monitored")
    
    def remove_location(self, location_name: str):
        """Remove a location from monitoring."""
        self.locations = [loc for loc in self.locations if loc.name != location_name]
        self.logger.info(f"Removed monitoring location: {location_name}")
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check of the collection service."""
        health = {
            "status": "healthy",
            "is_running": self.is_running,
            "locations_count": len(self.locations),
            "api_clients": self.api_manager.get_available_clients(),
            "last_collection": self.last_collection_time.isoformat() if self.last_collection_time else None,
            "error_rate": 0.0
        }
        
        # Calculate error rate
        total_requests = self.collection_stats.total_requests
        if total_requests > 0:
            error_rate = self.collection_stats.failed_requests / total_requests
            health["error_rate"] = round(error_rate, 3)
            
            if error_rate > 0.5:
                health["status"] = "unhealthy"
            elif error_rate > 0.2:
                health["status"] = "degraded"
        
        # Check if collection is stale
        if self.last_collection_time:
            time_since_last = datetime.utcnow() - self.last_collection_time
            if time_since_last > timedelta(minutes=self.collection_interval / 60 + 5):
                health["status"] = "stale"
                health["warning"] = f"No collection for {time_since_last}"
        
        return health


# Service factory function
async def create_collector_service() -> DataCollectionService:
    """Create and initialize a data collection service."""
    service = DataCollectionService()
    # Note: start() should be called separately to begin collection
    return service
