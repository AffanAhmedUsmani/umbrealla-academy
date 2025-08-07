"""
InfluxDB client for time-series weather data storage.
Handles efficient storage and retrieval of weather measurements.
"""

import asyncio
import logging
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
import json

try:
    from influxdb_client import InfluxDBClient as InfluxClient
    from influxdb_client.client.write_api import SYNCHRONOUS
    from influxdb_client import Point, QueryOptions
    from influxdb_client.client.exceptions import InfluxDBError
except ImportError:
    # Fallback for when influxdb-client is not available
    InfluxClient = None
    SYNCHRONOUS = None
    Point = None
    QueryOptions = None
    InfluxDBError = Exception

from config.settings import get_settings
from src.models.weather_models import WeatherReading, Location


class InfluxDBClient:
    """InfluxDB client for weather time-series data."""
    
    def __init__(self):
        """Initialize InfluxDB client."""
        self.settings = get_settings()
        self.logger = logging.getLogger("weather.influxdb")
        
        self.client: Optional[InfluxClient] = None
        self.write_api = None
        self.query_api = None
        
        # Configuration
        self.url = self.settings.database.influxdb_url
        self.token = self.settings.database.influxdb_token
        self.org = self.settings.database.influxdb_org
        self.bucket = self.settings.database.influxdb_bucket
        
        # Connection state
        self.is_connected = False
        self.last_write_time: Optional[datetime] = None
        self.write_count = 0
        self.error_count = 0
    
    async def initialize(self):
        """Initialize the InfluxDB connection."""
        if InfluxClient is None:
            raise ImportError("influxdb-client package is required")
        
        try:
            self.client = InfluxClient(
                url=self.url,
                token=self.token,
                org=self.org,
                timeout=10000  # 10 second timeout
            )
            
            # Test connection
            await self._test_connection()
            
            # Initialize APIs
            self.write_api = self.client.write_api(write_options=SYNCHRONOUS)
            self.query_api = self.client.query_api()
            
            # Ensure bucket exists
            await self._ensure_bucket_exists()
            
            self.is_connected = True
            self.logger.info("InfluxDB client initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize InfluxDB client: {e}")
            raise
    
    async def close(self):
        """Close the InfluxDB connection."""
        if self.client:
            try:
                self.client.close()
                self.is_connected = False
                self.logger.info("InfluxDB client closed")
            except Exception as e:
                self.logger.error(f"Error closing InfluxDB client: {e}")
    
    async def _test_connection(self):
        """Test the InfluxDB connection."""
        try:
            # Simple ping operation
            health = self.client.health()
            if health.status != "pass":
                raise ConnectionError(f"InfluxDB health check failed: {health.message}")
            
            self.logger.info("InfluxDB connection test successful")
        except Exception as e:
            self.logger.error(f"InfluxDB connection test failed: {e}")
            raise
    
    async def _ensure_bucket_exists(self):
        """Ensure the weather data bucket exists."""
        try:
            buckets_api = self.client.buckets_api()
            
            # Check if bucket exists
            buckets = buckets_api.find_buckets()
            bucket_names = [bucket.name for bucket in buckets.buckets] if buckets.buckets else []
            
            if self.bucket not in bucket_names:
                # Create bucket
                bucket_obj = buckets_api.create_bucket(
                    bucket_name=self.bucket,
                    org=self.org,
                    retention_rules=[
                        {"type": "expire", "everySeconds": 86400 * 365}  # 1 year retention
                    ]
                )
                self.logger.info(f"Created InfluxDB bucket: {self.bucket}")
            else:
                self.logger.info(f"InfluxDB bucket exists: {self.bucket}")
                
        except Exception as e:
            self.logger.warning(f"Could not verify/create bucket: {e}")
    
    def _reading_to_point(self, reading: WeatherReading) -> Point:
        """Convert WeatherReading to InfluxDB Point."""
        point = Point("weather") \
            .time(reading.timestamp) \
            .tag("location", reading.location.name) \
            .tag("country", reading.location.country or "unknown") \
            .tag("source", reading.source) \
            .tag("condition", reading.condition.value)
        
        # Add location coordinates
        point = point.field("latitude", reading.location.latitude) \
                    .field("longitude", reading.location.longitude)
        
        # Add weather metrics
        metrics = reading.metrics
        point = point.field("temperature", metrics.temperature) \
                    .field("humidity", metrics.humidity) \
                    .field("pressure", metrics.pressure)
        
        if metrics.feels_like is not None:
            point = point.field("feels_like", metrics.feels_like)
        if metrics.visibility is not None:
            point = point.field("visibility", metrics.visibility)
        if metrics.uv_index is not None:
            point = point.field("uv_index", metrics.uv_index)
        if metrics.dew_point is not None:
            point = point.field("dew_point", metrics.dew_point)
        
        # Add wind data
        if reading.wind:
            wind = reading.wind
            point = point.field("wind_speed", wind.speed)
            
            if wind.degree is not None:
                point = point.field("wind_direction", wind.degree)
            if wind.gust is not None:
                point = point.field("wind_gust", wind.gust)
            if wind.direction is not None:
                point = point.tag("wind_direction_text", wind.direction.value)
        
        # Add precipitation data
        if reading.precipitation:
            precip = reading.precipitation
            if precip.amount_1h is not None:
                point = point.field("precipitation_1h", precip.amount_1h)
            if precip.amount_3h is not None:
                point = point.field("precipitation_3h", precip.amount_3h)
            if precip.amount_24h is not None:
                point = point.field("precipitation_24h", precip.amount_24h)
            if precip.probability is not None:
                point = point.field("precipitation_probability", precip.probability)
        
        # Add cloud data
        if reading.clouds:
            clouds = reading.clouds
            if clouds.coverage is not None:
                point = point.field("cloud_coverage", clouds.coverage)
            if clouds.low is not None:
                point = point.field("cloud_low", clouds.low)
            if clouds.mid is not None:
                point = point.field("cloud_mid", clouds.mid)
            if clouds.high is not None:
                point = point.field("cloud_high", clouds.high)
        
        # Add metadata
        if reading.data_quality is not None:
            point = point.field("data_quality", reading.data_quality)
        
        point = point.field("collection_time", reading.collection_time.timestamp())
        
        return point
    
    async def write_reading(self, reading: WeatherReading) -> bool:
        """Write a single weather reading to InfluxDB."""
        if not self.is_connected:
            self.logger.error("InfluxDB client not connected")
            return False
        
        try:
            point = self._reading_to_point(reading)
            self.write_api.write(bucket=self.bucket, org=self.org, record=point)
            
            self.write_count += 1
            self.last_write_time = datetime.utcnow()
            
            self.logger.debug(f"Written reading for {reading.location.name} to InfluxDB")
            return True
            
        except InfluxDBError as e:
            self.error_count += 1
            self.logger.error(f"InfluxDB write error: {e}")
            return False
        except Exception as e:
            self.error_count += 1
            self.logger.error(f"Error writing to InfluxDB: {e}")
            return False
    
    async def write_readings_batch(self, readings: List[WeatherReading]) -> Tuple[int, int]:
        """Write a batch of weather readings to InfluxDB."""
        if not self.is_connected:
            self.logger.error("InfluxDB client not connected")
            return 0, len(readings)
        
        if not readings:
            return 0, 0
        
        try:
            points = [self._reading_to_point(reading) for reading in readings]
            
            self.write_api.write(bucket=self.bucket, org=self.org, record=points)
            
            self.write_count += len(readings)
            self.last_write_time = datetime.utcnow()
            
            self.logger.info(f"Written batch of {len(readings)} readings to InfluxDB")
            return len(readings), 0
            
        except InfluxDBError as e:
            self.error_count += len(readings)
            self.logger.error(f"InfluxDB batch write error: {e}")
            return 0, len(readings)
        except Exception as e:
            self.error_count += len(readings)
            self.logger.error(f"Error writing batch to InfluxDB: {e}")
            return 0, len(readings)
    
    async def query_recent_data(self, location: str, 
                              hours: int = 24) -> List[Dict[str, Any]]:
        """Query recent weather data for a location."""
        if not self.is_connected:
            self.logger.error("InfluxDB client not connected")
            return []
        
        try:
            # Build Flux query
            query = f'''
            from(bucket: "{self.bucket}")
                |> range(start: -{hours}h)
                |> filter(fn: (r) => r._measurement == "weather")
                |> filter(fn: (r) => r.location == "{location}")
                |> pivot(rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value")
                |> sort(columns: ["_time"], desc: false)
            '''
            
            # Execute query
            result = self.query_api.query(org=self.org, query=query)
            
            # Convert to list of dictionaries
            data = []
            for table in result:
                for record in table.records:
                    data.append(record.values)
            
            self.logger.debug(f"Retrieved {len(data)} records for {location}")
            return data
            
        except InfluxDBError as e:
            self.logger.error(f"InfluxDB query error: {e}")
            return []
        except Exception as e:
            self.logger.error(f"Error querying InfluxDB: {e}")
            return []
    
    async def query_temperature_stats(self, location: str, 
                                    hours: int = 24) -> Dict[str, float]:
        """Query temperature statistics for a location."""
        if not self.is_connected:
            return {}
        
        try:
            query = f'''
            from(bucket: "{self.bucket}")
                |> range(start: -{hours}h)
                |> filter(fn: (r) => r._measurement == "weather")
                |> filter(fn: (r) => r.location == "{location}")
                |> filter(fn: (r) => r._field == "temperature")
                |> aggregateWindow(every: 1h, fn: mean, createEmpty: false)
                |> yield(name: "mean")
            
            from(bucket: "{self.bucket}")
                |> range(start: -{hours}h)
                |> filter(fn: (r) => r._measurement == "weather")
                |> filter(fn: (r) => r.location == "{location}")
                |> filter(fn: (r) => r._field == "temperature")
                |> min()
                |> yield(name: "min")
            
            from(bucket: "{self.bucket}")
                |> range(start: -{hours}h)
                |> filter(fn: (r) => r._measurement == "weather")
                |> filter(fn: (r) => r.location == "{location}")
                |> filter(fn: (r) => r._field == "temperature")
                |> max()
                |> yield(name: "max")
            '''
            
            result = self.query_api.query(org=self.org, query=query)
            
            stats = {}
            for table in result:
                table_name = table.records[0].get_measurement() if table.records else None
                if table_name and table.records:
                    value = table.records[0].get_value()
                    stats[table_name] = value
            
            return stats
            
        except Exception as e:
            self.logger.error(f"Error querying temperature stats: {e}")
            return {}
    
    async def query_locations(self) -> List[str]:
        """Get list of all locations with data."""
        if not self.is_connected:
            return []
        
        try:
            query = f'''
            from(bucket: "{self.bucket}")
                |> range(start: -30d)
                |> filter(fn: (r) => r._measurement == "weather")
                |> keep(columns: ["location"])
                |> distinct(column: "location")
            '''
            
            result = self.query_api.query(org=self.org, query=query)
            
            locations = []
            for table in result:
                for record in table.records:
                    location = record.values.get('location')
                    if location and location not in locations:
                        locations.append(location)
            
            return sorted(locations)
            
        except Exception as e:
            self.logger.error(f"Error querying locations: {e}")
            return []
    
    async def get_data_count(self, hours: int = 24) -> int:
        """Get count of data points in the specified time range."""
        if not self.is_connected:
            return 0
        
        try:
            query = f'''
            from(bucket: "{self.bucket}")
                |> range(start: -{hours}h)
                |> filter(fn: (r) => r._measurement == "weather")
                |> count()
            '''
            
            result = self.query_api.query(org=self.org, query=query)
            
            total_count = 0
            for table in result:
                for record in table.records:
                    count = record.get_value()
                    if isinstance(count, (int, float)):
                        total_count += int(count)
            
            return total_count
            
        except Exception as e:
            self.logger.error(f"Error getting data count: {e}")
            return 0
    
    def get_stats(self) -> Dict[str, Any]:
        """Get client statistics."""
        return {
            "is_connected": self.is_connected,
            "write_count": self.write_count,
            "error_count": self.error_count,
            "error_rate": self.error_count / max(self.write_count + self.error_count, 1),
            "last_write_time": self.last_write_time.isoformat() if self.last_write_time else None,
            "bucket": self.bucket,
            "org": self.org
        }
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check."""
        health = {
            "status": "healthy",
            "is_connected": self.is_connected,
            "error_rate": self.error_count / max(self.write_count + self.error_count, 1)
        }
        
        if not self.is_connected:
            health["status"] = "disconnected"
        elif health["error_rate"] > 0.1:
            health["status"] = "degraded"
        
        # Test write capability
        try:
            if self.is_connected:
                # Try to write a test point
                test_point = Point("health_check") \
                    .time(datetime.utcnow()) \
                    .field("test", 1.0)
                
                self.write_api.write(bucket=self.bucket, org=self.org, record=test_point)
                health["write_test"] = "passed"
        except Exception as e:
            health["write_test"] = f"failed: {e}"
            health["status"] = "unhealthy"
        
        return health
