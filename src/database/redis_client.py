"""
Redis client for caching and message queuing in the weather system.
Handles real-time data caching and inter-service communication.
"""

import asyncio
import logging
import json
from typing import Dict, Any, Optional, List, Union
from datetime import datetime, timedelta

try:
    import redis.asyncio as redis
    from redis.asyncio import Redis
    from redis.exceptions import RedisError, ConnectionError as RedisConnectionError
except ImportError:
    # Fallback when redis is not available
    redis = None
    Redis = None
    RedisError = Exception
    RedisConnectionError = Exception

from config.settings import get_settings
from src.models.weather_models import WeatherReading


class RedisClient:
    """Redis client for caching and messaging."""
    
    def __init__(self):
        """Initialize Redis client."""
        self.settings = get_settings()
        self.logger = logging.getLogger("weather.redis")
        
        self.client: Optional[Redis] = None
        self.is_connected = False
        
        # Configuration
        self.url = self.settings.database.redis_url
        self.db = self.settings.database.redis_db
        self.password = self.settings.database.redis_password
        
        # Statistics
        self.operation_count = 0
        self.error_count = 0
        self.last_operation_time: Optional[datetime] = None
        
        # Cache settings
        self.default_ttl = 3600  # 1 hour default TTL
        self.weather_ttl = 300   # 5 minutes for weather data
    
    async def initialize(self):
        """Initialize Redis connection."""
        if redis is None:
            raise ImportError("redis package is required")
        
        try:
            # Parse URL or create connection
            if self.url.startswith('redis://'):
                self.client = redis.from_url(
                    self.url,
                    db=self.db,
                    password=self.password,
                    socket_timeout=5,
                    socket_connect_timeout=5,
                    health_check_interval=30
                )
            else:
                # Manual connection
                self.client = redis.Redis(
                    host='localhost',
                    port=6379,
                    db=self.db,
                    password=self.password,
                    socket_timeout=5,
                    socket_connect_timeout=5
                )
            
            # Test connection
            await self._test_connection()
            
            self.is_connected = True
            self.logger.info("Redis client initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize Redis client: {e}")
            raise
    
    async def close(self):
        """Close Redis connection."""
        if self.client:
            try:
                await self.client.close()
                self.is_connected = False
                self.logger.info("Redis client closed")
            except Exception as e:
                self.logger.error(f"Error closing Redis client: {e}")
    
    async def _test_connection(self):
        """Test Redis connection."""
        try:
            await self.client.ping()
            self.logger.info("Redis connection test successful")
        except Exception as e:
            self.logger.error(f"Redis connection test failed: {e}")
            raise
    
    async def _execute_operation(self, operation_name: str, operation):
        """Execute Redis operation with error handling."""
        try:
            self.operation_count += 1
            self.last_operation_time = datetime.utcnow()
            
            result = await operation()
            self.logger.debug(f"Redis operation {operation_name} completed")
            return result
            
        except RedisError as e:
            self.error_count += 1
            self.logger.error(f"Redis operation {operation_name} failed: {e}")
            raise
        except Exception as e:
            self.error_count += 1
            self.logger.error(f"Unexpected error in Redis operation {operation_name}: {e}")
            raise
    
    # Weather data caching
    async def cache_weather_reading(self, reading: WeatherReading) -> bool:
        """Cache a weather reading."""
        if not self.is_connected:
            return False
        
        try:
            key = f"weather:current:{reading.location.name}"
            value = reading.json()
            
            await self._execute_operation(
                "cache_weather_reading",
                lambda: self.client.setex(key, self.weather_ttl, value)
            )
            
            # Also cache by coordinates for geolocation queries
            coord_key = f"weather:coord:{reading.location.latitude:.4f},{reading.location.longitude:.4f}"
            await self._execute_operation(
                "cache_weather_coord",
                lambda: self.client.setex(coord_key, self.weather_ttl, value)
            )
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error caching weather reading: {e}")
            return False
    
    async def get_cached_weather(self, location_name: str) -> Optional[WeatherReading]:
        """Get cached weather reading for a location."""
        if not self.is_connected:
            return None
        
        try:
            key = f"weather:current:{location_name}"
            cached_data = await self._execute_operation(
                "get_cached_weather",
                lambda: self.client.get(key)
            )
            
            if cached_data:
                data = json.loads(cached_data.decode('utf-8'))
                return WeatherReading.parse_obj(data)
            
            return None
            
        except Exception as e:
            self.logger.error(f"Error getting cached weather: {e}")
            return None
    
    async def cache_weather_batch(self, readings: List[WeatherReading]) -> int:
        """Cache a batch of weather readings."""
        if not self.is_connected or not readings:
            return 0
        
        cached_count = 0
        
        try:
            # Use pipeline for batch operations
            pipe = self.client.pipeline()
            
            for reading in readings:
                key = f"weather:current:{reading.location.name}"
                value = reading.json()
                pipe.setex(key, self.weather_ttl, value)
                
                # Also cache by coordinates
                coord_key = f"weather:coord:{reading.location.latitude:.4f},{reading.location.longitude:.4f}"
                pipe.setex(coord_key, self.weather_ttl, value)
            
            await self._execute_operation(
                "cache_weather_batch",
                lambda: pipe.execute()
            )
            
            cached_count = len(readings)
            self.logger.info(f"Cached {cached_count} weather readings")
            
        except Exception as e:
            self.logger.error(f"Error caching weather batch: {e}")
        
        return cached_count
    
    # Collection statistics caching
    async def cache_collection_stats(self, stats: Dict[str, Any]) -> bool:
        """Cache collection statistics."""
        if not self.is_connected:
            return False
        
        try:
            key = "stats:collection"
            value = json.dumps(stats, default=str)
            
            await self._execute_operation(
                "cache_collection_stats",
                lambda: self.client.setex(key, self.default_ttl, value)
            )
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error caching collection stats: {e}")
            return False
    
    async def get_collection_stats(self) -> Optional[Dict[str, Any]]:
        """Get cached collection statistics."""
        if not self.is_connected:
            return None
        
        try:
            key = "stats:collection"
            cached_data = await self._execute_operation(
                "get_collection_stats",
                lambda: self.client.get(key)
            )
            
            if cached_data:
                return json.loads(cached_data.decode('utf-8'))
            
            return None
            
        except Exception as e:
            self.logger.error(f"Error getting collection stats: {e}")
            return None
    
    # Rate limiting
    async def check_rate_limit(self, key: str, limit: int, window: int) -> bool:
        """Check if operation is within rate limit."""
        if not self.is_connected:
            return True  # Allow if Redis is down
        
        try:
            rate_key = f"rate_limit:{key}"
            
            # Use sliding window counter
            current_time = int(datetime.utcnow().timestamp())
            window_start = current_time - window
            
            # Remove old entries and count current
            pipe = self.client.pipeline()
            pipe.zremrangebyscore(rate_key, 0, window_start)
            pipe.zcard(rate_key)
            pipe.expire(rate_key, window)
            
            results = await self._execute_operation(
                "check_rate_limit",
                lambda: pipe.execute()
            )
            
            current_count = results[1] if len(results) > 1 else 0
            
            if current_count < limit:
                # Add current request
                await self._execute_operation(
                    "add_rate_limit",
                    lambda: self.client.zadd(rate_key, {str(current_time): current_time})
                )
                return True
            
            return False
            
        except Exception as e:
            self.logger.error(f"Error checking rate limit: {e}")
            return True  # Allow if error occurs
    
    # Message queuing for real-time updates
    async def publish_weather_update(self, channel: str, reading: WeatherReading) -> bool:
        """Publish weather update to a channel."""
        if not self.is_connected:
            return False
        
        try:
            message = {
                "type": "weather_update",
                "location": reading.location.name,
                "timestamp": reading.timestamp.isoformat(),
                "data": reading.dict()
            }
            
            subscribers = await self._execute_operation(
                "publish_weather_update",
                lambda: self.client.publish(channel, json.dumps(message, default=str))
            )
            
            self.logger.debug(f"Published weather update to {subscribers} subscribers")
            return True
            
        except Exception as e:
            self.logger.error(f"Error publishing weather update: {e}")
            return False
    
    async def subscribe_to_updates(self, channel: str):
        """Subscribe to weather updates."""
        if not self.is_connected:
            return None
        
        try:
            pubsub = self.client.pubsub()
            await pubsub.subscribe(channel)
            return pubsub
            
        except Exception as e:
            self.logger.error(f"Error subscribing to updates: {e}")
            return None
    
    # Alert management
    async def store_alert(self, alert_id: str, alert_data: Dict[str, Any], ttl: int = 86400) -> bool:
        """Store an alert with TTL."""
        if not self.is_connected:
            return False
        
        try:
            key = f"alert:{alert_id}"
            value = json.dumps(alert_data, default=str)
            
            await self._execute_operation(
                "store_alert",
                lambda: self.client.setex(key, ttl, value)
            )
            
            # Add to alerts index
            await self._execute_operation(
                "add_alert_index",
                lambda: self.client.zadd("alerts:active", {alert_id: datetime.utcnow().timestamp()})
            )
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error storing alert: {e}")
            return False
    
    async def get_active_alerts(self) -> List[Dict[str, Any]]:
        """Get all active alerts."""
        if not self.is_connected:
            return []
        
        try:
            # Get alert IDs from index
            alert_ids = await self._execute_operation(
                "get_alert_ids",
                lambda: self.client.zrange("alerts:active", 0, -1)
            )
            
            alerts = []
            for alert_id in alert_ids:
                alert_key = f"alert:{alert_id.decode('utf-8')}"
                alert_data = await self._execute_operation(
                    "get_alert",
                    lambda: self.client.get(alert_key)
                )
                
                if alert_data:
                    alerts.append(json.loads(alert_data.decode('utf-8')))
            
            return alerts
            
        except Exception as e:
            self.logger.error(f"Error getting active alerts: {e}")
            return []
    
    # Location management
    async def get_monitored_locations(self) -> List[str]:
        """Get list of currently monitored locations."""
        if not self.is_connected:
            return []
        
        try:
            # Get all current weather cache keys
            keys = await self._execute_operation(
                "get_weather_keys",
                lambda: self.client.keys("weather:current:*")
            )
            
            locations = []
            for key in keys:
                key_str = key.decode('utf-8')
                location = key_str.replace("weather:current:", "")
                locations.append(location)
            
            return sorted(locations)
            
        except Exception as e:
            self.logger.error(f"Error getting monitored locations: {e}")
            return []
    
    # Health and statistics
    async def get_cache_info(self) -> Dict[str, Any]:
        """Get cache information and statistics."""
        if not self.is_connected:
            return {}
        
        try:
            info = await self._execute_operation(
                "get_cache_info",
                lambda: self.client.info()
            )
            
            # Count weather-related keys
            weather_keys = await self._execute_operation(
                "count_weather_keys",
                lambda: self.client.keys("weather:*")
            )
            
            stats_keys = await self._execute_operation(
                "count_stats_keys",
                lambda: self.client.keys("stats:*")
            )
            
            return {
                "connected_clients": info.get("connected_clients", 0),
                "used_memory": info.get("used_memory_human", "unknown"),
                "keyspace_hits": info.get("keyspace_hits", 0),
                "keyspace_misses": info.get("keyspace_misses", 0),
                "weather_keys": len(weather_keys),
                "stats_keys": len(stats_keys),
                "total_commands_processed": info.get("total_commands_processed", 0)
            }
            
        except Exception as e:
            self.logger.error(f"Error getting cache info: {e}")
            return {}
    
    def get_stats(self) -> Dict[str, Any]:
        """Get client statistics."""
        return {
            "is_connected": self.is_connected,
            "operation_count": self.operation_count,
            "error_count": self.error_count,
            "error_rate": self.error_count / max(self.operation_count, 1),
            "last_operation_time": self.last_operation_time.isoformat() if self.last_operation_time else None
        }
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check."""
        health = {
            "status": "healthy",
            "is_connected": self.is_connected,
            "error_rate": self.error_count / max(self.operation_count, 1)
        }
        
        if not self.is_connected:
            health["status"] = "disconnected"
            return health
        
        # Test basic operations
        try:
            # Test write
            test_key = f"health_check:{datetime.utcnow().timestamp()}"
            await self._execute_operation(
                "health_write_test",
                lambda: self.client.setex(test_key, 60, "test")
            )
            
            # Test read
            await self._execute_operation(
                "health_read_test",
                lambda: self.client.get(test_key)
            )
            
            # Test delete
            await self._execute_operation(
                "health_delete_test",
                lambda: self.client.delete(test_key)
            )
            
            health["operations_test"] = "passed"
            
        except Exception as e:
            health["operations_test"] = f"failed: {e}"
            health["status"] = "unhealthy"
        
        if health["error_rate"] > 0.1:
            health["status"] = "degraded"
        
        return health
