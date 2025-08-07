"""
Health check utilities for monitoring system components.
Provides comprehensive health monitoring for all services.
"""

import asyncio
import aiohttp
import redis.asyncio as redis
import psycopg2
from typing import Dict, Any, Optional
from datetime import datetime, timedelta
import logging

from config.settings import get_settings


class HealthChecker:
    """Health checker for all system components."""
    
    def __init__(self):
        """Initialize health checker."""
        self.settings = get_settings()
        self.logger = logging.getLogger("weather.health")
        self.last_checks = {}
        self.check_cache_ttl = 30  # seconds
    
    async def check_influxdb(self) -> bool:
        """Check InfluxDB health status."""
        try:
            url = f"{self.settings.database.influxdb_url}/health"
            async with aiohttp.ClientSession() as session:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=5)) as response:
                    if response.status == 200:
                        data = await response.json()
                        return data.get("status") == "pass"
            return False
        except Exception as e:
            self.logger.error(f"InfluxDB health check failed: {str(e)}")
            return False
    
    async def check_redis(self) -> bool:
        """Check Redis health status."""
        try:
            redis_client = redis.from_url(self.settings.database.redis_url)
            await redis_client.ping()
            await redis_client.close()
            return True
        except Exception as e:
            self.logger.error(f"Redis health check failed: {str(e)}")
            return False
    
    async def check_postgres(self) -> bool:
        """Check PostgreSQL health status."""
        try:
            # Extract connection parameters from URL
            import urllib.parse as urlparse
            parsed = urlparse.urlparse(self.settings.database.database_url)
            
            conn = psycopg2.connect(
                host=parsed.hostname,
                port=parsed.port,
                user=parsed.username,
                password=parsed.password,
                database=parsed.path[1:],  # Remove leading slash
                connect_timeout=5
            )
            
            cursor = conn.cursor()
            cursor.execute("SELECT 1")
            cursor.close()
            conn.close()
            return True
        except Exception as e:
            self.logger.error(f"PostgreSQL health check failed: {str(e)}")
            return False
    
    async def check_weather_apis(self) -> Dict[str, bool]:
        """Check weather API endpoints."""
        results = {}
        
        # Check OpenWeatherMap
        if self.settings.weather_api.openweather_api_key:
            results['openweather'] = await self._check_openweather()
        else:
            results['openweather'] = False
        
        # Check WeatherAPI
        if self.settings.weather_api.weatherapi_key:
            results['weatherapi'] = await self._check_weatherapi()
        else:
            results['weatherapi'] = False
        
        return results
    
    async def _check_openweather(self) -> bool:
        """Check OpenWeatherMap API."""
        try:
            url = f"{self.settings.weather_api.openweather_base_url}/weather"
            params = {
                'q': 'London,UK',
                'appid': self.settings.weather_api.openweather_api_key
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=10)) as response:
                    return response.status == 200
        except Exception as e:
            self.logger.error(f"OpenWeatherMap API check failed: {str(e)}")
            return False
    
    async def _check_weatherapi(self) -> bool:
        """Check WeatherAPI.com."""
        try:
            url = f"{self.settings.weather_api.weatherapi_base_url}/current.json"
            params = {
                'q': 'London',
                'key': self.settings.weather_api.weatherapi_key
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=10)) as response:
                    return response.status == 200
        except Exception as e:
            self.logger.error(f"WeatherAPI check failed: {str(e)}")
            return False
    
    async def get_system_health(self) -> Dict[str, Any]:
        """Get comprehensive system health status."""
        health_status = {
            'timestamp': datetime.utcnow().isoformat(),
            'status': 'healthy',
            'services': {},
            'apis': {},
            'overall_score': 0
        }
        
        # Check core services
        service_checks = [
            ('influxdb', self.check_influxdb()),
            ('redis', self.check_redis()),
            ('postgres', self.check_postgres())
        ]
        
        service_results = await asyncio.gather(
            *[check for _, check in service_checks],
            return_exceptions=True
        )
        
        healthy_services = 0
        for i, (service_name, _) in enumerate(service_checks):
            is_healthy = service_results[i] if not isinstance(service_results[i], Exception) else False
            health_status['services'][service_name] = {
                'status': 'healthy' if is_healthy else 'unhealthy',
                'last_check': datetime.utcnow().isoformat()
            }
            if is_healthy:
                healthy_services += 1
        
        # Check weather APIs
        api_results = await self.check_weather_apis()
        healthy_apis = 0
        for api_name, is_healthy in api_results.items():
            health_status['apis'][api_name] = {
                'status': 'healthy' if is_healthy else 'unhealthy',
                'last_check': datetime.utcnow().isoformat()
            }
            if is_healthy:
                healthy_apis += 1
        
        # Calculate overall health score
        total_services = len(service_checks)
        total_apis = len(api_results)
        
        if total_services > 0:
            service_score = (healthy_services / total_services) * 70  # 70% weight for services
        else:
            service_score = 0
        
        if total_apis > 0:
            api_score = (healthy_apis / total_apis) * 30  # 30% weight for APIs
        else:
            api_score = 30  # Full score if no APIs configured
        
        health_status['overall_score'] = round(service_score + api_score, 2)
        
        # Determine overall status
        if health_status['overall_score'] >= 90:
            health_status['status'] = 'healthy'
        elif health_status['overall_score'] >= 70:
            health_status['status'] = 'degraded'
        else:
            health_status['status'] = 'unhealthy'
        
        return health_status
    
    async def wait_for_services(self, timeout: int = 60) -> bool:
        """Wait for all required services to be available."""
        self.logger.info("Waiting for services to be ready...")
        
        start_time = datetime.utcnow()
        while (datetime.utcnow() - start_time).total_seconds() < timeout:
            health = await self.get_system_health()
            
            # Check if all critical services are healthy
            critical_services = ['influxdb', 'redis', 'postgres']
            all_healthy = all(
                health['services'].get(service, {}).get('status') == 'healthy'
                for service in critical_services
            )
            
            if all_healthy:
                self.logger.info("All services are ready!")
                return True
            
            self.logger.info(f"Services not ready yet. Score: {health['overall_score']}%. Waiting...")
            await asyncio.sleep(5)
        
        self.logger.error(f"Services failed to become ready within {timeout} seconds")
        return False
