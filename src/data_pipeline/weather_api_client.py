"""
Weather API client implementations for different weather data providers.
Handles API authentication, requests, and response parsing.
"""

import asyncio
import aiohttp
import logging
from typing import Dict, Any, List, Optional, Union
from datetime import datetime, timedelta
import json
from abc import ABC, abstractmethod

from config.settings import get_settings
from src.models.weather_models import (
    WeatherReading, WeatherForecast, Location, WeatherMetrics,
    WindData, PrecipitationData, CloudData, WeatherCondition,
    WindDirection, APIResponse
)


class WeatherAPIClient(ABC):
    """Abstract base class for weather API clients."""
    
    def __init__(self):
        """Initialize the API client."""
        self.settings = get_settings()
        self.logger = logging.getLogger(f"weather.api.{self.__class__.__name__}")
        self.session: Optional[aiohttp.ClientSession] = None
        self.request_count = 0
        self.error_count = 0
        self.last_request_time: Optional[datetime] = None
    
    async def __aenter__(self):
        """Async context manager entry."""
        await self.initialize()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.close()
    
    async def initialize(self):
        """Initialize the HTTP session."""
        connector = aiohttp.TCPConnector(
            limit=10,
            ttl_dns_cache=300,
            use_dns_cache=True,
        )
        
        timeout = aiohttp.ClientTimeout(
            total=self.settings.weather_api.request_timeout,
            connect=10
        )
        
        self.session = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            headers={
                'User-Agent': 'WeatherTimeSeriesSystem/1.0'
            }
        )
    
    async def close(self):
        """Close the HTTP session."""
        if self.session:
            await self.session.close()
    
    @abstractmethod
    async def get_current_weather(self, location: Union[str, Location]) -> APIResponse:
        """Get current weather for a location."""
        pass
    
    @abstractmethod
    async def get_forecast(self, location: Union[str, Location], days: int = 7) -> APIResponse:
        """Get weather forecast for a location."""
        pass
    
    @abstractmethod
    def _parse_weather_data(self, raw_data: Dict[str, Any], location: Location) -> WeatherReading:
        """Parse raw API response to WeatherReading."""
        pass
    
    async def _make_request(self, url: str, params: Dict[str, Any]) -> APIResponse:
        """Make HTTP request with error handling and rate limiting."""
        try:
            # Rate limiting
            await self._rate_limit()
            
            # Make request
            self.request_count += 1
            self.last_request_time = datetime.utcnow()
            
            async with self.session.get(url, params=params) as response:
                if response.status == 200:
                    data = await response.json()
                    return APIResponse(
                        success=True,
                        data=data,
                        metadata={
                            'status_code': response.status,
                            'response_time': (datetime.utcnow() - self.last_request_time).total_seconds(),
                            'request_count': self.request_count
                        }
                    )
                else:
                    error_text = await response.text()
                    self.error_count += 1
                    self.logger.error(f"API request failed: {response.status} - {error_text}")
                    
                    return APIResponse(
                        success=False,
                        error=f"HTTP {response.status}: {error_text}",
                        metadata={'status_code': response.status}
                    )
        
        except asyncio.TimeoutError:
            self.error_count += 1
            self.logger.error("API request timeout")
            return APIResponse(success=False, error="Request timeout")
        
        except Exception as e:
            self.error_count += 1
            self.logger.error(f"API request error: {str(e)}")
            return APIResponse(success=False, error=str(e))
    
    async def _rate_limit(self):
        """Implement rate limiting."""
        if self.last_request_time:
            time_since_last = (datetime.utcnow() - self.last_request_time).total_seconds()
            min_interval = 1.0  # Minimum 1 second between requests
            
            if time_since_last < min_interval:
                await asyncio.sleep(min_interval - time_since_last)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get client statistics."""
        return {
            'request_count': self.request_count,
            'error_count': self.error_count,
            'error_rate': self.error_count / max(self.request_count, 1),
            'last_request_time': self.last_request_time.isoformat() if self.last_request_time else None
        }


class OpenWeatherMapClient(WeatherAPIClient):
    """OpenWeatherMap API client implementation."""
    
    def __init__(self):
        """Initialize OpenWeatherMap client."""
        super().__init__()
        self.api_key = self.settings.weather_api.openweather_api_key
        self.base_url = self.settings.weather_api.openweather_base_url
        
        if not self.api_key:
            raise ValueError("OpenWeatherMap API key is required")
    
    async def get_current_weather(self, location: Union[str, Location]) -> APIResponse:
        """Get current weather from OpenWeatherMap."""
        try:
            # Build request parameters
            params = {
                'appid': self.api_key,
                'units': 'metric'
            }
            
            if isinstance(location, str):
                params['q'] = location
            else:
                params['lat'] = location.latitude
                params['lon'] = location.longitude
            
            # Make API request
            url = f"{self.base_url}/weather"
            response = await self._make_request(url, params)
            
            if response.success:
                # Parse location info
                loc_info = self._parse_location(response.data)
                
                # Parse weather data
                weather_data = self._parse_weather_data(response.data, loc_info)
                
                return APIResponse(
                    success=True,
                    data=weather_data,
                    metadata=response.metadata
                )
            
            return response
        
        except Exception as e:
            self.logger.error(f"Error getting current weather: {str(e)}")
            return APIResponse(success=False, error=str(e))
    
    async def get_forecast(self, location: Union[str, Location], days: int = 7) -> APIResponse:
        """Get weather forecast from OpenWeatherMap."""
        try:
            # Build request parameters
            params = {
                'appid': self.api_key,
                'units': 'metric',
                'cnt': min(days * 8, 40)  # 8 forecasts per day, max 40
            }
            
            if isinstance(location, str):
                params['q'] = location
            else:
                params['lat'] = location.latitude
                params['lon'] = location.longitude
            
            # Make API request
            url = f"{self.base_url}/forecast"
            response = await self._make_request(url, params)
            
            if response.success:
                # Parse location info
                loc_info = self._parse_location(response.data['city'])
                
                # Parse forecast data
                forecasts = []
                for item in response.data['list']:
                    forecast = self._parse_forecast_item(item, loc_info)
                    forecasts.append(forecast)
                
                return APIResponse(
                    success=True,
                    data=forecasts,
                    metadata=response.metadata
                )
            
            return response
        
        except Exception as e:
            self.logger.error(f"Error getting forecast: {str(e)}")
            return APIResponse(success=False, error=str(e))
    
    def _parse_location(self, data: Dict[str, Any]) -> Location:
        """Parse location data from API response."""
        coord = data.get('coord', {})
        return Location(
            name=data.get('name', 'Unknown'),
            latitude=coord.get('lat', 0.0),
            longitude=coord.get('lon', 0.0),
            country=data.get('country'),
            timezone=data.get('timezone')
        )
    
    def _parse_weather_data(self, raw_data: Dict[str, Any], location: Location) -> WeatherReading:
        """Parse OpenWeatherMap response to WeatherReading."""
        main = raw_data.get('main', {})
        wind = raw_data.get('wind', {})
        clouds = raw_data.get('clouds', {})
        weather = raw_data.get('weather', [{}])[0]
        rain = raw_data.get('rain', {})
        snow = raw_data.get('snow', {})
        
        # Parse weather condition
        condition_map = {
            'clear': WeatherCondition.CLEAR,
            'clouds': WeatherCondition.CLOUDY,
            'rain': WeatherCondition.RAIN,
            'drizzle': WeatherCondition.DRIZZLE,
            'thunderstorm': WeatherCondition.THUNDERSTORM,
            'snow': WeatherCondition.SNOW,
            'mist': WeatherCondition.MIST,
            'fog': WeatherCondition.FOG
        }
        
        weather_main = weather.get('main', '').lower()
        condition = condition_map.get(weather_main, WeatherCondition.UNKNOWN)
        
        # Parse wind direction
        wind_deg = wind.get('deg')
        wind_dir = None
        if wind_deg is not None:
            wind_dir = self._degrees_to_direction(wind_deg)
        
        return WeatherReading(
            timestamp=datetime.utcfromtimestamp(raw_data.get('dt', datetime.utcnow().timestamp())),
            location=location,
            metrics=WeatherMetrics(
                temperature=main.get('temp', 0),
                feels_like=main.get('feels_like'),
                humidity=main.get('humidity', 0),
                pressure=main.get('pressure', 1013),
                visibility=raw_data.get('visibility', 0) / 1000 if raw_data.get('visibility') else None  # Convert to km
            ),
            wind=WindData(
                speed=wind.get('speed', 0) * 3.6,  # Convert m/s to km/h
                direction=wind_dir,
                degree=wind_deg,
                gust=wind.get('gust', 0) * 3.6 if wind.get('gust') else None
            ),
            precipitation=PrecipitationData(
                amount_1h=rain.get('1h', 0) + snow.get('1h', 0) if rain or snow else None,
                amount_3h=rain.get('3h', 0) + snow.get('3h', 0) if rain or snow else None
            ) if rain or snow else None,
            clouds=CloudData(
                coverage=clouds.get('all')
            ) if clouds else None,
            condition=condition,
            condition_description=weather.get('description'),
            source='openweather',
            source_id=str(raw_data.get('id')),
            raw_data=raw_data
        )
    
    def _parse_forecast_item(self, item: Dict[str, Any], location: Location) -> WeatherForecast:
        """Parse forecast item from OpenWeatherMap."""
        main = item.get('main', {})
        wind = item.get('wind', {})
        weather = item.get('weather', [{}])[0]
        
        # Parse condition
        condition_map = {
            'clear': WeatherCondition.CLEAR,
            'clouds': WeatherCondition.CLOUDY,
            'rain': WeatherCondition.RAIN,
            'drizzle': WeatherCondition.DRIZZLE,
            'thunderstorm': WeatherCondition.THUNDERSTORM,
            'snow': WeatherCondition.SNOW,
            'mist': WeatherCondition.MIST,
            'fog': WeatherCondition.FOG
        }
        
        weather_main = weather.get('main', '').lower()
        condition = condition_map.get(weather_main, WeatherCondition.UNKNOWN)
        
        return WeatherForecast(
            forecast_time=datetime.utcfromtimestamp(item.get('dt')),
            location=location,
            temperature=main.get('temp'),
            temperature_min=main.get('temp_min'),
            temperature_max=main.get('temp_max'),
            humidity=main.get('humidity'),
            pressure=main.get('pressure'),
            wind_speed=wind.get('speed', 0) * 3.6,  # Convert m/s to km/h
            wind_direction=wind.get('deg'),
            precipitation_probability=item.get('pop', 0) * 100,  # Convert to percentage
            condition=condition,
            condition_description=weather.get('description'),
            source='openweather'
        )
    
    def _degrees_to_direction(self, degrees: float) -> WindDirection:
        """Convert wind degrees to direction."""
        directions = [
            WindDirection.N, WindDirection.NNE, WindDirection.NE, WindDirection.ENE,
            WindDirection.E, WindDirection.ESE, WindDirection.SE, WindDirection.SSE,
            WindDirection.S, WindDirection.SSW, WindDirection.SW, WindDirection.WSW,
            WindDirection.W, WindDirection.WNW, WindDirection.NW, WindDirection.NNW
        ]
        
        index = round(degrees / 22.5) % 16
        return directions[index]


class WeatherAPIClient_WeatherAPI(WeatherAPIClient):
    """WeatherAPI.com client implementation."""
    
    def __init__(self):
        """Initialize WeatherAPI client."""
        super().__init__()
        self.api_key = self.settings.weather_api.weatherapi_key
        self.base_url = self.settings.weather_api.weatherapi_base_url
        
        if not self.api_key:
            raise ValueError("WeatherAPI key is required")
    
    async def get_current_weather(self, location: Union[str, Location]) -> APIResponse:
        """Get current weather from WeatherAPI.com."""
        try:
            # Build request parameters
            params = {
                'key': self.api_key,
                'aqi': 'yes'  # Include air quality data
            }
            
            if isinstance(location, str):
                params['q'] = location
            else:
                params['q'] = f"{location.latitude},{location.longitude}"
            
            # Make API request
            url = f"{self.base_url}/current.json"
            response = await self._make_request(url, params)
            
            if response.success:
                # Parse location and weather data
                loc_info = self._parse_location(response.data['location'])
                weather_data = self._parse_weather_data(response.data, loc_info)
                
                return APIResponse(
                    success=True,
                    data=weather_data,
                    metadata=response.metadata
                )
            
            return response
        
        except Exception as e:
            self.logger.error(f"Error getting current weather: {str(e)}")
            return APIResponse(success=False, error=str(e))
    
    async def get_forecast(self, location: Union[str, Location], days: int = 7) -> APIResponse:
        """Get weather forecast from WeatherAPI.com."""
        try:
            # Build request parameters
            params = {
                'key': self.api_key,
                'days': min(days, 10),  # WeatherAPI supports up to 10 days
                'aqi': 'yes',
                'alerts': 'yes'
            }
            
            if isinstance(location, str):
                params['q'] = location
            else:
                params['q'] = f"{location.latitude},{location.longitude}"
            
            # Make API request
            url = f"{self.base_url}/forecast.json"
            response = await self._make_request(url, params)
            
            if response.success:
                # Parse location info
                loc_info = self._parse_location(response.data['location'])
                
                # Parse forecast data
                forecasts = []
                for day in response.data['forecast']['forecastday']:
                    for hour in day['hour']:
                        forecast = self._parse_forecast_hour(hour, loc_info)
                        forecasts.append(forecast)
                
                return APIResponse(
                    success=True,
                    data=forecasts,
                    metadata=response.metadata
                )
            
            return response
        
        except Exception as e:
            self.logger.error(f"Error getting forecast: {str(e)}")
            return APIResponse(success=False, error=str(e))
    
    def _parse_location(self, data: Dict[str, Any]) -> Location:
        """Parse location data from WeatherAPI response."""
        return Location(
            name=data.get('name', 'Unknown'),
            latitude=data.get('lat', 0.0),
            longitude=data.get('lon', 0.0),
            country=data.get('country'),
            region=data.get('region'),
            timezone=data.get('tz_id')
        )
    
    def _parse_weather_data(self, raw_data: Dict[str, Any], location: Location) -> WeatherReading:
        """Parse WeatherAPI response to WeatherReading."""
        current = raw_data.get('current', {})
        condition = current.get('condition', {})
        
        # Parse weather condition
        condition_text = condition.get('text', '').lower()
        weather_condition = self._text_to_condition(condition_text)
        
        # Parse wind direction
        wind_dir = current.get('wind_dir')
        wind_direction = None
        if wind_dir:
            try:
                wind_direction = WindDirection(wind_dir)
            except ValueError:
                wind_direction = None
        
        return WeatherReading(
            timestamp=datetime.utcfromtimestamp(current.get('last_updated_epoch', datetime.utcnow().timestamp())),
            location=location,
            metrics=WeatherMetrics(
                temperature=current.get('temp_c', 0),
                feels_like=current.get('feelslike_c'),
                humidity=current.get('humidity', 0),
                pressure=current.get('pressure_mb', 1013),
                visibility=current.get('vis_km'),
                uv_index=current.get('uv')
            ),
            wind=WindData(
                speed=current.get('wind_kph', 0),
                direction=wind_direction,
                degree=current.get('wind_degree'),
                gust=current.get('gust_kph')
            ),
            precipitation=PrecipitationData(
                amount_1h=current.get('precip_mm')
            ) if current.get('precip_mm') else None,
            clouds=CloudData(
                coverage=current.get('cloud')
            ) if current.get('cloud') is not None else None,
            condition=weather_condition,
            condition_description=condition.get('text'),
            source='weatherapi',
            raw_data=raw_data
        )
    
    def _parse_forecast_hour(self, hour_data: Dict[str, Any], location: Location) -> WeatherForecast:
        """Parse hourly forecast from WeatherAPI."""
        condition = hour_data.get('condition', {})
        condition_text = condition.get('text', '').lower()
        weather_condition = self._text_to_condition(condition_text)
        
        return WeatherForecast(
            forecast_time=datetime.utcfromtimestamp(hour_data.get('time_epoch')),
            location=location,
            temperature=hour_data.get('temp_c'),
            humidity=hour_data.get('humidity'),
            pressure=hour_data.get('pressure_mb'),
            wind_speed=hour_data.get('wind_kph'),
            wind_direction=hour_data.get('wind_degree'),
            precipitation_probability=hour_data.get('chance_of_rain', 0),
            precipitation_amount=hour_data.get('precip_mm'),
            condition=weather_condition,
            condition_description=condition.get('text'),
            source='weatherapi'
        )
    
    def _text_to_condition(self, text: str) -> WeatherCondition:
        """Convert weather description text to condition enum."""
        text = text.lower()
        
        if 'clear' in text or 'sunny' in text:
            return WeatherCondition.CLEAR
        elif 'partly' in text and 'cloud' in text:
            return WeatherCondition.PARTLY_CLOUDY
        elif 'overcast' in text:
            return WeatherCondition.OVERCAST
        elif 'cloud' in text:
            return WeatherCondition.CLOUDY
        elif 'rain' in text or 'shower' in text:
            return WeatherCondition.RAIN
        elif 'drizzle' in text:
            return WeatherCondition.DRIZZLE
        elif 'snow' in text:
            return WeatherCondition.SNOW
        elif 'sleet' in text:
            return WeatherCondition.SLEET
        elif 'thunder' in text:
            return WeatherCondition.THUNDERSTORM
        elif 'fog' in text:
            return WeatherCondition.FOG
        elif 'mist' in text:
            return WeatherCondition.MIST
        else:
            return WeatherCondition.UNKNOWN


class WeatherAPIManager:
    """Manager for multiple weather API clients."""
    
    def __init__(self):
        """Initialize the API manager."""
        self.settings = get_settings()
        self.logger = logging.getLogger("weather.api.manager")
        self.clients: Dict[str, WeatherAPIClient] = {}
        
        # Initialize available clients
        self._initialize_clients()
    
    def _initialize_clients(self):
        """Initialize available API clients."""
        try:
            # OpenWeatherMap
            if self.settings.weather_api.openweather_api_key:
                self.clients['openweather'] = OpenWeatherMapClient()
                self.logger.info("OpenWeatherMap client initialized")
        except Exception as e:
            self.logger.warning(f"Failed to initialize OpenWeatherMap client: {e}")
        
        try:
            # WeatherAPI
            if self.settings.weather_api.weatherapi_key:
                self.clients['weatherapi'] = WeatherAPIClient_WeatherAPI()
                self.logger.info("WeatherAPI client initialized")
        except Exception as e:
            self.logger.warning(f"Failed to initialize WeatherAPI client: {e}")
        
        if not self.clients:
            raise RuntimeError("No weather API clients available. Please configure API keys.")
    
    async def initialize_all(self):
        """Initialize all clients."""
        for name, client in self.clients.items():
            try:
                await client.initialize()
                self.logger.info(f"Client {name} initialized successfully")
            except Exception as e:
                self.logger.error(f"Failed to initialize client {name}: {e}")
    
    async def close_all(self):
        """Close all clients."""
        for name, client in self.clients.items():
            try:
                await client.close()
                self.logger.info(f"Client {name} closed")
            except Exception as e:
                self.logger.error(f"Error closing client {name}: {e}")
    
    async def get_current_weather(self, location: Union[str, Location], 
                                client_name: Optional[str] = None) -> APIResponse:
        """Get current weather using specified or best available client."""
        if client_name and client_name in self.clients:
            client = self.clients[client_name]
        else:
            # Use first available client
            client = next(iter(self.clients.values()))
        
        return await client.get_current_weather(location)
    
    async def get_forecast(self, location: Union[str, Location], days: int = 7,
                         client_name: Optional[str] = None) -> APIResponse:
        """Get weather forecast using specified or best available client."""
        if client_name and client_name in self.clients:
            client = self.clients[client_name]
        else:
            # Use first available client
            client = next(iter(self.clients.values()))
        
        return await client.get_forecast(location, days)
    
    def get_available_clients(self) -> List[str]:
        """Get list of available client names."""
        return list(self.clients.keys())
    
    def get_client_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get statistics for all clients."""
        return {name: client.get_stats() for name, client in self.clients.items()}
