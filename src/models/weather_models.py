"""
Weather data models and schemas for the time-series system.
Defines the structure of weather data throughout the pipeline.
"""

from typing import Optional, Dict, Any, List
from datetime import datetime
from pydantic import BaseModel, Field, field_validator
from enum import Enum
import json


class WeatherCondition(str, Enum):
    """Weather condition enumeration."""
    CLEAR = "clear"
    CLOUDY = "cloudy"
    PARTLY_CLOUDY = "partly_cloudy"
    OVERCAST = "overcast"
    RAIN = "rain"
    DRIZZLE = "drizzle"
    SNOW = "snow"
    SLEET = "sleet"
    FOG = "fog"
    MIST = "mist"
    THUNDERSTORM = "thunderstorm"
    UNKNOWN = "unknown"


class WindDirection(str, Enum):
    """Wind direction enumeration."""
    N = "N"
    NNE = "NNE"
    NE = "NE"
    ENE = "ENE"
    E = "E"
    ESE = "ESE"
    SE = "SE"
    SSE = "SSE"
    S = "S"
    SSW = "SSW"
    SW = "SW"
    WSW = "WSW"
    W = "W"
    WNW = "WNW"
    NW = "NW"
    NNW = "NNW"


class Location(BaseModel):
    """Location information model."""
    name: str = Field(..., description="Location name")
    latitude: float = Field(..., ge=-90, le=90, description="Latitude in degrees")
    longitude: float = Field(..., ge=-180, le=180, description="Longitude in degrees")
    country: Optional[str] = Field(None, description="Country code")
    region: Optional[str] = Field(None, description="Region/state name")
    timezone: Optional[str] = Field(None, description="Timezone identifier")
    elevation: Optional[float] = Field(None, description="Elevation in meters")
    
    class Config:
        schema_extra = {
            "example": {
                "name": "New York",
                "latitude": 40.7128,
                "longitude": -74.0060,
                "country": "US",
                "region": "New York",
                "timezone": "America/New_York",
                "elevation": 10
            }
        }


class WeatherMetrics(BaseModel):
    """Core weather measurements."""
    temperature: float = Field(..., description="Temperature in Celsius")
    feels_like: Optional[float] = Field(None, description="Feels like temperature in Celsius")
    humidity: float = Field(..., ge=0, le=100, description="Relative humidity percentage")
    pressure: float = Field(..., gt=0, description="Atmospheric pressure in hPa")
    visibility: Optional[float] = Field(None, ge=0, description="Visibility in kilometers")
    uv_index: Optional[float] = Field(None, ge=0, description="UV index")
    dew_point: Optional[float] = Field(None, description="Dew point in Celsius")
    
    @field_validator('temperature', 'feels_like', 'dew_point')
    @classmethod
    def validate_temperature_range(cls, v):
        """Validate temperature is within reasonable range."""
        if v is not None and (v < -100 or v > 60):
            raise ValueError('Temperature must be between -100°C and 60°C')
        return v
    
    @field_validator('pressure')
    @classmethod
    def validate_pressure_range(cls, v):
        """Validate pressure is within reasonable range."""
        if v < 800 or v > 1200:
            raise ValueError('Pressure must be between 800 and 1200 hPa')
        return v


class WindData(BaseModel):
    """Wind information model."""
    speed: float = Field(..., ge=0, description="Wind speed in km/h")
    direction: Optional[WindDirection] = Field(None, description="Wind direction")
    degree: Optional[float] = Field(None, ge=0, le=360, description="Wind direction in degrees")
    gust: Optional[float] = Field(None, ge=0, description="Wind gust speed in km/h")
    
    @field_validator('speed', 'gust')
    @classmethod
    def validate_wind_speed(cls, v):
        """Validate wind speed is reasonable."""
        if v is not None and v > 500:  # 500 km/h is extreme but possible in tornadoes
            raise ValueError('Wind speed seems unreasonably high')
        return v


class PrecipitationData(BaseModel):
    """Precipitation information model."""
    amount_1h: Optional[float] = Field(None, ge=0, description="Precipitation in last hour (mm)")
    amount_3h: Optional[float] = Field(None, ge=0, description="Precipitation in last 3 hours (mm)")
    amount_24h: Optional[float] = Field(None, ge=0, description="Precipitation in last 24 hours (mm)")
    probability: Optional[float] = Field(None, ge=0, le=100, description="Precipitation probability %")
    type: Optional[str] = Field(None, description="Type of precipitation")


class CloudData(BaseModel):
    """Cloud information model."""
    coverage: Optional[float] = Field(None, ge=0, le=100, description="Cloud coverage percentage")
    low: Optional[float] = Field(None, ge=0, le=100, description="Low cloud coverage %")
    mid: Optional[float] = Field(None, ge=0, le=100, description="Mid cloud coverage %")
    high: Optional[float] = Field(None, ge=0, le=100, description="High cloud coverage %")


class WeatherReading(BaseModel):
    """Complete weather data reading."""
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Measurement timestamp")
    location: Location = Field(..., description="Location information")
    
    # Core metrics
    metrics: WeatherMetrics = Field(..., description="Core weather measurements")
    wind: WindData = Field(..., description="Wind information")
    precipitation: Optional[PrecipitationData] = Field(None, description="Precipitation data")
    clouds: Optional[CloudData] = Field(None, description="Cloud information")
    
    # Weather condition
    condition: WeatherCondition = Field(..., description="General weather condition")
    condition_description: Optional[str] = Field(None, description="Detailed condition description")
    
    # Data source information
    source: str = Field(..., description="Data source identifier")
    source_id: Optional[str] = Field(None, description="Source-specific location ID")
    data_quality: Optional[float] = Field(1.0, ge=0, le=1, description="Data quality score")
    
    # Additional metadata
    raw_data: Optional[Dict[str, Any]] = Field(None, description="Raw API response")
    collection_time: datetime = Field(default_factory=datetime.utcnow, description="Data collection timestamp")
    
    class Config:
        schema_extra = {
            "example": {
                "timestamp": "2025-07-30T12:00:00Z",
                "location": {
                    "name": "New York",
                    "latitude": 40.7128,
                    "longitude": -74.0060,
                    "country": "US",
                    "timezone": "America/New_York"
                },
                "metrics": {
                    "temperature": 22.5,
                    "feels_like": 24.0,
                    "humidity": 65,
                    "pressure": 1013.25,
                    "visibility": 10.0,
                    "uv_index": 6
                },
                "wind": {
                    "speed": 15.5,
                    "direction": "SW",
                    "degree": 225
                },
                "condition": "partly_cloudy",
                "source": "openweather"
            }
        }


class WeatherForecast(BaseModel):
    """Weather forecast data."""
    forecast_time: datetime = Field(..., description="Forecast timestamp")
    location: Location = Field(..., description="Location information")
    
    # Forecast metrics
    temperature_min: Optional[float] = Field(None, description="Minimum temperature")
    temperature_max: Optional[float] = Field(None, description="Maximum temperature")
    temperature: Optional[float] = Field(None, description="Expected temperature")
    
    humidity: Optional[float] = Field(None, ge=0, le=100, description="Expected humidity")
    pressure: Optional[float] = Field(None, description="Expected pressure")
    wind_speed: Optional[float] = Field(None, ge=0, description="Expected wind speed")
    wind_direction: Optional[float] = Field(None, ge=0, le=360, description="Expected wind direction")
    
    precipitation_probability: Optional[float] = Field(None, ge=0, le=100, description="Rain probability")
    precipitation_amount: Optional[float] = Field(None, ge=0, description="Expected precipitation")
    
    condition: WeatherCondition = Field(..., description="Forecast condition")
    condition_description: Optional[str] = Field(None, description="Detailed forecast description")
    
    # Metadata
    source: str = Field(..., description="Forecast source")
    confidence: Optional[float] = Field(None, ge=0, le=1, description="Forecast confidence")
    created_at: datetime = Field(default_factory=datetime.utcnow, description="Forecast creation time")


class DataCollectionStats(BaseModel):
    """Statistics for data collection."""
    total_requests: int = Field(0, description="Total API requests made")
    successful_requests: int = Field(0, description="Successful requests")
    failed_requests: int = Field(0, description="Failed requests")
    last_collection_time: Optional[datetime] = Field(None, description="Last successful collection")
    average_response_time: Optional[float] = Field(None, description="Average response time in seconds")
    
    locations_count: int = Field(0, description="Number of locations monitored")
    data_points_collected: int = Field(0, description="Total data points collected")
    
    # Error tracking
    api_errors: Dict[str, int] = Field(default_factory=dict, description="API error counts")
    data_validation_errors: int = Field(0, description="Data validation error count")
    
    # Performance metrics
    records_per_minute: Optional[float] = Field(None, description="Collection rate")
    storage_rate: Optional[float] = Field(None, description="Storage rate per minute")


class APIResponse(BaseModel):
    """Standardized API response wrapper."""
    success: bool = Field(..., description="Request success status")
    data: Optional[Any] = Field(None, description="Response data")
    error: Optional[str] = Field(None, description="Error message if any")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Response timestamp")
    
    class Config:
        schema_extra = {
            "example": {
                "success": True,
                "data": {"temperature": 22.5},
                "error": None,
                "metadata": {"source": "openweather", "cache_hit": False},
                "timestamp": "2025-07-30T12:00:00Z"
            }
        }


class BatchWeatherData(BaseModel):
    """Batch of weather readings for efficient processing."""
    readings: List[WeatherReading] = Field(..., description="List of weather readings")
    batch_id: str = Field(..., description="Unique batch identifier")
    collection_started: datetime = Field(default_factory=datetime.utcnow, description="Batch start time")
    collection_completed: Optional[datetime] = Field(None, description="Batch completion time")
    total_locations: int = Field(..., description="Total locations in batch")
    successful_locations: int = Field(0, description="Successfully collected locations")
    
    def add_reading(self, reading: WeatherReading):
        """Add a reading to the batch."""
        self.readings.append(reading)
        self.successful_locations = len(self.readings)
    
    def complete_batch(self):
        """Mark batch as completed."""
        self.collection_completed = datetime.utcnow()
    
    @property
    def success_rate(self) -> float:
        """Calculate batch success rate."""
        if self.total_locations == 0:
            return 0.0
        return self.successful_locations / self.total_locations
    
    @property
    def collection_duration(self) -> Optional[float]:
        """Get collection duration in seconds."""
        if self.collection_completed:
            return (self.collection_completed - self.collection_started).total_seconds()
        return None
