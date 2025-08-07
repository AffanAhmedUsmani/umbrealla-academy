"""
Main configuration module for the Weather Time-Series System.
Handles all environment-specific settings and provides a centralized
configuration management system.
"""

from typing import Optional, List
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from enum import Enum
import os


class Environment(str, Enum):
    """Environment types."""
    DEVELOPMENT = "development"
    TESTING = "testing"
    PRODUCTION = "production"


class DatabaseConfig(BaseSettings):
    """Database configuration settings."""
    
    # InfluxDB Settings
    influxdb_url: str = Field(default="http://localhost:8086")
    influxdb_token: str = Field(default="super-secret-auth-token")
    influxdb_org: str = Field(default="weather-org")
    influxdb_bucket: str = Field(default="weather-data")
    
    # PostgreSQL Settings
    database_url: str = Field(default="postgresql://weather_user:weather_password@localhost:5432/weather_metadata")
    
    # Redis Settings
    redis_url: str = Field(default="redis://localhost:6379")
    redis_db: int = Field(default=0)
    redis_password: Optional[str] = Field(default=None)
    
    model_config = SettingsConfigDict(extra='ignore')


class APIConfig(BaseSettings):
    """API configuration settings."""
    
    host: str = Field(default="0.0.0.0", alias="API_HOST")
    port: int = Field(default=8000, alias="API_PORT")
    workers: int = Field(default=4, alias="API_WORKERS")
    reload: bool = Field(default=True, alias="API_RELOAD")
    
    # Security
    secret_key: str = Field(default="change-this-secret-key")
    algorithm: str = Field(default="HS256")
    access_token_expire_minutes: int = Field(default=30)
    
    model_config = SettingsConfigDict(extra='ignore')


class WeatherAPIConfig(BaseSettings):
    """Weather API configuration."""
    
    # OpenWeatherMap
    openweather_api_key: str = Field(default="", alias="OPENWEATHER_API_KEY")
    openweather_base_url: str = Field(default="https://api.openweathermap.org/data/2.5")
    
    # WeatherAPI.com
    weatherapi_key: str = Field(default="", alias="WEATHERAPI_KEY")
    weatherapi_base_url: str = Field(default="https://api.weatherapi.com/v1")
    
    # Request settings
    request_timeout: int = Field(default=30)
    max_retries: int = Field(default=3)
    
    model_config = SettingsConfigDict(extra='ignore')


class DataCollectionConfig(BaseSettings):
    """Data collection configuration."""
    
    collection_interval: int = Field(default=300)  # 5 minutes
    batch_size: int = Field(default=100)
    max_concurrent_requests: int = Field(default=10)
    
    # Location settings
    default_locations: List[str] = Field(default=[
        "New York,US",
        "London,UK", 
        "Tokyo,JP",
        "Sydney,AU",
        "Mumbai,IN"
    ])
    
    model_config = SettingsConfigDict(extra='ignore')


class MLConfig(BaseSettings):
    """Machine Learning configuration."""
    
    model_update_interval: int = Field(default=3600)  # 1 hour
    forecast_horizon: int = Field(default=168)  # 7 days in hours
    min_training_samples: int = Field(default=1000)
    
    # Model settings
    prophet_seasonality_mode: str = Field(default="multiplicative")
    lstm_sequence_length: int = Field(default=24)  # 24 hours
    ensemble_weights: dict = Field(default={
        "prophet": 0.4,
        "arima": 0.3,
        "lstm": 0.3
    })
    
    model_config = SettingsConfigDict(extra='ignore')


class MonitoringConfig(BaseSettings):
    """Monitoring and alerting configuration."""
    
    # Email alerts
    alert_email_enabled: bool = Field(default=False)
    alert_email_smtp_host: str = Field(default="smtp.gmail.com")
    alert_email_smtp_port: int = Field(default=587)
    alert_email_username: str = Field(default="")
    alert_email_password: str = Field(default="")
    alert_email_recipients: List[str] = Field(default=[])
    
    # Thresholds
    temperature_anomaly_threshold: float = Field(default=3.0)  # Standard deviations
    humidity_anomaly_threshold: float = Field(default=2.5)
    pressure_anomaly_threshold: float = Field(default=2.0)
    
    model_config = SettingsConfigDict(extra='ignore')


class Settings(BaseSettings):
    """Main application settings."""
    
    # Environment
    environment: Environment = Field(default=Environment.DEVELOPMENT)
    debug: bool = Field(default=True)
    log_level: str = Field(default="DEBUG")
    
    # Feature flags
    enable_anomaly_detection: bool = Field(default=True)
    enable_ml_predictions: bool = Field(default=True)
    enable_real_time_alerts: bool = Field(default=True)
    
    # Component configs
    database: DatabaseConfig = DatabaseConfig()
    api: APIConfig = APIConfig()
    weather_api: WeatherAPIConfig = WeatherAPIConfig()
    data_collection: DataCollectionConfig = DataCollectionConfig()
    ml: MLConfig = MLConfig()
    monitoring: MonitoringConfig = MonitoringConfig()
    
    model_config = SettingsConfigDict(
        case_sensitive=False,
        extra='ignore'
    )


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Get application settings."""
    return settings


def load_config(environment: str = None) -> Settings:
    """Load configuration for specific environment."""
    if environment:
        os.environ["ENVIRONMENT"] = environment
        env_file = f".env.{environment}"
        if os.path.exists(env_file):
            return Settings(_env_file=env_file)
    
    return Settings()
