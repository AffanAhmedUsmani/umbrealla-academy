"""
Centralized logging configuration for the Weather Time-Series System.
Provides structured logging with rotation and different output formats.
"""

import logging
import logging.handlers
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional
import json


class JSONFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging."""
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON."""
        log_entry = {
            'timestamp': datetime.fromtimestamp(record.created).isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno
        }
        
        if record.exc_info:
            log_entry['exception'] = self.formatException(record.exc_info)
        
        if hasattr(record, 'user_id'):
            log_entry['user_id'] = record.user_id
        
        if hasattr(record, 'request_id'):
            log_entry['request_id'] = record.request_id
            
        return json.dumps(log_entry)


class WeatherLogger:
    """Centralized logger for the weather monitoring system."""
    
    def __init__(self, 
                 log_level: str = "INFO",
                 log_dir: Optional[Path] = None,
                 enable_console: bool = True,
                 enable_file: bool = True,
                 enable_json: bool = False):
        """
        Initialize the logger.
        
        Args:
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
            log_dir: Directory to store log files
            enable_console: Enable console logging
            enable_file: Enable file logging
            enable_json: Use JSON format for logs
        """
        self.log_level = getattr(logging, log_level.upper())
        self.log_dir = log_dir or Path("logs")
        self.enable_console = enable_console
        self.enable_file = enable_file
        self.enable_json = enable_json
        
        # Create logs directory
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Configure root logger
        self._setup_logger()
    
    def _setup_logger(self):
        """Setup the root logger configuration."""
        # Root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(self.log_level)
        
        # Clear existing handlers
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)
        
        # Console handler
        if self.enable_console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(self.log_level)
            
            if self.enable_json:
                console_handler.setFormatter(JSONFormatter())
            else:
                console_formatter = logging.Formatter(
                    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
                )
                console_handler.setFormatter(console_formatter)
            
            root_logger.addHandler(console_handler)
        
        # File handlers
        if self.enable_file:
            self._setup_file_handlers(root_logger)
    
    def _setup_file_handlers(self, logger: logging.Logger):
        """Setup file handlers for different log levels."""
        
        # General application logs
        app_handler = logging.handlers.RotatingFileHandler(
            self.log_dir / "application.log",
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=5
        )
        app_handler.setLevel(logging.INFO)
        
        # Error logs
        error_handler = logging.handlers.RotatingFileHandler(
            self.log_dir / "errors.log",
            maxBytes=10 * 1024 * 1024,  # 10MB
            backupCount=10
        )
        error_handler.setLevel(logging.ERROR)
        
        # Data collection logs
        data_handler = logging.handlers.RotatingFileHandler(
            self.log_dir / "data_collection.log",
            maxBytes=50 * 1024 * 1024,  # 50MB
            backupCount=3
        )
        data_handler.setLevel(logging.DEBUG)
        data_handler.addFilter(DataCollectionFilter())
        
        # API logs
        api_handler = logging.handlers.RotatingFileHandler(
            self.log_dir / "api.log",
            maxBytes=20 * 1024 * 1024,  # 20MB
            backupCount=5
        )
        api_handler.setLevel(logging.INFO)
        api_handler.addFilter(APIFilter())
        
        # Set formatters
        if self.enable_json:
            formatter = JSONFormatter()
        else:
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
            )
        
        for handler in [app_handler, error_handler, data_handler, api_handler]:
            handler.setFormatter(formatter)
            logger.addHandler(handler)


class DataCollectionFilter(logging.Filter):
    """Filter for data collection related logs."""
    
    def filter(self, record: logging.LogRecord) -> bool:
        """Filter data collection logs."""
        return 'data_pipeline' in record.name or 'collector' in record.name


class APIFilter(logging.Filter):
    """Filter for API related logs."""
    
    def filter(self, record: logging.LogRecord) -> bool:
        """Filter API logs."""
        return 'api' in record.name or 'fastapi' in record.name


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance with the given name."""
    return logging.getLogger(name)


def setup_logging(log_level: str = "INFO", 
                 log_dir: Optional[str] = None,
                 enable_json: bool = False):
    """Setup application logging."""
    log_path = Path(log_dir) if log_dir else Path("logs")
    
    weather_logger = WeatherLogger(
        log_level=log_level,
        log_dir=log_path,
        enable_json=enable_json
    )
    
    # Create specialized loggers
    loggers = {
        'api': logging.getLogger('weather.api'),
        'data_pipeline': logging.getLogger('weather.data_pipeline'),
        'analytics': logging.getLogger('weather.analytics'),
        'ml': logging.getLogger('weather.ml'),
        'database': logging.getLogger('weather.database'),
        'dashboard': logging.getLogger('weather.dashboard')
    }
    
    return loggers


# Performance tracking decorator
def log_execution_time(logger: logging.Logger):
    """Decorator to log function execution time."""
    def decorator(func):
        def wrapper(*args, **kwargs):
            start_time = datetime.now()
            try:
                result = func(*args, **kwargs)
                end_time = datetime.now()
                execution_time = (end_time - start_time).total_seconds()
                logger.info(
                    f"Function {func.__name__} executed in {execution_time:.3f} seconds"
                )
                return result
            except Exception as e:
                end_time = datetime.now()
                execution_time = (end_time - start_time).total_seconds()
                logger.error(
                    f"Function {func.__name__} failed after {execution_time:.3f} seconds: {str(e)}"
                )
                raise
        return wrapper
    return decorator
