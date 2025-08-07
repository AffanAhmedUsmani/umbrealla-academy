"""
Data validation and quality assurance for weather data.
Ensures data integrity and flags anomalies before storage.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
import statistics
from dataclasses import dataclass
from enum import Enum

from src.models.weather_models import WeatherReading, WeatherMetrics, Location


class ValidationSeverity(Enum):
    """Validation issue severity levels."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class ValidationIssue:
    """Data validation issue."""
    field: str
    severity: ValidationSeverity
    message: str
    value: Any = None
    expected_range: Optional[Tuple[float, float]] = None
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.utcnow()


class WeatherDataValidator:
    """Comprehensive weather data validation."""
    
    def __init__(self):
        """Initialize the validator."""
        self.logger = logging.getLogger("weather.validation")
        
        # Define validation rules
        self.temperature_ranges = {
            'extreme_min': -89.2,    # Vostok Station record
            'extreme_max': 56.7,     # Death Valley record
            'typical_min': -50.0,    # Typical cold
            'typical_max': 50.0      # Typical hot
        }
        
        self.humidity_ranges = {
            'min': 0.0,
            'max': 100.0,
            'typical_min': 10.0,
            'typical_max': 95.0
        }
        
        self.pressure_ranges = {
            'extreme_min': 870.0,    # Typhoon Tip
            'extreme_max': 1085.7,   # Siberian High
            'typical_min': 980.0,
            'typical_max': 1040.0
        }
        
        self.wind_speed_ranges = {
            'extreme_max': 408.0,    # Mount Washington record (km/h)
            'typical_max': 120.0,    # Strong storm
            'hurricane_threshold': 119.0
        }
        
        self.visibility_ranges = {
            'min': 0.0,
            'max': 50.0,  # Excellent visibility
            'poor_threshold': 1.0
        }
    
    def validate_reading(self, reading: WeatherReading) -> List[ValidationIssue]:
        """Validate a complete weather reading."""
        issues = []
        
        # Validate basic structure
        issues.extend(self._validate_structure(reading))
        
        # Validate location
        issues.extend(self._validate_location(reading.location))
        
        # Validate weather metrics
        issues.extend(self._validate_metrics(reading.metrics))
        
        # Validate wind data
        if reading.wind:
            issues.extend(self._validate_wind(reading.wind))
        
        # Validate precipitation
        if reading.precipitation:
            issues.extend(self._validate_precipitation(reading.precipitation))
        
        # Validate clouds
        if reading.clouds:
            issues.extend(self._validate_clouds(reading.clouds))
        
        # Validate timestamp
        issues.extend(self._validate_timestamp(reading.timestamp))
        
        # Cross-field validation
        issues.extend(self._validate_consistency(reading))
        
        return issues
    
    def _validate_structure(self, reading: WeatherReading) -> List[ValidationIssue]:
        """Validate basic reading structure."""
        issues = []
        
        if not reading.location:
            issues.append(ValidationIssue(
                field="location",
                severity=ValidationSeverity.CRITICAL,
                message="Location information is missing"
            ))
        
        if not reading.metrics:
            issues.append(ValidationIssue(
                field="metrics",
                severity=ValidationSeverity.CRITICAL,
                message="Weather metrics are missing"
            ))
        
        if not reading.source:
            issues.append(ValidationIssue(
                field="source",
                severity=ValidationSeverity.ERROR,
                message="Data source is not specified"
            ))
        
        return issues
    
    def _validate_location(self, location: Location) -> List[ValidationIssue]:
        """Validate location data."""
        issues = []
        
        # Validate latitude
        if not (-90 <= location.latitude <= 90):
            issues.append(ValidationIssue(
                field="location.latitude",
                severity=ValidationSeverity.ERROR,
                message="Latitude out of valid range",
                value=location.latitude,
                expected_range=(-90, 90)
            ))
        
        # Validate longitude
        if not (-180 <= location.longitude <= 180):
            issues.append(ValidationIssue(
                field="location.longitude",
                severity=ValidationSeverity.ERROR,
                message="Longitude out of valid range",
                value=location.longitude,
                expected_range=(-180, 180)
            ))
        
        # Check for suspicious coordinates (0,0)
        if location.latitude == 0 and location.longitude == 0:
            issues.append(ValidationIssue(
                field="location.coordinates",
                severity=ValidationSeverity.WARNING,
                message="Coordinates are at (0,0) - may indicate missing data"
            ))
        
        return issues
    
    def _validate_metrics(self, metrics: WeatherMetrics) -> List[ValidationIssue]:
        """Validate weather metrics."""
        issues = []
        
        # Temperature validation
        if metrics.temperature < self.temperature_ranges['extreme_min']:
            issues.append(ValidationIssue(
                field="metrics.temperature",
                severity=ValidationSeverity.ERROR,
                message="Temperature below extreme minimum",
                value=metrics.temperature,
                expected_range=(self.temperature_ranges['extreme_min'], 
                              self.temperature_ranges['extreme_max'])
            ))
        elif metrics.temperature > self.temperature_ranges['extreme_max']:
            issues.append(ValidationIssue(
                field="metrics.temperature",
                severity=ValidationSeverity.ERROR,
                message="Temperature above extreme maximum",
                value=metrics.temperature,
                expected_range=(self.temperature_ranges['extreme_min'], 
                              self.temperature_ranges['extreme_max'])
            ))
        elif (metrics.temperature < self.temperature_ranges['typical_min'] or 
              metrics.temperature > self.temperature_ranges['typical_max']):
            issues.append(ValidationIssue(
                field="metrics.temperature",
                severity=ValidationSeverity.WARNING,
                message="Temperature outside typical range",
                value=metrics.temperature,
                expected_range=(self.temperature_ranges['typical_min'], 
                              self.temperature_ranges['typical_max'])
            ))
        
        # Feels like temperature validation
        if metrics.feels_like is not None:
            temp_diff = abs(metrics.feels_like - metrics.temperature)
            if temp_diff > 20:  # More than 20°C difference
                issues.append(ValidationIssue(
                    field="metrics.feels_like",
                    severity=ValidationSeverity.WARNING,
                    message="Large difference between temperature and feels-like",
                    value=temp_diff
                ))
        
        # Humidity validation
        if not (0 <= metrics.humidity <= 100):
            issues.append(ValidationIssue(
                field="metrics.humidity",
                severity=ValidationSeverity.ERROR,
                message="Humidity out of valid range",
                value=metrics.humidity,
                expected_range=(0, 100)
            ))
        
        # Pressure validation
        if metrics.pressure < self.pressure_ranges['extreme_min']:
            issues.append(ValidationIssue(
                field="metrics.pressure",
                severity=ValidationSeverity.WARNING,
                message="Pressure below extreme minimum",
                value=metrics.pressure,
                expected_range=(self.pressure_ranges['extreme_min'], 
                              self.pressure_ranges['extreme_max'])
            ))
        elif metrics.pressure > self.pressure_ranges['extreme_max']:
            issues.append(ValidationIssue(
                field="metrics.pressure",
                severity=ValidationSeverity.WARNING,
                message="Pressure above extreme maximum",
                value=metrics.pressure,
                expected_range=(self.pressure_ranges['extreme_min'], 
                              self.pressure_ranges['extreme_max'])
            ))
        
        # Visibility validation
        if metrics.visibility is not None:
            if metrics.visibility < 0:
                issues.append(ValidationIssue(
                    field="metrics.visibility",
                    severity=ValidationSeverity.ERROR,
                    message="Negative visibility value",
                    value=metrics.visibility
                ))
            elif metrics.visibility > self.visibility_ranges['max']:
                issues.append(ValidationIssue(
                    field="metrics.visibility",
                    severity=ValidationSeverity.WARNING,
                    message="Visibility above typical maximum",
                    value=metrics.visibility,
                    expected_range=(0, self.visibility_ranges['max'])
                ))
        
        # UV Index validation
        if metrics.uv_index is not None:
            if metrics.uv_index < 0:
                issues.append(ValidationIssue(
                    field="metrics.uv_index",
                    severity=ValidationSeverity.ERROR,
                    message="Negative UV index",
                    value=metrics.uv_index
                ))
            elif metrics.uv_index > 15:  # Extreme UV is typically 11+
                issues.append(ValidationIssue(
                    field="metrics.uv_index",
                    severity=ValidationSeverity.WARNING,
                    message="Unusually high UV index",
                    value=metrics.uv_index
                ))
        
        return issues
    
    def _validate_wind(self, wind) -> List[ValidationIssue]:
        """Validate wind data."""
        issues = []
        
        # Wind speed validation
        if wind.speed < 0:
            issues.append(ValidationIssue(
                field="wind.speed",
                severity=ValidationSeverity.ERROR,
                message="Negative wind speed",
                value=wind.speed
            ))
        elif wind.speed > self.wind_speed_ranges['extreme_max']:
            issues.append(ValidationIssue(
                field="wind.speed",
                severity=ValidationSeverity.WARNING,
                message="Wind speed above extreme maximum",
                value=wind.speed,
                expected_range=(0, self.wind_speed_ranges['extreme_max'])
            ))
        elif wind.speed > self.wind_speed_ranges['hurricane_threshold']:
            issues.append(ValidationIssue(
                field="wind.speed",
                severity=ValidationSeverity.INFO,
                message="Hurricane-force winds detected",
                value=wind.speed
            ))
        
        # Wind direction validation
        if wind.degree is not None:
            if not (0 <= wind.degree <= 360):
                issues.append(ValidationIssue(
                    field="wind.degree",
                    severity=ValidationSeverity.ERROR,
                    message="Wind direction out of valid range",
                    value=wind.degree,
                    expected_range=(0, 360)
                ))
        
        # Wind gust validation
        if wind.gust is not None:
            if wind.gust < wind.speed:
                issues.append(ValidationIssue(
                    field="wind.gust",
                    severity=ValidationSeverity.WARNING,
                    message="Wind gust lower than sustained wind speed",
                    value=wind.gust
                ))
            elif wind.gust > wind.speed * 2:
                issues.append(ValidationIssue(
                    field="wind.gust",
                    severity=ValidationSeverity.WARNING,
                    message="Wind gust significantly higher than sustained speed",
                    value=wind.gust
                ))
        
        return issues
    
    def _validate_precipitation(self, precip) -> List[ValidationIssue]:
        """Validate precipitation data."""
        issues = []
        
        # Check for negative values
        for field, value in [
            ("amount_1h", precip.amount_1h),
            ("amount_3h", precip.amount_3h),
            ("amount_24h", precip.amount_24h)
        ]:
            if value is not None and value < 0:
                issues.append(ValidationIssue(
                    field=f"precipitation.{field}",
                    severity=ValidationSeverity.ERROR,
                    message="Negative precipitation amount",
                    value=value
                ))
        
        # Check for unreasonable amounts
        if precip.amount_1h is not None and precip.amount_1h > 100:  # 100mm in 1 hour is extreme
            issues.append(ValidationIssue(
                field="precipitation.amount_1h",
                severity=ValidationSeverity.WARNING,
                message="Extreme precipitation amount for 1 hour",
                value=precip.amount_1h
            ))
        
        # Check probability range
        if precip.probability is not None:
            if not (0 <= precip.probability <= 100):
                issues.append(ValidationIssue(
                    field="precipitation.probability",
                    severity=ValidationSeverity.ERROR,
                    message="Precipitation probability out of valid range",
                    value=precip.probability,
                    expected_range=(0, 100)
                ))
        
        return issues
    
    def _validate_clouds(self, clouds) -> List[ValidationIssue]:
        """Validate cloud data."""
        issues = []
        
        # Check coverage values
        for field, value in [
            ("coverage", clouds.coverage),
            ("low", clouds.low),
            ("mid", clouds.mid),
            ("high", clouds.high)
        ]:
            if value is not None:
                if not (0 <= value <= 100):
                    issues.append(ValidationIssue(
                        field=f"clouds.{field}",
                        severity=ValidationSeverity.ERROR,
                        message="Cloud coverage out of valid range",
                        value=value,
                        expected_range=(0, 100)
                    ))
        
        return issues
    
    def _validate_timestamp(self, timestamp: datetime) -> List[ValidationIssue]:
        """Validate timestamp."""
        issues = []
        
        now = datetime.utcnow()
        
        # Check if timestamp is in the future
        if timestamp > now + timedelta(minutes=5):  # Allow 5 minutes tolerance
            issues.append(ValidationIssue(
                field="timestamp",
                severity=ValidationSeverity.WARNING,
                message="Timestamp is in the future",
                value=timestamp
            ))
        
        # Check if timestamp is too old
        if timestamp < now - timedelta(hours=24):
            issues.append(ValidationIssue(
                field="timestamp",
                severity=ValidationSeverity.WARNING,
                message="Timestamp is more than 24 hours old",
                value=timestamp
            ))
        
        return issues
    
    def _validate_consistency(self, reading: WeatherReading) -> List[ValidationIssue]:
        """Validate data consistency across fields."""
        issues = []
        
        # Temperature and humidity consistency
        metrics = reading.metrics
        
        # Very low humidity with precipitation
        if (reading.precipitation and reading.precipitation.amount_1h and 
            reading.precipitation.amount_1h > 0 and metrics.humidity < 30):
            issues.append(ValidationIssue(
                field="consistency.humidity_precipitation",
                severity=ValidationSeverity.WARNING,
                message="Low humidity with precipitation present"
            ))
        
        # High pressure with stormy conditions
        if (metrics.pressure > 1030 and 
            reading.condition.value in ['thunderstorm', 'rain']):
            issues.append(ValidationIssue(
                field="consistency.pressure_condition",
                severity=ValidationSeverity.WARNING,
                message="High pressure with stormy conditions"
            ))
        
        # Low visibility with clear conditions
        if (metrics.visibility and metrics.visibility < 5 and
            reading.condition.value == 'clear'):
            issues.append(ValidationIssue(
                field="consistency.visibility_condition",
                severity=ValidationSeverity.WARNING,
                message="Low visibility with clear conditions"
            ))
        
        return issues
    
    def is_valid(self, reading: WeatherReading, 
                 allow_warnings: bool = True) -> bool:
        """Check if reading is valid for storage."""
        issues = self.validate_reading(reading)
        
        # Check for critical or error issues
        for issue in issues:
            if issue.severity in [ValidationSeverity.CRITICAL, ValidationSeverity.ERROR]:
                return False
            if not allow_warnings and issue.severity == ValidationSeverity.WARNING:
                return False
        
        return True
    
    def get_data_quality_score(self, reading: WeatherReading) -> float:
        """Calculate data quality score (0-1)."""
        issues = self.validate_reading(reading)
        
        if not issues:
            return 1.0
        
        # Weight issues by severity
        penalty = 0
        for issue in issues:
            if issue.severity == ValidationSeverity.CRITICAL:
                penalty += 0.5
            elif issue.severity == ValidationSeverity.ERROR:
                penalty += 0.3
            elif issue.severity == ValidationSeverity.WARNING:
                penalty += 0.1
            else:  # INFO
                penalty += 0.05
        
        # Calculate score
        score = max(0.0, 1.0 - penalty)
        return score
    
    def filter_valid_readings(self, readings: List[WeatherReading],
                            min_quality_score: float = 0.7) -> List[WeatherReading]:
        """Filter readings based on quality score."""
        valid_readings = []
        
        for reading in readings:
            if self.is_valid(reading):
                quality_score = self.get_data_quality_score(reading)
                if quality_score >= min_quality_score:
                    reading.data_quality = quality_score
                    valid_readings.append(reading)
                else:
                    self.logger.warning(
                        f"Reading filtered due to low quality score: {quality_score:.2f}"
                    )
            else:
                self.logger.error("Reading failed validation - rejected")
        
        return valid_readings


class DataQualityMonitor:
    """Monitor data quality trends and patterns."""
    
    def __init__(self):
        """Initialize the quality monitor."""
        self.logger = logging.getLogger("weather.quality_monitor")
        self.validator = WeatherDataValidator()
        self.quality_history: List[Dict[str, Any]] = []
    
    def analyze_batch_quality(self, readings: List[WeatherReading]) -> Dict[str, Any]:
        """Analyze quality of a batch of readings."""
        if not readings:
            return {"total_readings": 0, "quality_stats": {}}
        
        quality_scores = []
        issue_counts = {severity.value: 0 for severity in ValidationSeverity}
        source_quality = {}
        
        for reading in readings:
            # Calculate quality score
            score = self.validator.get_data_quality_score(reading)
            quality_scores.append(score)
            
            # Count issues by severity
            issues = self.validator.validate_reading(reading)
            for issue in issues:
                issue_counts[issue.severity.value] += 1
            
            # Track quality by source
            if reading.source not in source_quality:
                source_quality[reading.source] = []
            source_quality[reading.source].append(score)
        
        # Calculate statistics
        avg_quality = statistics.mean(quality_scores) if quality_scores else 0
        median_quality = statistics.median(quality_scores) if quality_scores else 0
        min_quality = min(quality_scores) if quality_scores else 0
        max_quality = max(quality_scores) if quality_scores else 0
        
        # Source-specific stats
        source_stats = {}
        for source, scores in source_quality.items():
            source_stats[source] = {
                "count": len(scores),
                "avg_quality": statistics.mean(scores),
                "min_quality": min(scores),
                "max_quality": max(scores)
            }
        
        analysis = {
            "total_readings": len(readings),
            "quality_stats": {
                "average": round(avg_quality, 3),
                "median": round(median_quality, 3),
                "minimum": round(min_quality, 3),
                "maximum": round(max_quality, 3),
                "std_dev": round(statistics.stdev(quality_scores), 3) if len(quality_scores) > 1 else 0
            },
            "issue_counts": issue_counts,
            "source_quality": source_stats,
            "valid_readings": len([s for s in quality_scores if s >= 0.7]),
            "timestamp": datetime.utcnow()
        }
        
        # Store in history
        self.quality_history.append(analysis)
        
        # Keep only last 100 analyses
        if len(self.quality_history) > 100:
            self.quality_history = self.quality_history[-100:]
        
        return analysis
    
    def get_quality_trends(self, hours: int = 24) -> Dict[str, Any]:
        """Get quality trends over specified time period."""
        cutoff_time = datetime.utcnow() - timedelta(hours=hours)
        
        recent_analyses = [
            analysis for analysis in self.quality_history
            if analysis["timestamp"] > cutoff_time
        ]
        
        if not recent_analyses:
            return {"trend": "no_data", "analyses_count": 0}
        
        # Calculate trend
        quality_scores = [analysis["quality_stats"]["average"] for analysis in recent_analyses]
        
        if len(quality_scores) >= 2:
            # Simple linear trend
            x = list(range(len(quality_scores)))
            y = quality_scores
            
            # Calculate slope
            n = len(x)
            slope = (n * sum(x[i] * y[i] for i in range(n)) - sum(x) * sum(y)) / (n * sum(x[i]**2 for i in range(n)) - sum(x)**2)
            
            if slope > 0.01:
                trend = "improving"
            elif slope < -0.01:
                trend = "degrading"
            else:
                trend = "stable"
        else:
            trend = "insufficient_data"
        
        return {
            "trend": trend,
            "slope": slope if len(quality_scores) >= 2 else None,
            "analyses_count": len(recent_analyses),
            "current_quality": quality_scores[-1] if quality_scores else None,
            "average_quality": statistics.mean(quality_scores) if quality_scores else None
        }
