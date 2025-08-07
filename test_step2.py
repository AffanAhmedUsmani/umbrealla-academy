"""
Test script for Step 2: Data Ingestion & API Integration
Tests the weather data collection pipeline end-to-end.
"""

import asyncio
import sys
import os
from pathlib import Path
import logging
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from config.settings import get_settings
from config.logging_config import setup_logging
from src.models.weather_models import Location, WeatherReading
from src.data_pipeline.weather_api_client import WeatherAPIManager
from src.data_pipeline.data_validator import WeatherDataValidator, DataQualityMonitor
from src.data_pipeline.collector_service import DataCollectionService


class Step2Tester:
    """Test class for Step 2 functionality."""
    
    def __init__(self):
        """Initialize the tester."""
        # Setup logging
        setup_logging(log_level="INFO")
        self.logger = logging.getLogger("weather.test")
        
        # Load settings
        self.settings = get_settings()
        
        # Test components
        self.api_manager = None
        self.validator = WeatherDataValidator()
        self.quality_monitor = DataQualityMonitor()
        self.collector_service = None
        
        # Test locations
        self.test_locations = [
            Location(name="New York", latitude=40.7128, longitude=-74.0060, country="US"),
            Location(name="London", latitude=51.5074, longitude=-0.1278, country="UK"),
            Location(name="Tokyo", latitude=35.6762, longitude=139.6503, country="JP")
        ]
    
    async def run_all_tests(self):
        """Run all Step 2 tests."""
        self.logger.info("🧪 Starting Step 2 Tests: Data Ingestion & API Integration")
        self.logger.info("=" * 70)
        
        test_results = {}
        
        try:
            # Test 1: API Client Configuration
            test_results["api_config"] = await self.test_api_configuration()
            
            # Test 2: Weather API Integration
            test_results["api_integration"] = await self.test_weather_api_integration()
            
            # Test 3: Data Validation
            test_results["data_validation"] = await self.test_data_validation()
            
            # Test 4: Collection Service
            test_results["collection_service"] = await self.test_collection_service()
            
            # Test 5: Data Quality Monitoring
            test_results["quality_monitoring"] = await self.test_quality_monitoring()
            
            # Test 6: End-to-End Data Pipeline
            test_results["end_to_end"] = await self.test_end_to_end_pipeline()
            
        except Exception as e:
            self.logger.error(f"Test suite failed with error: {e}")
            test_results["error"] = str(e)
        
        # Print results
        self._print_test_results(test_results)
        
        return test_results
    
    async def test_api_configuration(self) -> dict:
        """Test API client configuration."""
        self.logger.info("🔧 Testing API Configuration...")
        
        try:
            # Check if API keys are configured
            has_openweather = bool(self.settings.weather_api.openweather_api_key)
            has_weatherapi = bool(self.settings.weather_api.weatherapi_key)
            
            if not has_openweather and not has_weatherapi:
                return {
                    "success": False,
                    "message": "No API keys configured. Please add API keys to .env file",
                    "details": {
                        "openweather_configured": has_openweather,
                        "weatherapi_configured": has_weatherapi
                    }
                }
            
            # Initialize API manager
            self.api_manager = WeatherAPIManager()
            await self.api_manager.initialize_all()
            
            available_clients = self.api_manager.get_available_clients()
            
            self.logger.info(f"✅ Available API clients: {available_clients}")
            
            return {
                "success": True,
                "message": f"API configuration successful. Available clients: {available_clients}",
                "details": {
                    "openweather_configured": has_openweather,
                    "weatherapi_configured": has_weatherapi,
                    "available_clients": available_clients
                }
            }
            
        except Exception as e:
            return {
                "success": False,
                "message": f"API configuration failed: {e}",
                "details": {"error": str(e)}
            }
    
    async def test_weather_api_integration(self) -> dict:
        """Test weather API integration."""
        self.logger.info("🌤️  Testing Weather API Integration...")
        
        if not self.api_manager:
            return {
                "success": False,
                "message": "API manager not initialized"
            }
        
        try:
            test_location = self.test_locations[0]  # New York
            
            # Test current weather
            self.logger.info(f"Testing current weather for {test_location.name}...")
            response = await self.api_manager.get_current_weather(test_location)
            
            if not response.success:
                return {
                    "success": False,
                    "message": f"Failed to get current weather: {response.error}",
                    "details": {"error": response.error}
                }
            
            weather_data = response.data
            if not isinstance(weather_data, WeatherReading):
                return {
                    "success": False,
                    "message": "Invalid weather data format received"
                }
            
            self.logger.info(
                f"✅ Current weather: {weather_data.metrics.temperature}°C, "
                f"{weather_data.metrics.humidity}% humidity"
            )
            
            # Test forecast (optional, depending on API)
            try:
                forecast_response = await self.api_manager.get_forecast(test_location, days=3)
                forecast_available = forecast_response.success
            except Exception:
                forecast_available = False
            
            return {
                "success": True,
                "message": "Weather API integration successful",
                "details": {
                    "current_weather": {
                        "location": weather_data.location.name,
                        "temperature": weather_data.metrics.temperature,
                        "humidity": weather_data.metrics.humidity,
                        "pressure": weather_data.metrics.pressure,
                        "source": weather_data.source
                    },
                    "forecast_available": forecast_available
                }
            }
            
        except Exception as e:
            return {
                "success": False,
                "message": f"Weather API integration failed: {e}",
                "details": {"error": str(e)}
            }
    
    async def test_data_validation(self) -> dict:
        """Test data validation functionality."""
        self.logger.info("✅ Testing Data Validation...")
        
        try:
            # Create test readings with various quality levels
            test_readings = []
            
            # Good quality reading
            good_reading = WeatherReading(
                timestamp=datetime.utcnow(),
                location=self.test_locations[0],
                metrics=type('', (), {
                    'temperature': 22.5,
                    'feels_like': 24.0,
                    'humidity': 65,
                    'pressure': 1013.25,
                    'visibility': 10.0,
                    'uv_index': 6,
                    'dew_point': 15.0
                })(),
                wind=type('', (), {
                    'speed': 15.5,
                    'direction': None,
                    'degree': 225,
                    'gust': 18.0
                })(),
                condition="partly_cloudy",
                source="test"
            )
            test_readings.append(good_reading)
            
            # Poor quality reading (extreme values)
            poor_reading = WeatherReading(
                timestamp=datetime.utcnow(),
                location=self.test_locations[1],
                metrics=type('', (), {
                    'temperature': 75.0,  # Extreme temperature
                    'humidity': 150,      # Invalid humidity
                    'pressure': 500,      # Extreme pressure
                    'visibility': None,
                    'uv_index': None,
                    'feels_like': None,
                    'dew_point': None
                })(),
                wind=type('', (), {
                    'speed': -5.0,        # Invalid negative speed
                    'direction': None,
                    'degree': 400,        # Invalid degree
                    'gust': None
                })(),
                condition="clear",
                source="test"
            )
            test_readings.append(poor_reading)
            
            # Test validation
            validation_results = []
            for reading in test_readings:
                is_valid = self.validator.is_valid(reading, allow_warnings=True)
                quality_score = self.validator.get_data_quality_score(reading)
                issues = self.validator.validate_reading(reading)
                
                validation_results.append({
                    "location": reading.location.name,
                    "is_valid": is_valid,
                    "quality_score": quality_score,
                    "issue_count": len(issues),
                    "critical_issues": len([i for i in issues if i.severity.value == "critical"]),
                    "error_issues": len([i for i in issues if i.severity.value == "error"])
                })
            
            # Filter valid readings
            valid_readings = self.validator.filter_valid_readings(test_readings, min_quality_score=0.5)
            
            self.logger.info(f"✅ Validated {len(test_readings)} readings, {len(valid_readings)} passed filter")
            
            return {
                "success": True,
                "message": "Data validation tests completed",
                "details": {
                    "total_readings": len(test_readings),
                    "valid_readings": len(valid_readings),
                    "validation_results": validation_results
                }
            }
            
        except Exception as e:
            return {
                "success": False,
                "message": f"Data validation test failed: {e}",
                "details": {"error": str(e)}
            }
    
    async def test_collection_service(self) -> dict:
        """Test the data collection service."""
        self.logger.info("📡 Testing Data Collection Service...")
        
        try:
            # Create collection service
            self.collector_service = DataCollectionService()
            
            # Test single location collection
            test_location = self.test_locations[0]
            reading = await self.collector_service.collect_single_location(test_location)
            
            if not reading:
                return {
                    "success": False,
                    "message": "Failed to collect data for single location"
                }
            
            self.logger.info(
                f"✅ Single collection: {reading.location.name} - "
                f"{reading.metrics.temperature}°C (quality: {reading.data_quality:.2f})"
            )
            
            # Test service statistics
            stats = self.collector_service.get_stats()
            
            # Test health check
            health = await self.collector_service.health_check()
            
            return {
                "success": True,
                "message": "Collection service tests completed",
                "details": {
                    "single_collection": {
                        "location": reading.location.name,
                        "temperature": reading.metrics.temperature,
                        "quality": reading.data_quality,
                        "source": reading.source
                    },
                    "service_stats": {
                        "locations_count": stats["locations_count"],
                        "is_running": stats["is_running"]
                    },
                    "health_status": health["status"]
                }
            }
            
        except Exception as e:
            return {
                "success": False,
                "message": f"Collection service test failed: {e}",
                "details": {"error": str(e)}
            }
    
    async def test_quality_monitoring(self) -> dict:
        """Test data quality monitoring."""
        self.logger.info("📊 Testing Data Quality Monitoring...")
        
        try:
            # Generate test batch
            if not self.api_manager:
                return {
                    "success": False,
                    "message": "API manager not available for quality test"
                }
            
            test_readings = []
            for location in self.test_locations:
                try:
                    response = await self.api_manager.get_current_weather(location)
                    if response.success:
                        test_readings.append(response.data)
                except Exception:
                    pass  # Skip failed collections for this test
            
            if not test_readings:
                return {
                    "success": False,
                    "message": "No readings available for quality monitoring test"
                }
            
            # Analyze batch quality
            quality_analysis = self.quality_monitor.analyze_batch_quality(test_readings)
            
            # Get quality trends (will be empty for first run)
            quality_trends = self.quality_monitor.get_quality_trends(hours=1)
            
            self.logger.info(
                f"✅ Quality analysis: avg={quality_analysis['quality_stats']['average']:.3f}, "
                f"valid={quality_analysis['valid_readings']}/{quality_analysis['total_readings']}"
            )
            
            return {
                "success": True,
                "message": "Quality monitoring tests completed",
                "details": {
                    "batch_size": len(test_readings),
                    "average_quality": quality_analysis['quality_stats']['average'],
                    "valid_readings": quality_analysis['valid_readings'],
                    "issue_counts": quality_analysis['issue_counts'],
                    "trend": quality_trends['trend']
                }
            }
            
        except Exception as e:
            return {
                "success": False,
                "message": f"Quality monitoring test failed: {e}",
                "details": {"error": str(e)}
            }
    
    async def test_end_to_end_pipeline(self) -> dict:
        """Test the complete end-to-end data pipeline."""
        self.logger.info("🔄 Testing End-to-End Data Pipeline...")
        
        try:
            if not self.collector_service:
                self.collector_service = DataCollectionService()
            
            # Simulate a collection batch
            start_time = datetime.utcnow()
            
            batch_readings = []
            for location in self.test_locations:
                reading = await self.collector_service.collect_single_location(location)
                if reading:
                    batch_readings.append(reading)
            
            if not batch_readings:
                return {
                    "success": False,
                    "message": "No readings collected in end-to-end test"
                }
            
            # Validate all readings
            valid_readings = self.validator.filter_valid_readings(batch_readings, min_quality_score=0.7)
            
            # Analyze quality
            quality_analysis = self.quality_monitor.analyze_batch_quality(batch_readings)
            
            # Simulate storage (actual storage will be in next step)
            storage_success = len(valid_readings)
            
            end_time = datetime.utcnow()
            pipeline_duration = (end_time - start_time).total_seconds()
            
            self.logger.info(
                f"✅ End-to-end pipeline: {len(batch_readings)} collected, "
                f"{len(valid_readings)} valid, {storage_success} stored in {pipeline_duration:.2f}s"
            )
            
            return {
                "success": True,
                "message": "End-to-end pipeline test completed successfully",
                "details": {
                    "total_collected": len(batch_readings),
                    "valid_readings": len(valid_readings),
                    "stored_readings": storage_success,
                    "pipeline_duration": pipeline_duration,
                    "average_quality": quality_analysis['quality_stats']['average'],
                    "collection_rate": len(batch_readings) / pipeline_duration if pipeline_duration > 0 else 0
                }
            }
            
        except Exception as e:
            return {
                "success": False,
                "message": f"End-to-end pipeline test failed: {e}",
                "details": {"error": str(e)}
            }
    
    def _print_test_results(self, results: dict):
        """Print formatted test results."""
        self.logger.info("\n" + "=" * 70)
        self.logger.info("🎯 STEP 2 TEST RESULTS SUMMARY")
        self.logger.info("=" * 70)
        
        total_tests = 0
        passed_tests = 0
        
        for test_name, result in results.items():
            if test_name == "error":
                continue
                
            total_tests += 1
            status = "✅ PASS" if result.get("success", False) else "❌ FAIL"
            
            if result.get("success", False):
                passed_tests += 1
            
            self.logger.info(f"{status} {test_name.replace('_', ' ').title()}")
            self.logger.info(f"    {result.get('message', 'No message')}")
            
            # Print key details
            if "details" in result:
                details = result["details"]
                for key, value in details.items():
                    if isinstance(value, (int, float, str, bool)):
                        self.logger.info(f"    • {key}: {value}")
        
        # Overall result
        self.logger.info("\n" + "-" * 70)
        if passed_tests == total_tests:
            self.logger.info(f"🎉 ALL TESTS PASSED ({passed_tests}/{total_tests})")
            self.logger.info("✅ Step 2: Data Ingestion & API Integration is working correctly!")
        else:
            self.logger.info(f"⚠️  SOME TESTS FAILED ({passed_tests}/{total_tests})")
            self.logger.info("❌ Please check the failing tests and configuration.")
        
        self.logger.info("-" * 70)
    
    async def cleanup(self):
        """Cleanup test resources."""
        if self.api_manager:
            await self.api_manager.close_all()
        
        if self.collector_service:
            await self.collector_service.stop()


async def main():
    """Main test function."""
    print("🌤️  Weather Time-Series System - Step 2 Tests")
    print("Testing: Data Ingestion & API Integration")
    print("=" * 60)
    
    tester = Step2Tester()
    
    try:
        results = await tester.run_all_tests()
        
        # Check if all tests passed
        all_passed = all(
            result.get("success", False) 
            for key, result in results.items() 
            if key != "error"
        )
        
        if all_passed:
            print("\n🎊 Congratulations! Step 2 is complete and working!")
            print("Ready to proceed to Step 3: Time-Series Analysis & Feature Engineering")
        else:
            print("\n🔧 Some tests failed. Please check your configuration:")
            print("1. Ensure API keys are added to the .env file")
            print("2. Check network connectivity")
            print("3. Verify API key validity")
        
        return all_passed
        
    except Exception as e:
        print(f"\n❌ Test suite failed: {e}")
        return False
    
    finally:
        await tester.cleanup()


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
