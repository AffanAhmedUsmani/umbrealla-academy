"""
Step 2 Demo Script: Data Ingestion & API Integration
Demonstrates the weather data collection pipeline capabilities.
"""

import asyncio
import sys
import os
from pathlib import Path
import logging
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from config.settings import get_settings
from config.logging_config import setup_logging
from src.models.weather_models import Location


async def run_step2_demo():
    """Run Step 2 demonstration."""
    print("🌤️  Weather Time-Series System")
    print("=" * 60)
    print("📦 STEP 2: Data Ingestion & API Integration")
    print("=" * 60)
    print()
    
    # Setup logging
    setup_logging(log_level="INFO")
    logger = logging.getLogger("weather.demo")
    
    # Load settings
    settings = get_settings()
    
    print("🔧 Configuration:")
    print(f"   • Debug Mode: {settings.debug}")
    print(f"   • Log Level: {settings.log_level}")
    print(f"   • API Host: {settings.api.host}:{settings.api.port}")
    print()
    
    # Check for API keys
    api_keys_available = []
    if settings.weather_api.openweather_api_key:
        api_keys_available.append("OpenWeatherMap")
    if settings.weather_api.weatherapi_key:
        api_keys_available.append("WeatherAPI")
    
    if api_keys_available:
        print(f"🔑 Available API Sources: {', '.join(api_keys_available)}")
    else:
        print("⚠️  No API keys configured - using mock data mode")
    
    print()
    
    # Demo locations
    demo_locations = [
        Location(name="New York", latitude=40.7128, longitude=-74.0060, country="US"),
        Location(name="London", latitude=51.5074, longitude=-0.1278, country="UK"),
        Location(name="Tokyo", latitude=35.6762, longitude=139.6503, country="JP"),
        Location(name="Sydney", latitude=-33.8688, longitude=151.2093, country="AU"),
        Location(name="Paris", latitude=48.8566, longitude=2.3522, country="FR")
    ]
    
    print("🗺️  Demo Locations:")
    for i, loc in enumerate(demo_locations, 1):
        print(f"   {i}. {loc.name}, {loc.country} ({loc.latitude:.4f}, {loc.longitude:.4f})")
    print()
    
    # Component demonstrations
    print("🧪 Available Demonstrations:")
    print("   1. API Client Integration")
    print("   2. Data Validation Pipeline")
    print("   3. Collection Service")
    print("   4. Quality Monitoring")
    print("   5. Full Data Pipeline")
    print("   6. REST API Server")
    print("   7. Run All Tests")
    print()
    
    # Interactive menu
    while True:
        try:
            choice = input("Select demo (1-7) or 'q' to quit: ").strip().lower()
            
            if choice == 'q':
                break
            elif choice == '1':
                await demo_api_integration(demo_locations[:2])
            elif choice == '2':
                await demo_data_validation(demo_locations[:1])
            elif choice == '3':
                await demo_collection_service(demo_locations[:3])
            elif choice == '4':
                await demo_quality_monitoring(demo_locations[:2])
            elif choice == '5':
                await demo_full_pipeline(demo_locations)
            elif choice == '6':
                await demo_api_server()
            elif choice == '7':
                await run_all_tests()
            else:
                print("Invalid choice. Please select 1-7 or 'q'.")
                
        except KeyboardInterrupt:
            print("\n\n👋 Demo interrupted by user")
            break
        except Exception as e:
            print(f"\n❌ Demo error: {e}")
    
    print("\n✅ Step 2 demonstration complete!")
    print("Ready for Step 3: Time-Series Analysis & Feature Engineering")


async def demo_api_integration(locations):
    """Demo API client integration."""
    print("\n🌐 API Client Integration Demo")
    print("-" * 40)
    
    try:
        from src.data_pipeline.weather_api_client import WeatherAPIManager
        
        api_manager = WeatherAPIManager()
        await api_manager.initialize_all()
        
        available_clients = api_manager.get_available_clients()
        print(f"Available API clients: {available_clients}")
        
        if not available_clients:
            print("⚠️  No API clients available - check API keys")
            return
        
        for location in locations:
            print(f"\nFetching weather for {location.name}...")
            
            response = await api_manager.get_current_weather(location)
            
            if response.success:
                data = response.data
                print(f"✅ {data.location.name}: {data.metrics.temperature}°C")
                print(f"   • Humidity: {data.metrics.humidity}%")
                print(f"   • Source: {data.source}")
                print(f"   • Quality: {data.data_quality:.3f}")
            else:
                print(f"❌ Failed: {response.error}")
        
        await api_manager.close_all()
        
    except Exception as e:
        print(f"❌ API integration demo failed: {e}")


async def demo_data_validation(locations):
    """Demo data validation pipeline."""
    print("\n✅ Data Validation Demo")
    print("-" * 40)
    
    try:
        from src.data_pipeline.data_validator import WeatherDataValidator
        from src.data_pipeline.weather_api_client import WeatherAPIManager
        
        validator = WeatherDataValidator()
        api_manager = WeatherAPIManager()
        await api_manager.initialize_all()
        
        for location in locations:
            print(f"\nTesting validation for {location.name}...")
            
            response = await api_manager.get_current_weather(location)
            if response.success:
                reading = response.data
                
                # Validate reading
                is_valid = validator.is_valid(reading)
                quality_score = validator.get_data_quality_score(reading)
                issues = validator.validate_reading(reading)
                
                print(f"✅ Valid: {is_valid}")
                print(f"📊 Quality Score: {quality_score:.3f}")
                print(f"⚠️  Issues: {len(issues)}")
                
                for issue in issues[:3]:  # Show first 3 issues
                    print(f"   • {issue.severity.value.upper()}: {issue.message}")
            
        await api_manager.close_all()
        
    except Exception as e:
        print(f"❌ Validation demo failed: {e}")


async def demo_collection_service(locations):
    """Demo collection service."""
    print("\n📡 Collection Service Demo")
    print("-" * 40)
    
    try:
        from src.data_pipeline.collector_service import DataCollectionService
        
        collector = DataCollectionService()
        
        # Add locations
        for location in locations:
            collector.add_location(location)
        
        print(f"Added {len(locations)} locations to collector")
        
        # Collect data for single location
        print(f"\nSingle collection test:")
        reading = await collector.collect_single_location(locations[0])
        
        if reading:
            print(f"✅ {reading.location.name}: {reading.metrics.temperature}°C")
            print(f"   • Quality: {reading.data_quality:.3f}")
        else:
            print("❌ Collection failed")
        
        # Service stats
        stats = collector.get_stats()
        print(f"\nService stats:")
        print(f"   • Locations: {stats['locations_count']}")
        print(f"   • Running: {stats['is_running']}")
        
        # Health check
        health = await collector.health_check()
        print(f"   • Health: {health['status']}")
        
        await collector.stop()
        
    except Exception as e:
        print(f"❌ Collection service demo failed: {e}")


async def demo_quality_monitoring(locations):
    """Demo quality monitoring."""
    print("\n📊 Quality Monitoring Demo")
    print("-" * 40)
    
    try:
        from src.data_pipeline.data_validator import DataQualityMonitor
        from src.data_pipeline.weather_api_client import WeatherAPIManager
        
        monitor = DataQualityMonitor()
        api_manager = WeatherAPIManager()
        await api_manager.initialize_all()
        
        # Collect readings
        readings = []
        for location in locations:
            response = await api_manager.get_current_weather(location)
            if response.success:
                readings.append(response.data)
        
        if readings:
            # Analyze batch quality
            analysis = monitor.analyze_batch_quality(readings)
            
            print(f"Batch Analysis ({len(readings)} readings):")
            print(f"   • Average Quality: {analysis['quality_stats']['average']:.3f}")
            print(f"   • Valid Readings: {analysis['valid_readings']}")
            print(f"   • Total Issues: {sum(analysis['issue_counts'].values())}")
            
            # Quality trends
            trends = monitor.get_quality_trends(hours=1)
            print(f"   • Quality Trend: {trends['trend']}")
        
        await api_manager.close_all()
        
    except Exception as e:
        print(f"❌ Quality monitoring demo failed: {e}")


async def demo_full_pipeline(locations):
    """Demo full data pipeline."""
    print("\n🔄 Full Data Pipeline Demo")
    print("-" * 40)
    
    try:
        from src.data_pipeline.collector_service import DataCollectionService
        from src.data_pipeline.data_validator import WeatherDataValidator, DataQualityMonitor
        
        # Initialize components
        collector = DataCollectionService()
        validator = WeatherDataValidator()
        monitor = DataQualityMonitor()
        
        print(f"Pipeline test with {len(locations)} locations:")
        
        # Collect all readings
        start_time = datetime.utcnow()
        
        readings = []
        for location in locations:
            reading = await collector.collect_single_location(location)
            if reading:
                readings.append(reading)
        
        collection_time = (datetime.utcnow() - start_time).total_seconds()
        
        print(f"✅ Collected {len(readings)} readings in {collection_time:.2f}s")
        
        # Validate readings
        valid_readings = validator.filter_valid_readings(readings, min_quality_score=0.7)
        print(f"✅ {len(valid_readings)} readings passed validation")
        
        # Quality analysis
        if readings:
            analysis = monitor.analyze_batch_quality(readings)
            print(f"📊 Average quality: {analysis['quality_stats']['average']:.3f}")
        
        # Simulate storage (would be real in next step)
        print(f"💾 {len(valid_readings)} readings ready for storage")
        
        await collector.stop()
        
    except Exception as e:
        print(f"❌ Full pipeline demo failed: {e}")


async def demo_api_server():
    """Demo API server startup information."""
    print("\n🌐 REST API Server Demo")
    print("-" * 40)
    
    try:
        settings = get_settings()
        
        print("API Server Information:")
        print(f"   • Host: {settings.api.host}")
        print(f"   • Port: {settings.api.port}")
        print(f"   • Debug: {settings.api.debug}")
        print()
        print("Available Endpoints:")
        print(f"   • Health Check: http://{settings.api.host}:{settings.api.port}/health")
        print(f"   • Documentation: http://{settings.api.host}:{settings.api.port}/docs")
        print(f"   • Current Weather: POST /weather/current")
        print(f"   • Batch Collection: POST /weather/batch")
        print(f"   • Quality Analysis: POST /quality/analysis")
        print(f"   • Service Stats: GET /stats")
        print()
        print("To start the API server, run:")
        print("   python src/api/api_endpoints.py")
        print()
        
        # Check if required packages are available
        try:
            import fastapi
            import uvicorn
            print("✅ FastAPI dependencies available")
        except ImportError as e:
            print(f"⚠️  Missing dependencies: {e}")
            print("   Install with: pip install fastapi uvicorn")
        
    except Exception as e:
        print(f"❌ API server demo failed: {e}")


async def run_all_tests():
    """Run the comprehensive test suite."""
    print("\n🧪 Running Complete Test Suite")
    print("-" * 40)
    
    try:
        # Import and run the test script
        from test_step2 import Step2Tester
        
        tester = Step2Tester()
        results = await tester.run_all_tests()
        await tester.cleanup()
        
        # Summary
        passed = sum(1 for result in results.values() if result.get("success", False))
        total = len([k for k in results.keys() if k != "error"])
        
        print(f"\n🎯 Test Results: {passed}/{total} passed")
        
        if passed == total:
            print("🎉 All tests passed! Step 2 is working correctly!")
        else:
            print("⚠️  Some tests failed. Check configuration.")
        
        return passed == total
        
    except Exception as e:
        print(f"❌ Test suite failed: {e}")
        return False


if __name__ == "__main__":
    try:
        asyncio.run(run_step2_demo())
    except KeyboardInterrupt:
        print("\n\n👋 Demo terminated by user")
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        sys.exit(1)
