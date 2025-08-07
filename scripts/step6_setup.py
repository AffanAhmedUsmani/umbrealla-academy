"""
Step 6 Setup Script
Installs and configures the real-time streaming system.
"""

import asyncio
import sys
import os
import subprocess
from pathlib import Path
import json

def print_header():
    """Print setup header."""
    print("🌊 Step 6: Real-time Data Pipeline & Streaming Analytics Setup")
    print("=" * 70)

def check_python_version():
    """Check Python version compatibility."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Error: Python 3.8+ required for async features")
        return False
    
    print(f"✓ Python {version.major}.{version.minor}.{version.micro} detected")
    return True

def install_streaming_packages():
    """Install streaming-specific packages."""
    print("\n📦 Installing streaming packages...")
    
    packages = [
        "websockets>=10.0",
        "aiohttp>=3.8.0", 
        "aiohttp-cors>=0.7.0",
        "pandas>=1.3.0",
        "numpy>=1.21.0"
    ]
    
    try:
        for package in packages:
            print(f"  Installing {package}...")
            result = subprocess.run([
                sys.executable, "-m", "pip", "install", package
            ], capture_output=True, text=True, timeout=60)
            
            if result.returncode != 0:
                print(f"    ⚠️  Warning: Failed to install {package}")
                print(f"    Error: {result.stderr}")
            else:
                print(f"    ✓ {package} installed")
        
        print("✓ Streaming packages installation completed")
        return True
        
    except Exception as e:
        print(f"❌ Error installing packages: {e}")
        return False

def create_config_files():
    """Create configuration files."""
    print("\n📝 Creating configuration files...")
    
    # Create config directory
    config_dir = Path("config/streaming")
    config_dir.mkdir(parents=True, exist_ok=True)
    
    # Streaming configuration
    streaming_config = {
        "pipeline": {
            "polling_interval": 1.0,
            "batch_size": 50,
            "buffer_size": 5000,
            "anomaly_threshold": 2.5,
            "enable_websocket_streaming": True,
            "websocket_port": 8765,
            "enable_http_api": True,
            "http_port": 8080
        },
        "message_broker": {
            "use_redis": False,
            "redis_url": "redis://localhost:6379",
            "max_queue_size": 10000,
            "worker_threads": 2
        },
        "dashboard": {
            "port": 8888,
            "enable_browser_open": True,
            "max_clients": 100,
            "data_retention_hours": 24
        },
        "sensors": {
            "simulation_enabled": True,
            "sensor_count": 5,
            "data_frequency": 1.0,
            "anomaly_injection_rate": 0.02
        },
        "alerts": {
            "enabled": True,
            "cooldown_seconds": 300,
            "severity_levels": ["info", "warning", "error", "critical"],
            "notifications": {
                "email": False,
                "webhook": False,
                "dashboard": True
            }
        }
    }
    
    config_file = config_dir / "streaming_config.json"
    with open(config_file, 'w') as f:
        json.dump(streaming_config, f, indent=2)
    
    print(f"✓ Created {config_file}")
    
    # Create environment configuration
    env_config = {
        "development": {
            "log_level": "INFO",
            "debug": True,
            "auto_reload": True
        },
        "production": {
            "log_level": "WARNING", 
            "debug": False,
            "auto_reload": False
        }
    }
    
    env_file = config_dir / "environment.json"
    with open(env_file, 'w') as f:
        json.dump(env_config, f, indent=2)
    
    print(f"✓ Created {env_file}")
    return True

def create_data_directories():
    """Create data storage directories."""
    print("\n📁 Creating data directories...")
    
    directories = [
        "data/streaming",
        "data/streaming/buffers",
        "data/streaming/logs",
        "data/streaming/exports",
        "logs/streaming"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created {directory}/")
    
    return True

def test_streaming_components():
    """Test streaming components."""
    print("\n🧪 Testing streaming components...")
    
    try:
        # Test asyncio
        print("  Testing asyncio...")
        async def test_async():
            await asyncio.sleep(0.1)
            return True
        
        result = asyncio.run(test_async())
        if result:
            print("    ✓ Asyncio working")
        
        # Test websockets import
        print("  Testing websockets...")
        try:
            import websockets
            print("    ✓ Websockets available")
        except ImportError:
            print("    ⚠️  Websockets not available")
        
        # Test aiohttp import
        print("  Testing aiohttp...")
        try:
            import aiohttp
            print("    ✓ Aiohttp available")
        except ImportError:
            print("    ⚠️  Aiohttp not available")
        
        # Test data processing
        print("  Testing data processing...")
        try:
            import pandas as pd
            import numpy as np
            
            # Create test data
            data = pd.DataFrame({
                'timestamp': pd.date_range('2025-01-01', periods=100, freq='H'),
                'temperature': np.random.normal(20, 5, 100),
                'humidity': np.random.normal(60, 10, 100)
            })
            
            if len(data) == 100:
                print("    ✓ Data processing working")
        except Exception as e:
            print(f"    ❌ Data processing error: {e}")
        
        print("✓ Component testing completed")
        return True
        
    except Exception as e:
        print(f"❌ Error testing components: {e}")
        return False

def create_demo_script():
    """Create demo script."""
    print("\n📜 Creating demo script...")
    
    demo_script = '''#!/usr/bin/env python3
"""
Step 6 Demo Script
Quick demonstration of real-time streaming capabilities.
"""

import asyncio
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.streaming.streaming_integration import Step6StreamingSystem

async def main():
    """Run Step 6 demonstration."""
    
    print("Step 6: Real-time Data Pipeline Demo")
    print("=" * 50)
    
    # Create system
    system = Step6StreamingSystem()
    
    try:
        # Run demo
        results = await system.run_demo(duration=30)
        
        print("\\nDemo completed successfully!")
        print(f"   Total messages: {results['total_messages']}")
        print(f"   Data points: {results['total_data_points']}")
        print(f"   Alerts: {results['total_alerts']}")
        
    except KeyboardInterrupt:
        print("\\nDemo interrupted")
    except Exception as e:
        print(f"\\nDemo error: {e}")

if __name__ == "__main__":
    asyncio.run(main())
'''
    
    demo_file = Path("scripts/step6_demo.py")
    demo_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(demo_file, 'w', encoding='utf-8') as f:
        f.write(demo_script)
    
    # Make executable on Unix systems
    if os.name != 'nt':
        os.chmod(demo_file, 0o755)
    
    print(f"✓ Created {demo_file}")
    return True

def print_next_steps():
    """Print next steps for user."""
    print("\n🚀 Step 6 Setup Complete!")
    print("\nNext steps:")
    print("1. Run the demo:")
    print("   python scripts/step6_demo.py")
    print()
    print("2. Or run individual components:")
    print("   python src/streaming/real_time_pipeline.py")
    print("   python src/streaming/live_dashboard.py")
    print("   python src/streaming/message_queue.py")
    print()
    print("3. Access the services:")
    print("   • Live Dashboard: http://localhost:8888")
    print("   • Pipeline API: http://localhost:8080")
    print("   • WebSocket: ws://localhost:8765")
    print()
    print("4. View configuration:")
    print("   config/streaming/streaming_config.json")
    print()
    print("Ready for Step 7! 🎯")

def main():
    """Main setup function."""
    
    print_header()
    
    # Check requirements
    if not check_python_version():
        return False
    
    # Install packages
    if not install_streaming_packages():
        print("⚠️  Continuing with available packages...")
    
    # Create files and directories
    if not create_config_files():
        return False
    
    if not create_data_directories():
        return False
    
    if not create_demo_script():
        return False
    
    # Test components
    test_streaming_components()
    
    # Final instructions
    print_next_steps()
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
