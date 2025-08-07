#!/usr/bin/env python3
"""
Dashboard Runner Script
Launches the Streamlit weather monitoring dashboard.
"""

import sys
import os
import subprocess
import logging
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

def check_dependencies():
    """Check if required packages are installed."""
    required_packages = [
        'streamlit',
        'plotly',
        'pandas',
        'numpy'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\n📦 Install missing packages with:")
        print("   pip install -r requirements-dashboard.txt")
        return False
    
    return True

def setup_logging():
    """Setup logging for the dashboard."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('dashboard.log'),
            logging.StreamHandler()
        ]
    )

def run_dashboard():
    """Run the Streamlit dashboard."""
    
    print("🌤️  Starting Weather Monitoring Dashboard...")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        return False
    
    # Setup logging
    setup_logging()
    
    # Dashboard script path
    dashboard_script = project_root / "src" / "dashboard" / "streamlit_dashboard.py"
    
    if not dashboard_script.exists():
        print(f"❌ Dashboard script not found: {dashboard_script}")
        return False
    
    try:
        # Streamlit command
        cmd = [
            sys.executable, "-m", "streamlit", "run",
            str(dashboard_script),
            "--server.port", "8501",
            "--server.address", "localhost",
            "--browser.gatherUsageStats", "false"
        ]
        
        print("🚀 Launching dashboard...")
        print(f"📍 URL: http://localhost:8501")
        print("🔄 Press Ctrl+C to stop")
        print("=" * 50)
        
        # Run the dashboard
        subprocess.run(cmd, check=True)
        
    except KeyboardInterrupt:
        print("\n👋 Dashboard stopped by user")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error running dashboard: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def main():
    """Main function."""
    success = run_dashboard()
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()
