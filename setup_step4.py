#!/usr/bin/env python3
"""
Step 4 Setup Script
Installs dashboard dependencies and configures the environment.
"""

import subprocess
import sys
import os
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors."""
    print(f"📦 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed:")
        print(f"Error: {e.stderr}")
        return False

def install_dashboard_dependencies():
    """Install dashboard dependencies."""
    
    print("🌤️  Step 4: Dashboard & Visualization Setup")
    print("=" * 50)
    
    project_root = Path(__file__).parent
    requirements_file = project_root / "requirements-dashboard.txt"
    
    if not requirements_file.exists():
        print(f"❌ Requirements file not found: {requirements_file}")
        return False
    
    # Install dashboard dependencies
    install_cmd = f"{sys.executable} -m pip install -r {requirements_file}"
    if not run_command(install_cmd, "Installing dashboard dependencies"):
        return False
    
    # Verify installations
    print("\n🔍 Verifying installations...")
    
    packages_to_verify = [
        "streamlit",
        "plotly", 
        "matplotlib",
        "seaborn"
    ]
    
    all_installed = True
    for package in packages_to_verify:
        try:
            __import__(package)
            print(f"✅ {package} - installed")
        except ImportError:
            print(f"❌ {package} - not installed")
            all_installed = False
    
    if all_installed:
        print("\n✅ All dashboard dependencies installed successfully!")
        print("\n📊 Dashboard Features Available:")
        print("   • Interactive Plotly charts")
        print("   • Real-time data visualization")
        print("   • Weather forecasting displays")
        print("   • Anomaly detection charts")
        print("   • Correlation analysis")
        print("   • Customizable time ranges")
        print("   • Auto-refresh capabilities")
        
        print("\n🚀 To run the dashboard:")
        print("   python run_dashboard.py")
        print("   or")
        print("   streamlit run src/dashboard/streamlit_dashboard.py")
        
        return True
    else:
        print("\n❌ Some packages failed to install")
        return False

def main():
    """Main setup function."""
    success = install_dashboard_dependencies()
    
    if success:
        print("\n🎉 Step 4 setup completed!")
        print("Now you can launch the interactive weather dashboard.")
    else:
        print("\n💡 If you encounter issues:")
        print("   1. Ensure you have Python 3.8+")
        print("   2. Try upgrading pip: python -m pip install --upgrade pip")
        print("   3. Install packages individually if needed")
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
