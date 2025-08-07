#!/usr/bin/env python3
"""
Setup script for the Weather Time-Series System.
Handles environment setup, dependency installation, and initial configuration.
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path
import argparse
import json
from typing import Dict, Any


class WeatherSystemSetup:
    """Setup manager for the Weather Time-Series System."""
    
    def __init__(self):
        """Initialize setup manager."""
        self.project_root = Path(__file__).parent
        self.python_executable = sys.executable
        
    def run_command(self, command: str, check: bool = True) -> bool:
        """Run a shell command."""
        try:
            print(f"🔧 Running: {command}")
            result = subprocess.run(
                command.split(),
                check=check,
                capture_output=True,
                text=True
            )
            
            if result.stdout:
                print(result.stdout)
            
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Command failed: {e}")
            if e.stderr:
                print(f"Error: {e.stderr}")
            return False
    
    def check_python_version(self) -> bool:
        """Check if Python version is compatible."""
        print("🐍 Checking Python version...")
        
        if sys.version_info < (3, 9):
            print(f"❌ Python 3.9+ is required. Current version: {sys.version}")
            return False
        
        print(f"✅ Python version: {sys.version}")
        return True
    
    def check_docker(self) -> bool:
        """Check if Docker is available."""
        print("🐳 Checking Docker installation...")
        
        try:
            subprocess.run(["docker", "--version"], check=True, capture_output=True)
            subprocess.run(["docker-compose", "--version"], check=True, capture_output=True)
            print("✅ Docker and Docker Compose are available")
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("⚠️  Docker not found. You can still run without Docker.")
            return False
    
    def create_virtual_environment(self) -> bool:
        """Create Python virtual environment."""
        print("📦 Creating virtual environment...")
        
        venv_path = self.project_root / "venv"
        
        if venv_path.exists():
            print("✅ Virtual environment already exists")
            return True
        
        try:
            subprocess.run([
                self.python_executable, "-m", "venv", str(venv_path)
            ], check=True)
            print("✅ Virtual environment created")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to create virtual environment: {e}")
            return False
    
    def get_pip_executable(self) -> str:
        """Get the pip executable path."""
        venv_path = self.project_root / "venv"
        
        if os.name == "nt":  # Windows
            return str(venv_path / "Scripts" / "pip.exe")
        else:  # Unix-like
            return str(venv_path / "bin" / "pip")
    
    def install_dependencies(self) -> bool:
        """Install Python dependencies."""
        print("📚 Installing Python dependencies...")
        
        pip_executable = self.get_pip_executable()
        requirements_file = self.project_root / "requirements.txt"
        
        if not requirements_file.exists():
            print("❌ requirements.txt not found")
            return False
        
        try:
            # Upgrade pip first
            subprocess.run([
                pip_executable, "install", "--upgrade", "pip"
            ], check=True)
            
            # Install requirements
            subprocess.run([
                pip_executable, "install", "-r", str(requirements_file)
            ], check=True)
            
            print("✅ Dependencies installed successfully")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install dependencies: {e}")
            return False
    
    def setup_configuration(self) -> bool:
        """Setup initial configuration."""
        print("⚙️  Setting up configuration...")
        
        # Copy example env file if it doesn't exist
        env_file = self.project_root / ".env"
        example_env = self.project_root / ".env.development"
        
        if not env_file.exists() and example_env.exists():
            shutil.copy2(example_env, env_file)
            print("✅ Environment file created from template")
        
        # Create necessary directories
        directories = [
            "logs",
            "models",
            "data",
            "config/grafana/provisioning/dashboards",
            "config/grafana/provisioning/datasources"
        ]
        
        for directory in directories:
            dir_path = self.project_root / directory
            dir_path.mkdir(parents=True, exist_ok=True)
        
        print("✅ Configuration setup complete")
        return True
    
    def setup_database_config(self):
        """Setup database configuration files."""
        print("🗄️  Setting up database configurations...")
        
        # InfluxDB configuration
        influxdb_config = """
[meta]
  dir = "/var/lib/influxdb2/meta"

[data]
  dir = "/var/lib/influxdb2/data"
  wal-dir = "/var/lib/influxdb2/wal"

[coordinator]

[retention]

[shard-precreation]

[monitor]

[http]
  enabled = true
  bind-address = ":8086"

[logging]
  level = "info"
"""
        
        config_dir = self.project_root / "config"
        with open(config_dir / "influxdb.conf", "w") as f:
            f.write(influxdb_config)
        
        # Database initialization script
        init_sql = """
-- Initialize weather metadata database
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Create tables for application metadata
CREATE TABLE IF NOT EXISTS locations (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name VARCHAR(255) NOT NULL,
    latitude DECIMAL(10, 8) NOT NULL,
    longitude DECIMAL(11, 8) NOT NULL,
    country VARCHAR(100),
    timezone VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS api_keys (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    service_name VARCHAR(100) NOT NULL,
    key_name VARCHAR(100) NOT NULL,
    encrypted_key TEXT NOT NULL,
    is_active BOOLEAN DEFAULT true,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS model_metadata (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    model_name VARCHAR(255) NOT NULL,
    model_type VARCHAR(100) NOT NULL,
    version VARCHAR(50) NOT NULL,
    accuracy_score DECIMAL(5, 4),
    training_date TIMESTAMP,
    is_active BOOLEAN DEFAULT true,
    model_path TEXT,
    hyperparameters JSONB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Insert default locations
INSERT INTO locations (name, latitude, longitude, country, timezone) VALUES
    ('New York', 40.7128, -74.0060, 'US', 'America/New_York'),
    ('London', 51.5074, -0.1278, 'UK', 'Europe/London'),
    ('Tokyo', 35.6762, 139.6503, 'JP', 'Asia/Tokyo'),
    ('Sydney', -33.8688, 151.2093, 'AU', 'Australia/Sydney'),
    ('Mumbai', 19.0760, 72.8777, 'IN', 'Asia/Kolkata')
ON CONFLICT (name) DO NOTHING;
"""
        
        scripts_dir = self.project_root / "scripts"
        scripts_dir.mkdir(exist_ok=True)
        
        with open(scripts_dir / "init-db.sql", "w") as f:
            f.write(init_sql)
        
        print("✅ Database configurations created")
    
    def generate_api_keys_template(self):
        """Generate template for API keys."""
        print("🔑 Generating API keys template...")
        
        api_keys_template = {
            "openweather": {
                "description": "Get your free API key from https://openweathermap.org/api",
                "key": "your_openweather_api_key_here",
                "url": "https://openweathermap.org/api"
            },
            "weatherapi": {
                "description": "Get your free API key from https://www.weatherapi.com/",
                "key": "your_weatherapi_key_here", 
                "url": "https://www.weatherapi.com/"
            }
        }
        
        with open(self.project_root / "api_keys_template.json", "w") as f:
            json.dump(api_keys_template, f, indent=2)
        
        print("✅ API keys template generated")
        print("📝 Edit api_keys_template.json and add your API keys to .env file")
    
    def setup_docker_environment(self) -> bool:
        """Setup Docker environment."""
        print("🐳 Setting up Docker environment...")
        
        try:
            # Build Docker images
            subprocess.run([
                "docker-compose", "build"
            ], cwd=self.project_root, check=True)
            
            print("✅ Docker images built successfully")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to build Docker images: {e}")
            return False
    
    def run_tests(self) -> bool:
        """Run basic tests to verify setup."""
        print("🧪 Running setup verification tests...")
        
        try:
            # Test imports
            test_script = """
import sys
sys.path.append('.')

try:
    from config.settings import get_settings
    from config.logging_config import setup_logging
    print("✅ Configuration imports successful")
    
    settings = get_settings()
    print("✅ Settings loaded successfully")
    
    print("✅ All basic tests passed")
except Exception as e:
    print(f"❌ Test failed: {e}")
    sys.exit(1)
"""
            
            python_exec = self.get_python_executable()
            result = subprocess.run([
                python_exec, "-c", test_script
            ], cwd=self.project_root, check=True, capture_output=True, text=True)
            
            print(result.stdout)
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Tests failed: {e}")
            if e.stdout:
                print(f"Output: {e.stdout}")
            if e.stderr:
                print(f"Error: {e.stderr}")
            return False
    
    def get_python_executable(self) -> str:
        """Get the Python executable path."""
        venv_path = self.project_root / "venv"
        
        if os.name == "nt":  # Windows
            return str(venv_path / "Scripts" / "python.exe")
        else:  # Unix-like
            return str(venv_path / "bin" / "python")
    
    def print_next_steps(self):
        """Print next steps after setup."""
        print("\n" + "="*60)
        print("🎉 Setup completed successfully!")
        print("="*60)
        print("\n📋 Next Steps:")
        print("1. Add your weather API keys to the .env file")
        print("2. Start the services:")
        print("   • With Docker: docker-compose up -d")
        print("   • Without Docker: python src/main.py")
        print("3. Access the dashboard at: http://localhost:8501")
        print("4. API documentation at: http://localhost:8000/docs")
        print("5. Grafana dashboard at: http://localhost:3000")
        print("\n🔗 Useful Resources:")
        print("• Documentation: ./docs/")
        print("• API Keys Template: ./api_keys_template.json")
        print("• Logs Directory: ./logs/")
        print("\n💡 Tips:")
        print("• Check logs if you encounter issues")
        print("• Use 'docker-compose logs <service>' for Docker debugging")
        print("• Visit the GitHub repository for more examples")
    
    def full_setup(self, include_docker: bool = True) -> bool:
        """Run the complete setup process."""
        print("🌤️  Weather Time-Series System Setup")
        print("=" * 50)
        
        steps = [
            ("Checking Python version", self.check_python_version),
            ("Creating virtual environment", self.create_virtual_environment),
            ("Installing dependencies", self.install_dependencies),
            ("Setting up configuration", self.setup_configuration),
            ("Setting up database configs", self.setup_database_config),
            ("Generating API keys template", self.generate_api_keys_template),
            ("Running verification tests", self.run_tests)
        ]
        
        if include_docker:
            self.check_docker()
            steps.append(("Setting up Docker environment", self.setup_docker_environment))
        
        failed_steps = []
        
        for step_name, step_func in steps:
            print(f"\n📍 {step_name}...")
            try:
                success = step_func()
                if not success:
                    failed_steps.append(step_name)
            except Exception as e:
                print(f"❌ {step_name} failed: {e}")
                failed_steps.append(step_name)
        
        if failed_steps:
            print(f"\n⚠️  Some steps failed: {', '.join(failed_steps)}")
            print("You may need to fix these issues manually.")
            return False
        
        self.print_next_steps()
        return True


def main():
    """Main setup function."""
    parser = argparse.ArgumentParser(description="Setup Weather Time-Series System")
    parser.add_argument("--no-docker", action="store_true", help="Skip Docker setup")
    parser.add_argument("--test-only", action="store_true", help="Run tests only")
    
    args = parser.parse_args()
    
    setup = WeatherSystemSetup()
    
    if args.test_only:
        setup.run_tests()
    else:
        setup.full_setup(include_docker=not args.no_docker)


if __name__ == "__main__":
    main()
