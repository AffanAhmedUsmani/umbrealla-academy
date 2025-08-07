# Weather Time-Series System Setup Script for Windows PowerShell
# This script sets up the environment and installs dependencies

Write-Host "🌤️  Weather Time-Series System Setup" -ForegroundColor Cyan
Write-Host "=" * 50 -ForegroundColor Cyan

# Check if Python is installed
Write-Host "🐍 Checking Python installation..." -ForegroundColor Yellow
try {
    $pythonVersion = python --version 2>&1
    Write-Host "✅ Found Python: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "❌ Python not found. Please install Python 3.9+ first." -ForegroundColor Red
    exit 1
}

# Check if pip is available
Write-Host "📦 Checking pip..." -ForegroundColor Yellow
try {
    $pipVersion = pip --version 2>&1
    Write-Host "✅ Found pip: $pipVersion" -ForegroundColor Green
} catch {
    Write-Host "❌ pip not found. Please ensure pip is installed." -ForegroundColor Red
    exit 1
}

# Create virtual environment
Write-Host "🔧 Creating virtual environment..." -ForegroundColor Yellow
if (Test-Path "venv") {
    Write-Host "✅ Virtual environment already exists" -ForegroundColor Green
} else {
    python -m venv venv
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✅ Virtual environment created" -ForegroundColor Green
    } else {
        Write-Host "❌ Failed to create virtual environment" -ForegroundColor Red
        exit 1
    }
}

# Activate virtual environment
Write-Host "🔄 Activating virtual environment..." -ForegroundColor Yellow
& "venv\Scripts\Activate.ps1"

# Upgrade pip
Write-Host "⬆️  Upgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip

# Install dependencies
Write-Host "📚 Installing dependencies..." -ForegroundColor Yellow
if (Test-Path "requirements.txt") {
    pip install -r requirements.txt
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✅ Dependencies installed successfully" -ForegroundColor Green
    } else {
        Write-Host "❌ Failed to install dependencies" -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "❌ requirements.txt not found" -ForegroundColor Red
    exit 1
}

# Create necessary directories
Write-Host "📁 Creating directories..." -ForegroundColor Yellow
$directories = @("logs", "models", "data", "config\grafana\provisioning\dashboards", "config\grafana\provisioning\datasources")
foreach ($dir in $directories) {
    if (!(Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
        Write-Host "✅ Created directory: $dir" -ForegroundColor Green
    }
}

# Copy environment file
Write-Host "⚙️  Setting up environment configuration..." -ForegroundColor Yellow
if (!(Test-Path ".env") -and (Test-Path ".env.development")) {
    Copy-Item ".env.development" ".env"
    Write-Host "✅ Environment file created from template" -ForegroundColor Green
}

# Check for Docker
Write-Host "🐳 Checking Docker..." -ForegroundColor Yellow
try {
    $dockerVersion = docker --version 2>&1
    $dockerComposeVersion = docker-compose --version 2>&1
    Write-Host "✅ Docker available: $dockerVersion" -ForegroundColor Green
    Write-Host "✅ Docker Compose available: $dockerComposeVersion" -ForegroundColor Green
} catch {
    Write-Host "⚠️  Docker not found. You can still run the application without Docker." -ForegroundColor Yellow
}

# Run basic tests
Write-Host "🧪 Running basic tests..." -ForegroundColor Yellow
$testScript = @"
import sys
sys.path.append('.')

try:
    from config.settings import get_settings
    print('✅ Configuration imports successful')
    
    settings = get_settings()
    print('✅ Settings loaded successfully')
    
    print('✅ All basic tests passed')
except Exception as e:
    print(f'❌ Test failed: {e}')
    sys.exit(1)
"@

python -c $testScript
if ($LASTEXITCODE -eq 0) {
    Write-Host "✅ Basic tests passed" -ForegroundColor Green
} else {
    Write-Host "❌ Basic tests failed" -ForegroundColor Red
}

# Print next steps
Write-Host ""
Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host "🎉 Setup completed successfully!" -ForegroundColor Green
Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host ""
Write-Host "📋 Next Steps:" -ForegroundColor Yellow
Write-Host "1. Edit the .env file and add your weather API keys"
Write-Host "2. Start the services:"
Write-Host "   • With Docker: docker-compose up -d"
Write-Host "   • Without Docker: python src\main.py"
Write-Host "3. Access the dashboard at: http://localhost:8501"
Write-Host "4. API documentation at: http://localhost:8000/docs"
Write-Host "5. Grafana dashboard at: http://localhost:3000"
Write-Host ""
Write-Host "🔗 Useful Resources:" -ForegroundColor Yellow
Write-Host "• Documentation: .\docs\"
Write-Host "• Logs Directory: .\logs\"
Write-Host ""
Write-Host "💡 Tips:" -ForegroundColor Yellow
Write-Host "• Get free API keys from:"
Write-Host "  - OpenWeatherMap: https://openweathermap.org/api"
Write-Host "  - WeatherAPI: https://www.weatherapi.com/"
Write-Host "• Check logs if you encounter issues"
Write-Host "• Use 'docker-compose logs <service>' for Docker debugging"
