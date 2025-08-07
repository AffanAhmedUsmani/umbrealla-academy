# ML Service Dockerfile
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src/ src/
COPY config/ config/
COPY models/ models/
COPY .env.development .env

# Create directories
RUN mkdir -p logs models

# Health check
HEALTHCHECK --interval=120s --timeout=15s --start-period=60s --retries=3 \
    CMD python -c "import sys; sys.path.append('/app'); from src.utils.health_check import HealthChecker; import asyncio; asyncio.run(HealthChecker().check_influxdb())" || exit 1

# Run the ML service
CMD ["python", "-c", "import sys; sys.path.append('/app'); from src.models.prediction_service import main; main()"]
