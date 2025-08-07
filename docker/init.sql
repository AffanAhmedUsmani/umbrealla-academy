-- Initialize PostgreSQL database for weather monitoring system
-- This script runs when the PostgreSQL container starts for the first time

-- Create extension for UUID support
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Create weather stations table
CREATE TABLE IF NOT EXISTS weather_stations (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    station_id VARCHAR(50) UNIQUE NOT NULL,
    name VARCHAR(255) NOT NULL,
    location_lat DECIMAL(10, 8),
    location_lng DECIMAL(11, 8),
    altitude INTEGER,
    timezone VARCHAR(50),
    active BOOLEAN DEFAULT true,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Create weather data table
CREATE TABLE IF NOT EXISTS weather_data (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    station_id VARCHAR(50) REFERENCES weather_stations(station_id),
    timestamp TIMESTAMP WITH TIME ZONE NOT NULL,
    temperature DECIMAL(5, 2),
    humidity DECIMAL(5, 2),
    pressure DECIMAL(7, 2),
    wind_speed DECIMAL(5, 2),
    wind_direction INTEGER,
    precipitation DECIMAL(5, 2),
    visibility DECIMAL(5, 1),
    uv_index DECIMAL(3, 1),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Create forecasts table
CREATE TABLE IF NOT EXISTS forecasts (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    station_id VARCHAR(50) REFERENCES weather_stations(station_id),
    model_name VARCHAR(100) NOT NULL,
    forecast_timestamp TIMESTAMP WITH TIME ZONE NOT NULL,
    forecast_horizon_hours INTEGER NOT NULL,
    predicted_temperature DECIMAL(5, 2),
    predicted_humidity DECIMAL(5, 2),
    predicted_pressure DECIMAL(7, 2),
    confidence_score DECIMAL(4, 3),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Create alerts table
CREATE TABLE IF NOT EXISTS alerts (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    station_id VARCHAR(50) REFERENCES weather_stations(station_id),
    alert_type VARCHAR(50) NOT NULL,
    severity VARCHAR(20) NOT NULL,
    message TEXT,
    threshold_value DECIMAL(10, 3),
    actual_value DECIMAL(10, 3),
    is_active BOOLEAN DEFAULT true,
    acknowledged BOOLEAN DEFAULT false,
    acknowledged_by VARCHAR(255),
    acknowledged_at TIMESTAMP WITH TIME ZONE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    resolved_at TIMESTAMP WITH TIME ZONE
);

-- Create model performance table
CREATE TABLE IF NOT EXISTS model_performance (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    model_name VARCHAR(100) NOT NULL,
    station_id VARCHAR(50) REFERENCES weather_stations(station_id),
    evaluation_date DATE NOT NULL,
    mae DECIMAL(10, 6),
    rmse DECIMAL(10, 6),
    r2_score DECIMAL(5, 4),
    accuracy_score DECIMAL(5, 4),
    samples_count INTEGER,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Create system logs table
CREATE TABLE IF NOT EXISTS system_logs (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    log_level VARCHAR(20) NOT NULL,
    component VARCHAR(100) NOT NULL,
    message TEXT NOT NULL,
    context JSONB,
    timestamp TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Create indexes for better performance
CREATE INDEX IF NOT EXISTS idx_weather_data_station_timestamp ON weather_data (station_id, timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_weather_data_timestamp ON weather_data (timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_forecasts_station_timestamp ON forecasts (station_id, forecast_timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_alerts_station_active ON alerts (station_id, is_active);
CREATE INDEX IF NOT EXISTS idx_alerts_timestamp ON alerts (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_model_performance_model_date ON model_performance (model_name, evaluation_date DESC);
CREATE INDEX IF NOT EXISTS idx_system_logs_timestamp ON system_logs (timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_system_logs_component ON system_logs (component, timestamp DESC);

-- Insert sample weather stations
INSERT INTO weather_stations (station_id, name, location_lat, location_lng, altitude, timezone) VALUES
('WS001', 'Downtown Weather Station', 40.7128, -74.0060, 10, 'America/New_York'),
('WS002', 'Airport Weather Station', 40.6892, -74.1745, 4, 'America/New_York'),
('WS003', 'Harbor Weather Station', 40.7090, -74.0099, 2, 'America/New_York'),
('WS004', 'Park Weather Station', 40.7829, -73.9654, 35, 'America/New_York'),
('WS005', 'Industrial Weather Station', 40.6782, -73.9442, 8, 'America/New_York')
ON CONFLICT (station_id) DO NOTHING;

-- Create a function to update the updated_at timestamp
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ language 'plpgsql';

-- Create trigger for weather_stations table
CREATE TRIGGER update_weather_stations_updated_at 
    BEFORE UPDATE ON weather_stations 
    FOR EACH ROW 
    EXECUTE FUNCTION update_updated_at_column();

-- Create views for common queries
CREATE OR REPLACE VIEW latest_weather_data AS
SELECT DISTINCT ON (station_id) 
    station_id,
    timestamp,
    temperature,
    humidity,
    pressure,
    wind_speed,
    wind_direction,
    precipitation
FROM weather_data
ORDER BY station_id, timestamp DESC;

CREATE OR REPLACE VIEW daily_weather_summary AS
SELECT 
    station_id,
    DATE(timestamp) as date,
    AVG(temperature) as avg_temperature,
    MIN(temperature) as min_temperature,
    MAX(temperature) as max_temperature,
    AVG(humidity) as avg_humidity,
    AVG(pressure) as avg_pressure,
    MAX(wind_speed) as max_wind_speed,
    SUM(precipitation) as total_precipitation,
    COUNT(*) as measurement_count
FROM weather_data
WHERE timestamp >= CURRENT_DATE - INTERVAL '30 days'
GROUP BY station_id, DATE(timestamp)
ORDER BY station_id, date DESC;

-- Grant permissions
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO weather;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO weather;
GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA public TO weather;
