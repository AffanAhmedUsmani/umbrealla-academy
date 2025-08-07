"""
Real-time Data Pipeline & Streaming Analytics
Step 6: Implements real-time data processing, streaming analytics, and live updates.
"""

import asyncio
import logging
import json
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, AsyncGenerator, Callable
from dataclasses import dataclass, field
import threading
import queue
from pathlib import Path
import websockets
import aiohttp
from aiohttp import web
import weakref

# Data processing
import numpy as np
import pandas as pd

# Async and concurrency
from concurrent.futures import ThreadPoolExecutor
import asyncio

logger = logging.getLogger(__name__)

@dataclass
class StreamConfig:
    """Configuration for streaming pipeline."""
    
    # Data source settings
    data_source_type: str = "sensor"  # sensor, api, file, mqtt
    polling_interval: float = 1.0  # seconds
    batch_size: int = 100
    
    # Processing settings
    enable_real_time_processing: bool = True
    processing_window_size: int = 100  # samples
    anomaly_detection_threshold: float = 3.0  # standard deviations
    
    # Output settings
    enable_websocket_streaming: bool = True
    websocket_port: int = 8765
    enable_http_api: bool = True
    http_port: int = 8080
    
    # Storage settings
    buffer_size: int = 10000
    enable_persistent_storage: bool = True
    storage_path: str = "data/streaming"
    
    # Alerting
    enable_alerts: bool = True
    alert_cooldown: float = 300.0  # 5 minutes

class DataPoint:
    """Represents a single data point in the stream."""
    
    def __init__(self, timestamp: datetime, sensor_id: str, data: Dict[str, float], metadata: Optional[Dict] = None):
        self.timestamp = timestamp
        self.sensor_id = sensor_id
        self.data = data
        self.metadata = metadata or {}
        self.processed = False
        self.anomaly_score = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'timestamp': self.timestamp.isoformat(),
            'sensor_id': self.sensor_id,
            'data': self.data,
            'metadata': self.metadata,
            'processed': self.processed,
            'anomaly_score': self.anomaly_score
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DataPoint':
        """Create from dictionary."""
        return cls(
            timestamp=datetime.fromisoformat(data['timestamp']),
            sensor_id=data['sensor_id'],
            data=data['data'],
            metadata=data.get('metadata', {})
        )

class RealTimeBuffer:
    """Thread-safe circular buffer for real-time data."""
    
    def __init__(self, max_size: int = 10000):
        self.max_size = max_size
        self.buffer: List[DataPoint] = []
        self.lock = threading.RLock()
        self.write_index = 0
        self.total_written = 0
    
    def add(self, data_point: DataPoint) -> None:
        """Add data point to buffer."""
        with self.lock:
            if len(self.buffer) < self.max_size:
                self.buffer.append(data_point)
            else:
                self.buffer[self.write_index] = data_point
                self.write_index = (self.write_index + 1) % self.max_size
            
            self.total_written += 1
    
    def get_latest(self, n: int = 100) -> List[DataPoint]:
        """Get latest n data points."""
        with self.lock:
            if not self.buffer:
                return []
            
            if len(self.buffer) <= n:
                return self.buffer.copy()
            
            if len(self.buffer) < self.max_size:
                # Buffer not yet full
                return self.buffer[-n:]
            else:
                # Buffer is full, handle circular nature
                latest = []
                for i in range(n):
                    idx = (self.write_index - 1 - i) % self.max_size
                    if idx >= 0:
                        latest.append(self.buffer[idx])
                return latest[::-1]  # Reverse to get chronological order
    
    def get_window(self, start_time: datetime, end_time: datetime) -> List[DataPoint]:
        """Get data points within time window."""
        with self.lock:
            return [
                point for point in self.buffer
                if start_time <= point.timestamp <= end_time
            ]
    
    def size(self) -> int:
        """Get current buffer size."""
        with self.lock:
            return len(self.buffer)

class StreamProcessor:
    """Processes streaming data in real-time."""
    
    def __init__(self, config: StreamConfig):
        self.config = config
        self.running_stats = {}
        self.anomaly_detectors = {}
        self.alert_last_sent = {}
        
        # Processing functions
        self.processors: List[Callable[[DataPoint], DataPoint]] = []
        
        logger.info("StreamProcessor initialized")
    
    def add_processor(self, processor: Callable[[DataPoint], DataPoint]) -> None:
        """Add a processing function."""
        self.processors.append(processor)
    
    async def process_data_point(self, data_point: DataPoint) -> DataPoint:
        """Process a single data point."""
        
        # Update running statistics
        self._update_running_stats(data_point)
        
        # Detect anomalies
        data_point.anomaly_score = self._detect_anomalies(data_point)
        
        # Apply custom processors
        for processor in self.processors:
            try:
                data_point = processor(data_point)
            except Exception as e:
                logger.error(f"Error in processor: {e}")
        
        # Generate alerts if needed
        await self._check_alerts(data_point)
        
        data_point.processed = True
        return data_point
    
    def _update_running_stats(self, data_point: DataPoint) -> None:
        """Update running statistics for anomaly detection."""
        
        sensor_id = data_point.sensor_id
        if sensor_id not in self.running_stats:
            self.running_stats[sensor_id] = {}
        
        for metric, value in data_point.data.items():
            if metric not in self.running_stats[sensor_id]:
                self.running_stats[sensor_id][metric] = {
                    'count': 0,
                    'sum': 0.0,
                    'sum_sq': 0.0,
                    'min': float('inf'),
                    'max': float('-inf'),
                    'recent_values': []
                }
            
            stats = self.running_stats[sensor_id][metric]
            stats['count'] += 1
            stats['sum'] += value
            stats['sum_sq'] += value * value
            stats['min'] = min(stats['min'], value)
            stats['max'] = max(stats['max'], value)
            
            # Keep recent values for trend analysis
            stats['recent_values'].append(value)
            if len(stats['recent_values']) > self.config.processing_window_size:
                stats['recent_values'].pop(0)
    
    def _detect_anomalies(self, data_point: DataPoint) -> float:
        """Detect anomalies using statistical methods."""
        
        sensor_id = data_point.sensor_id
        max_anomaly_score = 0.0
        
        if sensor_id not in self.running_stats:
            return 0.0
        
        for metric, value in data_point.data.items():
            if metric not in self.running_stats[sensor_id]:
                continue
            
            stats = self.running_stats[sensor_id][metric]
            
            if stats['count'] < 10:  # Need minimum samples
                continue
            
            # Calculate mean and std
            mean = stats['sum'] / stats['count']
            variance = (stats['sum_sq'] / stats['count']) - (mean * mean)
            std = np.sqrt(max(variance, 1e-10))  # Avoid division by zero
            
            # Z-score based anomaly detection
            if std > 0:
                z_score = abs((value - mean) / std)
                max_anomaly_score = max(max_anomaly_score, z_score)
        
        return max_anomaly_score
    
    async def _check_alerts(self, data_point: DataPoint) -> None:
        """Check for alert conditions."""
        
        if not self.config.enable_alerts:
            return
        
        current_time = time.time()
        sensor_id = data_point.sensor_id
        
        # Check cooldown
        if sensor_id in self.alert_last_sent:
            if current_time - self.alert_last_sent[sensor_id] < self.config.alert_cooldown:
                return
        
        # Anomaly alert
        if data_point.anomaly_score > self.config.anomaly_detection_threshold:
            await self._send_alert(
                "anomaly",
                f"Anomaly detected for sensor {sensor_id}",
                {
                    'sensor_id': sensor_id,
                    'anomaly_score': data_point.anomaly_score,
                    'threshold': self.config.anomaly_detection_threshold,
                    'data': data_point.data
                }
            )
            self.alert_last_sent[sensor_id] = current_time
    
    async def _send_alert(self, alert_type: str, message: str, details: Dict[str, Any]) -> None:
        """Send an alert."""
        
        alert = {
            'timestamp': datetime.now().isoformat(),
            'type': alert_type,
            'message': message,
            'details': details
        }
        
        logger.warning(f"ALERT: {alert}")
        
        # Here you could send to external systems (email, Slack, etc.)
        # For now, just log

class DataSource:
    """Abstract base class for data sources."""
    
    async def start(self) -> None:
        """Start the data source."""
        pass
    
    async def stop(self) -> None:
        """Stop the data source."""
        pass
    
    async def get_data_stream(self) -> AsyncGenerator[DataPoint, None]:
        """Get async generator of data points."""
        raise NotImplementedError

class SimulatedSensorSource(DataSource):
    """Simulated sensor data source for demonstration."""
    
    def __init__(self, config: StreamConfig, sensor_count: int = 5):
        self.config = config
        self.sensor_count = sensor_count
        self.running = False
        self.sensors = [f"sensor_{i:02d}" for i in range(sensor_count)]
        
        # Simulation parameters
        self.base_values = {
            'temperature': 20.0,
            'humidity': 60.0,
            'pressure': 1013.25,
            'wind_speed': 5.0
        }
        
        self.noise_levels = {
            'temperature': 2.0,
            'humidity': 5.0,
            'pressure': 10.0,
            'wind_speed': 3.0
        }
        
        logger.info(f"SimulatedSensorSource initialized with {sensor_count} sensors")
    
    async def start(self) -> None:
        """Start simulation."""
        self.running = True
        logger.info("Simulated sensor source started")
    
    async def stop(self) -> None:
        """Stop simulation."""
        self.running = False
        logger.info("Simulated sensor source stopped")
    
    async def get_data_stream(self) -> AsyncGenerator[DataPoint, None]:
        """Generate simulated sensor data."""
        
        start_time = time.time()
        
        while self.running:
            current_time = datetime.now()
            
            for sensor_id in self.sensors:
                # Generate realistic weather data with patterns
                elapsed_hours = (time.time() - start_time) / 3600
                
                # Daily cycle
                daily_cycle = np.sin(2 * np.pi * elapsed_hours / 24)
                
                # Generate values with patterns and noise
                data = {}
                for metric, base_value in self.base_values.items():
                    # Add daily pattern
                    if metric == 'temperature':
                        pattern_value = base_value + 5 * daily_cycle
                    elif metric == 'humidity':
                        pattern_value = base_value - 10 * daily_cycle
                    else:
                        pattern_value = base_value + 2 * daily_cycle
                    
                    # Add noise
                    noise = np.random.normal(0, self.noise_levels[metric])
                    final_value = pattern_value + noise
                    
                    # Apply realistic constraints
                    if metric == 'humidity':
                        final_value = np.clip(final_value, 0, 100)
                    elif metric == 'wind_speed':
                        final_value = max(0, final_value)
                    
                    data[metric] = round(final_value, 2)
                
                # Occasionally inject anomalies for testing
                if np.random.random() < 0.001:  # 0.1% chance
                    anomaly_metric = np.random.choice(list(data.keys()))
                    data[anomaly_metric] *= np.random.uniform(2.0, 5.0)
                
                data_point = DataPoint(
                    timestamp=current_time,
                    sensor_id=sensor_id,
                    data=data,
                    metadata={'source': 'simulation', 'quality': 'good'}
                )
                
                yield data_point
            
            # Wait for next polling interval
            await asyncio.sleep(self.config.polling_interval)

class WebSocketStreamer:
    """WebSocket server for real-time data streaming."""
    
    def __init__(self, config: StreamConfig):
        self.config = config
        self.clients: weakref.WeakSet = weakref.WeakSet()
        self.server = None
        
        logger.info(f"WebSocketStreamer initialized on port {config.websocket_port}")
    
    async def start(self) -> None:
        """Start WebSocket server."""
        
        async def handler(websocket, path):
            """Handle WebSocket connections."""
            self.clients.add(websocket)
            logger.info(f"WebSocket client connected from {websocket.remote_address}")
            
            try:
                async for message in websocket:
                    # Handle incoming messages if needed
                    pass
            except websockets.exceptions.ConnectionClosed:
                pass
            finally:
                logger.info(f"WebSocket client disconnected")
        
        self.server = await websockets.serve(
            handler,
            "localhost",
            self.config.websocket_port
        )
        
        logger.info(f"WebSocket server started on port {self.config.websocket_port}")
    
    async def stop(self) -> None:
        """Stop WebSocket server."""
        if self.server:
            self.server.close()
            await self.server.wait_closed()
            logger.info("WebSocket server stopped")
    
    async def broadcast_data(self, data: Dict[str, Any]) -> None:
        """Broadcast data to all connected clients."""
        
        if not self.clients:
            return
        
        message = json.dumps(data)
        disconnected_clients = []
        
        for client in self.clients:
            try:
                await client.send(message)
            except websockets.exceptions.ConnectionClosed:
                disconnected_clients.append(client)
            except Exception as e:
                logger.error(f"Error broadcasting to client: {e}")
                disconnected_clients.append(client)
        
        # Clean up disconnected clients
        for client in disconnected_clients:
            try:
                self.clients.discard(client)
            except:
                pass

class HTTPAPIServer:
    """HTTP API server for data access."""
    
    def __init__(self, config: StreamConfig, buffer: RealTimeBuffer):
        self.config = config
        self.buffer = buffer
        self.app = web.Application()
        self.runner = None
        self.site = None
        
        # Setup routes
        self._setup_routes()
        
        logger.info(f"HTTPAPIServer initialized on port {config.http_port}")
    
    def _setup_routes(self) -> None:
        """Setup HTTP routes."""
        
        self.app.router.add_get('/api/health', self._health_check)
        self.app.router.add_get('/api/latest', self._get_latest_data)
        self.app.router.add_get('/api/stats', self._get_statistics)
        self.app.router.add_get('/api/sensors', self._get_sensor_list)
        self.app.router.add_get('/api/sensors/{sensor_id}/data', self._get_sensor_data)
        
        # CORS middleware
        async def cors_middleware(request, handler):
            response = await handler(request)
            response.headers['Access-Control-Allow-Origin'] = '*'
            response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
            response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
            return response
        
        self.app.middlewares.append(cors_middleware)
    
    async def start(self) -> None:
        """Start HTTP server."""
        
        self.runner = web.AppRunner(self.app)
        await self.runner.setup()
        
        self.site = web.TCPSite(
            self.runner,
            'localhost',
            self.config.http_port
        )
        
        await self.site.start()
        logger.info(f"HTTP API server started on port {self.config.http_port}")
    
    async def stop(self) -> None:
        """Stop HTTP server."""
        
        if self.site:
            await self.site.stop()
        
        if self.runner:
            await self.runner.cleanup()
        
        logger.info("HTTP API server stopped")
    
    async def _health_check(self, request) -> web.Response:
        """Health check endpoint."""
        
        return web.json_response({
            'status': 'healthy',
            'timestamp': datetime.now().isoformat(),
            'buffer_size': self.buffer.size(),
            'total_processed': self.buffer.total_written
        })
    
    async def _get_latest_data(self, request) -> web.Response:
        """Get latest data points."""
        
        limit = int(request.query.get('limit', 100))
        limit = min(limit, 1000)  # Cap at 1000
        
        latest_data = self.buffer.get_latest(limit)
        
        return web.json_response({
            'data': [point.to_dict() for point in latest_data],
            'count': len(latest_data),
            'timestamp': datetime.now().isoformat()
        })
    
    async def _get_statistics(self, request) -> web.Response:
        """Get buffer statistics."""
        
        latest_data = self.buffer.get_latest(1000)
        
        if not latest_data:
            return web.json_response({
                'message': 'No data available',
                'timestamp': datetime.now().isoformat()
            })
        
        # Calculate statistics
        sensors = set(point.sensor_id for point in latest_data)
        metrics = set()
        for point in latest_data:
            metrics.update(point.data.keys())
        
        stats = {
            'total_points': len(latest_data),
            'sensors': list(sensors),
            'sensor_count': len(sensors),
            'metrics': list(metrics),
            'time_range': {
                'start': latest_data[0].timestamp.isoformat(),
                'end': latest_data[-1].timestamp.isoformat()
            },
            'anomalies': len([p for p in latest_data if p.anomaly_score > 2.0])
        }
        
        return web.json_response(stats)
    
    async def _get_sensor_list(self, request) -> web.Response:
        """Get list of active sensors."""
        
        latest_data = self.buffer.get_latest(1000)
        sensors = set(point.sensor_id for point in latest_data)
        
        return web.json_response({
            'sensors': list(sensors),
            'count': len(sensors),
            'timestamp': datetime.now().isoformat()
        })
    
    async def _get_sensor_data(self, request) -> web.Response:
        """Get data for specific sensor."""
        
        sensor_id = request.match_info['sensor_id']
        limit = int(request.query.get('limit', 100))
        
        latest_data = self.buffer.get_latest(limit * 10)  # Get more to filter
        sensor_data = [
            point for point in latest_data
            if point.sensor_id == sensor_id
        ][:limit]
        
        return web.json_response({
            'sensor_id': sensor_id,
            'data': [point.to_dict() for point in sensor_data],
            'count': len(sensor_data),
            'timestamp': datetime.now().isoformat()
        })

class RealTimePipeline:
    """Main real-time data pipeline orchestrator."""
    
    def __init__(self, config: StreamConfig):
        self.config = config
        
        # Core components
        self.buffer = RealTimeBuffer(config.buffer_size)
        self.processor = StreamProcessor(config)
        self.data_source = SimulatedSensorSource(config)
        
        # Streaming components
        self.websocket_streamer = None
        self.http_server = None
        
        if config.enable_websocket_streaming:
            self.websocket_streamer = WebSocketStreamer(config)
        
        if config.enable_http_api:
            self.http_server = HTTPAPIServer(config, self.buffer)
        
        # Control
        self.running = False
        self.tasks = []
        
        logger.info("RealTimePipeline initialized")
    
    async def start(self) -> None:
        """Start the real-time pipeline."""
        
        logger.info("Starting real-time pipeline...")
        self.running = True
        
        # Start data source
        await self.data_source.start()
        
        # Start servers
        if self.websocket_streamer:
            await self.websocket_streamer.start()
        
        if self.http_server:
            await self.http_server.start()
        
        # Start processing tasks
        self.tasks = [
            asyncio.create_task(self._data_ingestion_loop()),
            asyncio.create_task(self._streaming_loop())
        ]
        
        logger.info("Real-time pipeline started successfully")
    
    async def stop(self) -> None:
        """Stop the real-time pipeline."""
        
        logger.info("Stopping real-time pipeline...")
        self.running = False
        
        # Cancel tasks
        for task in self.tasks:
            task.cancel()
        
        # Wait for tasks to complete
        await asyncio.gather(*self.tasks, return_exceptions=True)
        
        # Stop components
        await self.data_source.stop()
        
        if self.websocket_streamer:
            await self.websocket_streamer.stop()
        
        if self.http_server:
            await self.http_server.stop()
        
        logger.info("Real-time pipeline stopped")
    
    async def _data_ingestion_loop(self) -> None:
        """Main data ingestion loop."""
        
        logger.info("Starting data ingestion loop...")
        
        try:
            async for data_point in self.data_source.get_data_stream():
                if not self.running:
                    break
                
                # Process data point
                if self.config.enable_real_time_processing:
                    data_point = await self.processor.process_data_point(data_point)
                
                # Add to buffer
                self.buffer.add(data_point)
                
        except asyncio.CancelledError:
            logger.info("Data ingestion loop cancelled")
        except Exception as e:
            logger.error(f"Error in data ingestion loop: {e}")
    
    async def _streaming_loop(self) -> None:
        """Stream data to connected clients."""
        
        logger.info("Starting streaming loop...")
        
        try:
            while self.running:
                # Get latest data
                latest_batch = self.buffer.get_latest(self.config.batch_size)
                
                if latest_batch and self.websocket_streamer:
                    # Prepare streaming data
                    streaming_data = {
                        'type': 'data_batch',
                        'timestamp': datetime.now().isoformat(),
                        'data': [point.to_dict() for point in latest_batch[-10:]]  # Last 10 points
                    }
                    
                    # Broadcast to WebSocket clients
                    await self.websocket_streamer.broadcast_data(streaming_data)
                
                # Stream at reasonable intervals
                await asyncio.sleep(1.0)
                
        except asyncio.CancelledError:
            logger.info("Streaming loop cancelled")
        except Exception as e:
            logger.error(f"Error in streaming loop: {e}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get pipeline statistics."""
        
        latest_data = self.buffer.get_latest(1000)
        
        return {
            'running': self.running,
            'buffer_size': self.buffer.size(),
            'total_processed': self.buffer.total_written,
            'latest_timestamp': latest_data[-1].timestamp.isoformat() if latest_data else None,
            'sensors_active': len(set(point.sensor_id for point in latest_data)),
            'anomalies_detected': len([p for p in latest_data if p.anomaly_score > 2.0])
        }

async def run_streaming_demo(duration: int = 60) -> None:
    """Run streaming pipeline demonstration."""
    
    print("🌊 Real-time Data Pipeline - Step 6 Demonstration")
    print("=" * 60)
    
    # Configuration
    config = StreamConfig(
        polling_interval=0.5,  # 2 Hz
        batch_size=50,
        enable_websocket_streaming=True,
        websocket_port=8765,
        enable_http_api=True,
        http_port=8080,
        anomaly_detection_threshold=2.5
    )
    
    # Create pipeline
    pipeline = RealTimePipeline(config)
    
    try:
        # Start pipeline
        print("Starting real-time pipeline...")
        await pipeline.start()
        
        print(f"✓ Pipeline started successfully!")
        print(f"  • WebSocket server: ws://localhost:{config.websocket_port}")
        print(f"  • HTTP API server: http://localhost:{config.http_port}")
        print(f"  • Anomaly detection threshold: {config.anomaly_detection_threshold}σ")
        
        # Let it run for specified duration
        print(f"\n📊 Streaming live data for {duration} seconds...")
        
        for i in range(duration):
            await asyncio.sleep(1)
            
            if (i + 1) % 10 == 0:
                stats = pipeline.get_statistics()
                print(f"  [{i+1:02d}s] Processed: {stats['total_processed']}, "
                      f"Buffer: {stats['buffer_size']}, "
                      f"Sensors: {stats['sensors_active']}, "
                      f"Anomalies: {stats['anomalies_detected']}")
        
        # Final statistics
        print("\n📈 Final Statistics:")
        final_stats = pipeline.get_statistics()
        
        for key, value in final_stats.items():
            print(f"  • {key.replace('_', ' ').title()}: {value}")
        
        print("\n✅ Step 6: Real-time Data Pipeline & Streaming Analytics - COMPLETED!")
        
    except KeyboardInterrupt:
        print("\n⏹️  Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
    finally:
        # Stop pipeline
        print("\n🛑 Stopping pipeline...")
        await pipeline.stop()
        print("✓ Pipeline stopped successfully")

if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Run demonstration
    asyncio.run(run_streaming_demo(30))  # 30 seconds demo
