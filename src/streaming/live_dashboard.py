"""
Live Dashboard with WebSocket Updates
Real-time dashboard for monitoring streaming weather data.
"""

import asyncio
import json
import logging
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from pathlib import Path
import webbrowser
from aiohttp import web, WSMsgType
import aiohttp_cors

logger = logging.getLogger(__name__)

class LiveDashboard:
    """Live dashboard server with WebSocket support."""
    
    def __init__(self, port: int = 8888):
        self.port = port
        self.app = web.Application()
        self.websocket_clients = set()
        self.data_buffer = []
        self.max_buffer_size = 1000
        
        # Statistics
        self.stats = {
            'total_messages': 0,
            'connected_clients': 0,
            'uptime_start': datetime.now(),
            'data_points_received': 0,
            'alerts_sent': 0
        }
        
        self._setup_routes()
        self._setup_cors()
        
        logger.info(f"LiveDashboard initialized on port {port}")
    
    def _setup_routes(self) -> None:
        """Setup HTTP routes."""
        
        # Static file serving
        self.app.router.add_get('/', self._serve_index)
        self.app.router.add_get('/dashboard', self._serve_dashboard)
        # self.app.router.add_static('/static', 'static', show_index=True)  # Comment out static files
        
        # API endpoints
        self.app.router.add_get('/api/stats', self._get_stats)
        self.app.router.add_get('/api/data/latest', self._get_latest_data)
        self.app.router.add_get('/api/data/history', self._get_historical_data)
        
        # WebSocket endpoint
        self.app.router.add_get('/ws', self._websocket_handler)
    
    def _setup_cors(self) -> None:
        """Setup CORS for cross-origin requests."""
        
        cors = aiohttp_cors.setup(self.app, defaults={
            "*": aiohttp_cors.ResourceOptions(
                allow_credentials=True,
                expose_headers="*",
                allow_headers="*",
                allow_methods="*"
            )
        })
        
        # Add CORS to all routes
        for route in list(self.app.router.routes()):
            cors.add(route)
    
    async def _serve_index(self, request) -> web.Response:
        """Serve index page."""
        return web.Response(
            text=self._get_index_html(),
            content_type='text/html'
        )
    
    async def _serve_dashboard(self, request) -> web.Response:
        """Serve dashboard page."""
        return web.Response(
            text=self._get_dashboard_html(),
            content_type='text/html'
        )
    
    async def _get_stats(self, request) -> web.Response:
        """Get dashboard statistics."""
        
        current_stats = self.stats.copy()
        current_stats['uptime_seconds'] = (
            datetime.now() - current_stats['uptime_start']
        ).total_seconds()
        current_stats['uptime_start'] = current_stats['uptime_start'].isoformat()
        current_stats['connected_clients'] = len(self.websocket_clients)
        current_stats['buffer_size'] = len(self.data_buffer)
        
        return web.json_response(current_stats)
    
    async def _get_latest_data(self, request) -> web.Response:
        """Get latest data points."""
        
        limit = int(request.query.get('limit', 50))
        latest_data = self.data_buffer[-limit:] if self.data_buffer else []
        
        return web.json_response({
            'data': latest_data,
            'count': len(latest_data),
            'timestamp': datetime.now().isoformat()
        })
    
    async def _get_historical_data(self, request) -> web.Response:
        """Get historical data with filtering."""
        
        # Parse query parameters
        sensor_id = request.query.get('sensor_id')
        metric = request.query.get('metric')
        hours = int(request.query.get('hours', 1))
        
        # Filter data
        cutoff_time = datetime.now() - timedelta(hours=hours)
        filtered_data = []
        
        for point in self.data_buffer:
            point_time = datetime.fromisoformat(point['timestamp'])
            
            if point_time < cutoff_time:
                continue
            
            if sensor_id and point.get('sensor_id') != sensor_id:
                continue
            
            if metric and metric not in point.get('data', {}):
                continue
            
            filtered_data.append(point)
        
        return web.json_response({
            'data': filtered_data,
            'count': len(filtered_data),
            'filters': {
                'sensor_id': sensor_id,
                'metric': metric,
                'hours': hours
            }
        })
    
    async def _websocket_handler(self, request) -> web.WebSocketResponse:
        """Handle WebSocket connections."""
        
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        
        self.websocket_clients.add(ws)
        self.stats['connected_clients'] = len(self.websocket_clients)
        
        logger.info(f"WebSocket client connected. Total clients: {len(self.websocket_clients)}")
        
        # Send initial data
        if self.data_buffer:
            initial_data = {
                'type': 'initial_data',
                'data': self.data_buffer[-10:],  # Last 10 points
                'timestamp': datetime.now().isoformat()
            }
            await ws.send_str(json.dumps(initial_data))
        
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                        await self._handle_websocket_message(ws, data)
                    except json.JSONDecodeError:
                        logger.warning("Invalid JSON received from WebSocket client")
                elif msg.type == WSMsgType.ERROR:
                    logger.error(f"WebSocket error: {ws.exception()}")
                    break
        
        except Exception as e:
            logger.error(f"WebSocket handler error: {e}")
        
        finally:
            self.websocket_clients.discard(ws)
            self.stats['connected_clients'] = len(self.websocket_clients)
            logger.info(f"WebSocket client disconnected. Total clients: {len(self.websocket_clients)}")
        
        return ws
    
    async def _handle_websocket_message(self, ws: web.WebSocketResponse, data: Dict[str, Any]) -> None:
        """Handle incoming WebSocket messages."""
        
        message_type = data.get('type')
        
        if message_type == 'ping':
            await ws.send_str(json.dumps({
                'type': 'pong',
                'timestamp': datetime.now().isoformat()
            }))
        
        elif message_type == 'subscribe':
            # Handle subscription requests
            filters = data.get('filters', {})
            await ws.send_str(json.dumps({
                'type': 'subscription_ack',
                'filters': filters,
                'timestamp': datetime.now().isoformat()
            }))
        
        elif message_type == 'get_stats':
            stats = await self._get_current_stats()
            await ws.send_str(json.dumps({
                'type': 'stats',
                'data': stats,
                'timestamp': datetime.now().isoformat()
            }))
    
    async def add_data_point(self, data_point: Dict[str, Any]) -> None:
        """Add new data point and broadcast to clients."""
        
        # Add to buffer
        self.data_buffer.append(data_point)
        self.stats['data_points_received'] += 1
        
        # Maintain buffer size
        if len(self.data_buffer) > self.max_buffer_size:
            self.data_buffer.pop(0)
        
        # Broadcast to WebSocket clients
        await self._broadcast_data_point(data_point)
    
    async def add_alert(self, alert: Dict[str, Any]) -> None:
        """Add alert and broadcast to clients."""
        
        self.stats['alerts_sent'] += 1
        
        # Broadcast alert
        message = {
            'type': 'alert',
            'data': alert,
            'timestamp': datetime.now().isoformat()
        }
        
        await self._broadcast_to_clients(message)
    
    async def _broadcast_data_point(self, data_point: Dict[str, Any]) -> None:
        """Broadcast data point to all connected clients."""
        
        message = {
            'type': 'data_point',
            'data': data_point,
            'timestamp': datetime.now().isoformat()
        }
        
        await self._broadcast_to_clients(message)
    
    async def _broadcast_to_clients(self, message: Dict[str, Any]) -> None:
        """Broadcast message to all WebSocket clients."""
        
        if not self.websocket_clients:
            return
        
        message_str = json.dumps(message)
        disconnected_clients = set()
        
        for client in self.websocket_clients:
            try:
                await client.send_str(message_str)
            except Exception as e:
                logger.warning(f"Failed to send message to client: {e}")
                disconnected_clients.add(client)
        
        # Remove disconnected clients
        self.websocket_clients -= disconnected_clients
        
        if disconnected_clients:
            self.stats['connected_clients'] = len(self.websocket_clients)
    
    async def _get_current_stats(self) -> Dict[str, Any]:
        """Get current dashboard statistics."""
        
        if not self.data_buffer:
            return {'message': 'No data available'}
        
        # Calculate statistics from recent data
        recent_data = self.data_buffer[-100:]  # Last 100 points
        
        sensors = set()
        metrics = set()
        anomalies = 0
        
        for point in recent_data:
            sensors.add(point.get('sensor_id', 'unknown'))
            if 'data' in point:
                metrics.update(point['data'].keys())
            
            if point.get('anomaly_score', 0) > 2.0:
                anomalies += 1
        
        return {
            'total_points': len(self.data_buffer),
            'recent_points': len(recent_data),
            'active_sensors': list(sensors),
            'metrics': list(metrics),
            'anomalies_detected': anomalies,
            'connected_clients': len(self.websocket_clients)
        }
    
    def _get_index_html(self) -> str:
        """Get index HTML page."""
        
        return f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Weather Monitoring System</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            min-height: 100vh;
        }}
        .container {{
            max-width: 800px;
            margin: 0 auto;
            text-align: center;
        }}
        h1 {{
            font-size: 3em;
            margin-bottom: 0.5em;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }}
        .subtitle {{
            font-size: 1.2em;
            margin-bottom: 2em;
            opacity: 0.9;
        }}
        .features {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin: 3em 0;
        }}
        .feature {{
            background: rgba(255,255,255,0.1);
            padding: 20px;
            border-radius: 10px;
            backdrop-filter: blur(10px);
        }}
        .feature h3 {{
            margin-top: 0;
            color: #ffd700;
        }}
        .buttons {{
            margin: 3em 0;
        }}
        .btn {{
            display: inline-block;
            padding: 15px 30px;
            margin: 10px;
            background: rgba(255,255,255,0.2);
            color: white;
            text-decoration: none;
            border-radius: 25px;
            transition: all 0.3s ease;
            border: 2px solid rgba(255,255,255,0.3);
        }}
        .btn:hover {{
            background: rgba(255,255,255,0.3);
            transform: translateY(-2px);
        }}
        .btn-primary {{
            background: #28a745;
            border-color: #28a745;
        }}
        .status {{
            margin-top: 2em;
            padding: 20px;
            background: rgba(0,0,0,0.2);
            border-radius: 10px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🌦️ Weather Monitoring System</h1>
        <p class="subtitle">Real-time Streaming Analytics & Machine Learning</p>
        
        <div class="features">
            <div class="feature">
                <h3>📊 Live Dashboard</h3>
                <p>Real-time visualization of weather data from multiple sensors with interactive charts.</p>
            </div>
            <div class="feature">
                <h3>🤖 Machine Learning</h3>
                <p>Advanced forecasting models with anomaly detection and predictive analytics.</p>
            </div>
            <div class="feature">
                <h3>🌊 Streaming Data</h3>
                <p>High-throughput data pipeline with WebSocket streaming and message queues.</p>
            </div>
            <div class="feature">
                <h3>🚨 Alerts</h3>
                <p>Intelligent alerting system with configurable thresholds and notifications.</p>
            </div>
        </div>
        
        <div class="buttons">
            <a href="/dashboard" class="btn btn-primary">🚀 Launch Dashboard</a>
            <a href="/api/stats" class="btn">📈 View Stats</a>
            <a href="/api/data/latest" class="btn">📡 Latest Data</a>
        </div>
        
        <div class="status" id="status">
            <p>🔄 Checking system status...</p>
        </div>
    </div>
    
    <script>
        // Check system status
        fetch('/api/stats')
            .then(response => response.json())
            .then(data => {{
                const statusDiv = document.getElementById('status');
                statusDiv.innerHTML = `
                    <h3>✅ System Status: Online</h3>
                    <p>📊 Data Points: ${{data.data_points_received.toLocaleString()}}</p>
                    <p>👥 Connected Clients: ${{data.connected_clients}}</p>
                    <p>🔴 Alerts Sent: ${{data.alerts_sent}}</p>
                    <p>⏱️ Uptime: ${{Math.round(data.uptime_seconds / 60)}} minutes</p>
                `;
            }})
            .catch(error => {{
                const statusDiv = document.getElementById('status');
                statusDiv.innerHTML = '<p>❌ System Status: Offline</p>';
            }});
    </script>
</body>
</html>
"""
    
    def _get_dashboard_html(self) -> str:
        """Get dashboard HTML page."""
        
        return f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Live Weather Dashboard</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 0;
            background: #1a1a2e;
            color: white;
        }}
        .header {{
            background: linear-gradient(135deg, #16213e 0%, #0f3460 100%);
            padding: 1rem;
            box-shadow: 0 2px 10px rgba(0,0,0,0.3);
        }}
        .header h1 {{
            margin: 0;
            text-align: center;
            color: #64b5f6;
        }}
        .controls {{
            display: flex;
            justify-content: center;
            gap: 20px;
            margin: 20px 0;
            flex-wrap: wrap;
        }}
        .control {{
            background: #16213e;
            padding: 10px 20px;
            border-radius: 5px;
            border: 1px solid #64b5f6;
        }}
        .control select, .control input {{
            background: #1a1a2e;
            color: white;
            border: 1px solid #64b5f6;
            padding: 5px;
            border-radius: 3px;
        }}
        .dashboard {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            padding: 20px;
            max-width: 1400px;
            margin: 0 auto;
        }}
        .chart-container {{
            background: #16213e;
            border-radius: 10px;
            padding: 20px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.3);
        }}
        .chart-container h3 {{
            margin-top: 0;
            color: #64b5f6;
            text-align: center;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin-bottom: 20px;
        }}
        .stat-card {{
            background: #16213e;
            padding: 15px;
            border-radius: 8px;
            text-align: center;
            border: 1px solid #64b5f6;
        }}
        .stat-value {{
            font-size: 2em;
            font-weight: bold;
            color: #64b5f6;
        }}
        .stat-label {{
            opacity: 0.8;
            margin-top: 5px;
        }}
        .alerts {{
            grid-column: span 2;
            background: #d32f2f;
            border-radius: 10px;
            padding: 20px;
            margin-top: 20px;
        }}
        .connection-status {{
            position: fixed;
            top: 20px;
            right: 20px;
            padding: 10px 20px;
            border-radius: 5px;
            font-weight: bold;
        }}
        .connected {{ background: #28a745; }}
        .disconnected {{ background: #dc3545; }}
        .data-table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 10px;
        }}
        .data-table th, .data-table td {{
            padding: 8px;
            text-align: left;
            border-bottom: 1px solid #64b5f6;
        }}
        .data-table th {{
            background: #0f3460;
        }}
        @media (max-width: 768px) {{
            .dashboard {{
                grid-template-columns: 1fr;
            }}
            .alerts {{
                grid-column: span 1;
            }}
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>🌦️ Live Weather Dashboard</h1>
        <div id="connectionStatus" class="connection-status disconnected">🔴 Disconnected</div>
    </div>
    
    <div class="controls">
        <div class="control">
            <label>Sensor: </label>
            <select id="sensorSelect">
                <option value="">All Sensors</option>
            </select>
        </div>
        <div class="control">
            <label>Metric: </label>
            <select id="metricSelect">
                <option value="temperature">Temperature</option>
                <option value="humidity">Humidity</option>
                <option value="pressure">Pressure</option>
                <option value="wind_speed">Wind Speed</option>
            </select>
        </div>
        <div class="control">
            <label>Time Range: </label>
            <select id="timeRange">
                <option value="1">Last Hour</option>
                <option value="6">Last 6 Hours</option>
                <option value="24">Last 24 Hours</option>
            </select>
        </div>
        <div class="control">
            <button onclick="refreshDashboard()">🔄 Refresh</button>
        </div>
    </div>
    
    <div class="stats-grid">
        <div class="stat-card">
            <div class="stat-value" id="totalPoints">0</div>
            <div class="stat-label">Total Data Points</div>
        </div>
        <div class="stat-card">
            <div class="stat-value" id="activeSensors">0</div>
            <div class="stat-label">Active Sensors</div>
        </div>
        <div class="stat-card">
            <div class="stat-value" id="connectedClients">0</div>
            <div class="stat-label">Connected Clients</div>
        </div>
        <div class="stat-card">
            <div class="stat-value" id="anomalies">0</div>
            <div class="stat-label">Anomalies Detected</div>
        </div>
    </div>
    
    <div class="dashboard">
        <div class="chart-container">
            <h3>📈 Real-time Data</h3>
            <canvas id="realtimeChart"></canvas>
        </div>
        
        <div class="chart-container">
            <h3>📊 Sensor Comparison</h3>
            <canvas id="comparisonChart"></canvas>
        </div>
        
        <div class="chart-container">
            <h3>🔍 Anomaly Detection</h3>
            <canvas id="anomalyChart"></canvas>
        </div>
        
        <div class="chart-container">
            <h3>📋 Latest Data</h3>
            <div style="max-height: 300px; overflow-y: auto;">
                <table class="data-table" id="dataTable">
                    <thead>
                        <tr>
                            <th>Time</th>
                            <th>Sensor</th>
                            <th>Temperature</th>
                            <th>Humidity</th>
                            <th>Status</th>
                        </tr>
                    </thead>
                    <tbody></tbody>
                </table>
            </div>
        </div>
    </div>
    
    <div id="alerts" class="alerts" style="display: none;">
        <h3>🚨 Recent Alerts</h3>
        <div id="alertsList"></div>
    </div>
    
    <script>
        // WebSocket connection
        let ws = null;
        let charts = {{}};
        let dataBuffer = [];
        let alertsList = [];
        
        // Initialize dashboard
        document.addEventListener('DOMContentLoaded', function() {{
            initWebSocket();
            initCharts();
            loadInitialData();
            setInterval(updateStats, 5000); // Update stats every 5 seconds
        }});
        
        function initWebSocket() {{
            const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
            const wsUrl = `${{protocol}}//${{window.location.host}}/ws`;
            
            ws = new WebSocket(wsUrl);
            
            ws.onopen = function() {{
                updateConnectionStatus(true);
                console.log('WebSocket connected');
            }};
            
            ws.onmessage = function(event) {{
                const data = JSON.parse(event.data);
                handleWebSocketMessage(data);
            }};
            
            ws.onclose = function() {{
                updateConnectionStatus(false);
                console.log('WebSocket disconnected');
                // Reconnect after 5 seconds
                setTimeout(initWebSocket, 5000);
            }};
            
            ws.onerror = function(error) {{
                console.error('WebSocket error:', error);
                updateConnectionStatus(false);
            }};
        }}
        
        function updateConnectionStatus(connected) {{
            const statusDiv = document.getElementById('connectionStatus');
            if (connected) {{
                statusDiv.textContent = '🟢 Connected';
                statusDiv.className = 'connection-status connected';
            }} else {{
                statusDiv.textContent = '🔴 Disconnected';
                statusDiv.className = 'connection-status disconnected';
            }}
        }}
        
        function handleWebSocketMessage(data) {{
            switch(data.type) {{
                case 'data_point':
                    addDataPoint(data.data);
                    break;
                case 'alert':
                    addAlert(data.data);
                    break;
                case 'initial_data':
                    dataBuffer = data.data || [];
                    updateCharts();
                    updateDataTable();
                    break;
                case 'stats':
                    updateStatsDisplay(data.data);
                    break;
            }}
        }}
        
        function addDataPoint(point) {{
            dataBuffer.push(point);
            // Keep only last 1000 points
            if (dataBuffer.length > 1000) {{
                dataBuffer.shift();
            }}
            updateCharts();
            updateDataTable();
        }}
        
        function addAlert(alert) {{
            alertsList.unshift(alert);
            alertsList = alertsList.slice(0, 10); // Keep only last 10 alerts
            updateAlertsDisplay();
        }}
        
        function initCharts() {{
            // Real-time chart
            const realtimeCtx = document.getElementById('realtimeChart').getContext('2d');
            charts.realtime = new Chart(realtimeCtx, {{
                type: 'line',
                data: {{
                    labels: [],
                    datasets: [{{
                        label: 'Temperature (°C)',
                        data: [],
                        borderColor: '#64b5f6',
                        backgroundColor: 'rgba(100, 181, 246, 0.1)',
                        tension: 0.4
                    }}]
                }},
                options: {{
                    responsive: true,
                    scales: {{
                        x: {{
                            display: false
                        }},
                        y: {{
                            beginAtZero: false,
                            grid: {{
                                color: 'rgba(255, 255, 255, 0.1)'
                            }},
                            ticks: {{
                                color: 'white'
                            }}
                        }}
                    }},
                    plugins: {{
                        legend: {{
                            labels: {{
                                color: 'white'
                            }}
                        }}
                    }}
                }}
            }});
            
            // Comparison chart
            const comparisonCtx = document.getElementById('comparisonChart').getContext('2d');
            charts.comparison = new Chart(comparisonCtx, {{
                type: 'bar',
                data: {{
                    labels: [],
                    datasets: [{{
                        label: 'Average Temperature',
                        data: [],
                        backgroundColor: 'rgba(100, 181, 246, 0.8)'
                    }}]
                }},
                options: {{
                    responsive: true,
                    scales: {{
                        y: {{
                            beginAtZero: false,
                            grid: {{
                                color: 'rgba(255, 255, 255, 0.1)'
                            }},
                            ticks: {{
                                color: 'white'
                            }}
                        }},
                        x: {{
                            grid: {{
                                color: 'rgba(255, 255, 255, 0.1)'
                            }},
                            ticks: {{
                                color: 'white'
                            }}
                        }}
                    }},
                    plugins: {{
                        legend: {{
                            labels: {{
                                color: 'white'
                            }}
                        }}
                    }}
                }}
            }});
            
            // Anomaly chart
            const anomalyCtx = document.getElementById('anomalyChart').getContext('2d');
            charts.anomaly = new Chart(anomalyCtx, {{
                type: 'scatter',
                data: {{
                    datasets: [{{
                        label: 'Normal',
                        data: [],
                        backgroundColor: 'rgba(76, 175, 80, 0.6)'
                    }}, {{
                        label: 'Anomaly',
                        data: [],
                        backgroundColor: 'rgba(244, 67, 54, 0.8)'
                    }}]
                }},
                options: {{
                    responsive: true,
                    scales: {{
                        x: {{
                            type: 'linear',
                            position: 'bottom',
                            title: {{
                                display: true,
                                text: 'Time',
                                color: 'white'
                            }},
                            grid: {{
                                color: 'rgba(255, 255, 255, 0.1)'
                            }},
                            ticks: {{
                                color: 'white'
                            }}
                        }},
                        y: {{
                            title: {{
                                display: true,
                                text: 'Temperature',
                                color: 'white'
                            }},
                            grid: {{
                                color: 'rgba(255, 255, 255, 0.1)'
                            }},
                            ticks: {{
                                color: 'white'
                            }}
                        }}
                    }},
                    plugins: {{
                        legend: {{
                            labels: {{
                                color: 'white'
                            }}
                        }}
                    }}
                }}
            }});
        }}
        
        function updateCharts() {{
            if (!dataBuffer.length) return;
            
            const selectedMetric = document.getElementById('metricSelect').value;
            
            // Update real-time chart
            const recentData = dataBuffer.slice(-50);
            charts.realtime.data.labels = recentData.map((_, i) => i);
            charts.realtime.data.datasets[0].data = recentData.map(p => p.data && p.data[selectedMetric]);
            charts.realtime.data.datasets[0].label = `${{selectedMetric.charAt(0).toUpperCase() + selectedMetric.slice(1)}} (${{getUnit(selectedMetric)}})`;
            charts.realtime.update('none');
            
            // Update comparison chart
            const sensorGroups = {{}};
            recentData.forEach(point => {{
                if (!sensorGroups[point.sensor_id]) {{
                    sensorGroups[point.sensor_id] = [];
                }}
                if (point.data && point.data[selectedMetric] !== undefined) {{
                    sensorGroups[point.sensor_id].push(point.data[selectedMetric]);
                }}
            }});
            
            const sensorLabels = Object.keys(sensorGroups);
            const sensorAverages = sensorLabels.map(sensor => {{
                const values = sensorGroups[sensor];
                return values.reduce((a, b) => a + b, 0) / values.length;
            }});
            
            charts.comparison.data.labels = sensorLabels;
            charts.comparison.data.datasets[0].data = sensorAverages;
            charts.comparison.data.datasets[0].label = `Average ${{selectedMetric}}`;
            charts.comparison.update('none');
            
            // Update anomaly chart
            const normalData = [];
            const anomalyData = [];
            
            recentData.forEach((point, index) => {{
                if (point.data && point.data[selectedMetric] !== undefined) {{
                    const dataPoint = {{
                        x: index,
                        y: point.data[selectedMetric]
                    }};
                    
                    if (point.anomaly_score > 2.0) {{
                        anomalyData.push(dataPoint);
                    }} else {{
                        normalData.push(dataPoint);
                    }}
                }}
            }});
            
            charts.anomaly.data.datasets[0].data = normalData;
            charts.anomaly.data.datasets[1].data = anomalyData;
            charts.anomaly.update('none');
        }}
        
        function updateDataTable() {{
            const tbody = document.querySelector('#dataTable tbody');
            tbody.innerHTML = '';
            
            const recentData = dataBuffer.slice(-10).reverse();
            
            recentData.forEach(point => {{
                const row = tbody.insertRow();
                const time = new Date(point.timestamp).toLocaleTimeString();
                const temp = point.data && point.data.temperature ? point.data.temperature.toFixed(1) : 'N/A';
                const humidity = point.data && point.data.humidity ? point.data.humidity.toFixed(1) : 'N/A';
                const status = point.anomaly_score > 2.0 ? '🚨 Anomaly' : '✅ Normal';
                
                row.innerHTML = `
                    <td>${{time}}</td>
                    <td>${{point.sensor_id || 'Unknown'}}</td>
                    <td>${{temp}}°C</td>
                    <td>${{humidity}}%</td>
                    <td>${{status}}</td>
                `;
                
                if (point.anomaly_score > 2.0) {{
                    row.style.backgroundColor = 'rgba(244, 67, 54, 0.2)';
                }}
            }});
        }}
        
        function updateAlertsDisplay() {{
            const alertsDiv = document.getElementById('alerts');
            const alertsList = document.getElementById('alertsList');
            
            if (alertsList.length > 0) {{
                alertsDiv.style.display = 'block';
                alertsList.innerHTML = alertsList.map(alert => `
                    <div style="margin: 10px 0; padding: 10px; background: rgba(0,0,0,0.3); border-radius: 5px;">
                        <strong>${{alert.type || 'Alert'}}</strong> - ${{alert.message || 'No message'}}
                        <br><small>${{new Date(alert.timestamp).toLocaleString()}}</small>
                    </div>
                `).join('');
            }}
        }}
        
        function updateStats() {{
            fetch('/api/stats')
                .then(response => response.json())
                .then(data => updateStatsDisplay(data))
                .catch(error => console.error('Error fetching stats:', error));
        }}
        
        function updateStatsDisplay(stats) {{
            document.getElementById('totalPoints').textContent = stats.data_points_received || 0;
            document.getElementById('connectedClients').textContent = stats.connected_clients || 0;
            document.getElementById('activeSensors').textContent = stats.active_sensors ? stats.active_sensors.length : 0;
            document.getElementById('anomalies').textContent = stats.anomalies_detected || 0;
        }}
        
        function loadInitialData() {{
            fetch('/api/data/latest?limit=100')
                .then(response => response.json())
                .then(data => {{
                    dataBuffer = data.data || [];
                    updateCharts();
                    updateDataTable();
                }})
                .catch(error => console.error('Error loading initial data:', error));
        }}
        
        function refreshDashboard() {{
            loadInitialData();
            updateStats();
        }}
        
        function getUnit(metric) {{
            const units = {{
                'temperature': '°C',
                'humidity': '%',
                'pressure': 'hPa',
                'wind_speed': 'm/s'
            }};
            return units[metric] || '';
        }}
        
        // Event listeners
        document.getElementById('metricSelect').addEventListener('change', updateCharts);
        document.getElementById('sensorSelect').addEventListener('change', updateCharts);
        document.getElementById('timeRange').addEventListener('change', function() {{
            // Implement time range filtering
            const hours = parseInt(this.value);
            fetch(`/api/data/history?hours=${{hours}}`)
                .then(response => response.json())
                .then(data => {{
                    dataBuffer = data.data || [];
                    updateCharts();
                    updateDataTable();
                }});
        }});
    </script>
</body>
</html>
"""
    
    async def start(self) -> None:
        """Start the dashboard server."""
        
        runner = web.AppRunner(self.app)
        await runner.setup()
        
        site = web.TCPSite(runner, 'localhost', self.port)
        await site.start()
        
        logger.info(f"Live dashboard server started on http://localhost:{self.port}")
        
        # Try to open browser
        try:
            webbrowser.open(f"http://localhost:{self.port}")
        except:
            pass  # Browser opening is optional
        
        return runner, site

async def demo_live_dashboard(duration: int = 60) -> None:
    """Demonstrate the live dashboard."""
    
    print("📱 Live Dashboard - Step 6 Component")
    print("=" * 60)
    
    dashboard = LiveDashboard(port=8888)
    
    try:
        # Start dashboard
        runner, site = await dashboard.start()
        print("✓ Dashboard server started at http://localhost:8888")
        
        # Simulate data streaming
        print(f"\n📊 Simulating live data for {duration} seconds...")
        
        import random
        sensor_ids = [f"sensor_{i:02d}" for i in range(5)]
        
        for i in range(duration):
            # Generate sample data
            for sensor_id in sensor_ids:
                data_point = {
                    'timestamp': datetime.now().isoformat(),
                    'sensor_id': sensor_id,
                    'data': {
                        'temperature': 20 + random.uniform(-5, 15),
                        'humidity': 60 + random.uniform(-20, 30),
                        'pressure': 1013 + random.uniform(-20, 20),
                        'wind_speed': 5 + random.uniform(0, 10)
                    },
                    'anomaly_score': random.uniform(0, 4) if random.random() < 0.05 else random.uniform(0, 1)
                }
                
                await dashboard.add_data_point(data_point)
            
            # Occasionally send alerts
            if i % 20 == 0 and i > 0:
                alert = {
                    'type': 'temperature_anomaly',
                    'message': f'High temperature detected on {random.choice(sensor_ids)}',
                    'timestamp': datetime.now().isoformat(),
                    'severity': 'warning'
                }
                await dashboard.add_alert(alert)
            
            await asyncio.sleep(1)
            
            if (i + 1) % 15 == 0:
                stats = await dashboard._get_current_stats()
                print(f"  [{i+1:02d}s] Clients: {len(dashboard.websocket_clients)}, "
                      f"Data points: {len(dashboard.data_buffer)}, "
                      f"Anomalies: {stats.get('anomalies_detected', 0)}")
        
        print(f"\n✅ Dashboard demonstration completed!")
        print(f"Visit http://localhost:8888 to view the live dashboard")
        
        # Keep running for a bit more
        print("Dashboard will stay online for 30 more seconds...")
        await asyncio.sleep(30)
        
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        # Cleanup
        try:
            await site.stop()
            await runner.cleanup()
        except:
            pass
        
        print("✓ Dashboard server stopped")

if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Run demonstration
    asyncio.run(demo_live_dashboard(45))
