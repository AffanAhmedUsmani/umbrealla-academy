"""
Startup manager for orchestrating application initialization.
Handles service startup sequence and dependency management.
"""

import asyncio
from typing import List, Dict, Any, Callable, Optional
from datetime import datetime
import logging
from dataclasses import dataclass
from enum import Enum

from config.settings import get_settings


class ServiceStatus(Enum):
    """Service status enumeration."""
    PENDING = "pending"
    STARTING = "starting"
    RUNNING = "running"
    FAILED = "failed"
    STOPPED = "stopped"


@dataclass
class ServiceInfo:
    """Service information container."""
    name: str
    startup_func: Callable
    dependencies: List[str]
    status: ServiceStatus = ServiceStatus.PENDING
    start_time: Optional[datetime] = None
    error: Optional[str] = None


class StartupManager:
    """Manages application startup sequence and service dependencies."""
    
    def __init__(self):
        """Initialize startup manager."""
        self.settings = get_settings()
        self.logger = logging.getLogger("weather.startup")
        self.services: Dict[str, ServiceInfo] = {}
        self.startup_order: List[str] = []
        
        # Register services
        self._register_services()
    
    def _register_services(self):
        """Register all application services with their dependencies."""
        
        # Database services (no dependencies)
        self.register_service(
            name="influxdb_connection",
            startup_func=self._init_influxdb,
            dependencies=[]
        )
        
        self.register_service(
            name="redis_connection", 
            startup_func=self._init_redis,
            dependencies=[]
        )
        
        self.register_service(
            name="postgres_connection",
            startup_func=self._init_postgres,
            dependencies=[]
        )
        
        # Schema initialization (depends on databases)
        self.register_service(
            name="database_schema",
            startup_func=self._init_database_schema,
            dependencies=["influxdb_connection", "postgres_connection"]
        )
        
        # Data collection service (depends on databases and schema)
        self.register_service(
            name="data_collector",
            startup_func=self._init_data_collector,
            dependencies=["database_schema", "redis_connection"]
        )
        
        # ML service (depends on databases)
        self.register_service(
            name="ml_service",
            startup_func=self._init_ml_service,
            dependencies=["database_schema"]
        )
        
        # Analytics service (depends on databases)
        self.register_service(
            name="analytics_service",
            startup_func=self._init_analytics,
            dependencies=["database_schema"]
        )
        
        # API service (depends on all other services)
        self.register_service(
            name="api_service",
            startup_func=self._init_api,
            dependencies=["data_collector", "ml_service", "analytics_service"]
        )
        
        # Background tasks (depends on all services)
        self.register_service(
            name="background_tasks",
            startup_func=self._init_background_tasks,
            dependencies=["api_service"]
        )
    
    def register_service(self, 
                        name: str, 
                        startup_func: Callable,
                        dependencies: List[str]):
        """Register a service with the startup manager."""
        self.services[name] = ServiceInfo(
            name=name,
            startup_func=startup_func,
            dependencies=dependencies
        )
    
    def _calculate_startup_order(self) -> List[str]:
        """Calculate the order in which services should be started."""
        visited = set()
        temp_visited = set()
        order = []
        
        def visit(service_name: str):
            if service_name in temp_visited:
                raise ValueError(f"Circular dependency detected involving {service_name}")
            
            if service_name not in visited:
                temp_visited.add(service_name)
                
                # Visit dependencies first
                service = self.services[service_name]
                for dep in service.dependencies:
                    if dep not in self.services:
                        raise ValueError(f"Service {service_name} depends on unknown service {dep}")
                    visit(dep)
                
                temp_visited.remove(service_name)
                visited.add(service_name)
                order.append(service_name)
        
        # Visit all services
        for service_name in self.services:
            if service_name not in visited:
                visit(service_name)
        
        return order
    
    async def start_all_services(self) -> bool:
        """Start all services in dependency order."""
        self.logger.info("Starting application services...")
        
        try:
            # Calculate startup order
            self.startup_order = self._calculate_startup_order()
            self.logger.info(f"Service startup order: {' -> '.join(self.startup_order)}")
            
            # Start services in order
            for service_name in self.startup_order:
                success = await self._start_service(service_name)
                if not success:
                    self.logger.error(f"Failed to start service {service_name}")
                    return False
            
            self.logger.info("All services started successfully!")
            return True
            
        except Exception as e:
            self.logger.error(f"Error during service startup: {str(e)}")
            return False
    
    async def _start_service(self, service_name: str) -> bool:
        """Start a single service."""
        service = self.services[service_name]
        
        self.logger.info(f"Starting service: {service_name}")
        service.status = ServiceStatus.STARTING
        service.start_time = datetime.utcnow()
        
        try:
            # Check dependencies
            for dep_name in service.dependencies:
                dep_service = self.services[dep_name]
                if dep_service.status != ServiceStatus.RUNNING:
                    raise RuntimeError(f"Dependency {dep_name} is not running")
            
            # Start the service
            await service.startup_func()
            service.status = ServiceStatus.RUNNING
            
            elapsed = (datetime.utcnow() - service.start_time).total_seconds()
            self.logger.info(f"Service {service_name} started successfully in {elapsed:.2f}s")
            return True
            
        except Exception as e:
            service.status = ServiceStatus.FAILED
            service.error = str(e)
            self.logger.error(f"Failed to start service {service_name}: {str(e)}")
            return False
    
    async def stop_all_services(self):
        """Stop all services in reverse order."""
        self.logger.info("Stopping application services...")
        
        # Stop in reverse order
        for service_name in reversed(self.startup_order):
            await self._stop_service(service_name)
    
    async def _stop_service(self, service_name: str):
        """Stop a single service."""
        service = self.services[service_name]
        
        if service.status == ServiceStatus.RUNNING:
            self.logger.info(f"Stopping service: {service_name}")
            try:
                # Call stop method if it exists
                if hasattr(service.startup_func, 'stop'):
                    await service.startup_func.stop()
                
                service.status = ServiceStatus.STOPPED
                self.logger.info(f"Service {service_name} stopped")
            except Exception as e:
                self.logger.error(f"Error stopping service {service_name}: {str(e)}")
    
    def get_service_status(self) -> Dict[str, Any]:
        """Get status of all services."""
        status = {}
        for name, service in self.services.items():
            status[name] = {
                'status': service.status.value,
                'start_time': service.start_time.isoformat() if service.start_time else None,
                'dependencies': service.dependencies,
                'error': service.error
            }
        return status
    
    # Service initialization methods
    async def _init_influxdb(self):
        """Initialize InfluxDB connection."""
        self.logger.info("Initializing InfluxDB connection...")
        # This will be implemented in the database module
        pass
    
    async def _init_redis(self):
        """Initialize Redis connection."""
        self.logger.info("Initializing Redis connection...")
        # This will be implemented in the database module
        pass
    
    async def _init_postgres(self):
        """Initialize PostgreSQL connection."""
        self.logger.info("Initializing PostgreSQL connection...")
        # This will be implemented in the database module
        pass
    
    async def _init_database_schema(self):
        """Initialize database schemas."""
        self.logger.info("Initializing database schemas...")
        # This will be implemented in the database module
        pass
    
    async def _init_data_collector(self):
        """Initialize data collection service."""
        self.logger.info("Initializing data collection service...")
        # This will be implemented in the data pipeline module
        pass
    
    async def _init_ml_service(self):
        """Initialize ML prediction service."""
        self.logger.info("Initializing ML service...")
        # This will be implemented in the models module
        pass
    
    async def _init_analytics(self):
        """Initialize analytics service.""" 
        self.logger.info("Initializing analytics service...")
        # This will be implemented in the analytics module
        pass
    
    async def _init_api(self):
        """Initialize API service."""
        self.logger.info("Initializing API service...")
        # This will be implemented in the API module
        pass
    
    async def _init_background_tasks(self):
        """Initialize background tasks."""
        self.logger.info("Initializing background tasks...")
        # This will be implemented for periodic tasks
        pass
