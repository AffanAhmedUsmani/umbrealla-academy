"""
System Orchestrator - Step 9 Component
======================================

Main coordination engine that orchestrates all weather system components.
Manages lifecycle, coordination, and communication between subsystems.
"""

import asyncio
import logging
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Callable, Awaitable
from dataclasses import dataclass, field
from enum import Enum
import json
from pathlib import Path

logger = logging.getLogger(__name__)

class SystemState(Enum):
    """System operational states."""
    INITIALIZING = "initializing"
    RUNNING = "running"
    DEGRADED = "degraded"
    MAINTENANCE = "maintenance"
    STOPPED = "stopped"
    ERROR = "error"

class ComponentType(Enum):
    """Types of system components."""
    DATA_INGESTION = "data_ingestion"
    DATA_PROCESSING = "data_processing"
    ANALYTICS = "analytics"
    ML_MODELS = "ml_models"
    STREAMING = "streaming"
    STORAGE = "storage"
    API = "api"
    MONITORING = "monitoring"
    ALERTING = "alerting"

@dataclass
class OrchestrationConfig:
    """Configuration for system orchestration."""
    startup_timeout: int = 300  # seconds
    health_check_interval: int = 30  # seconds
    graceful_shutdown_timeout: int = 60  # seconds
    enable_auto_recovery: bool = True
    max_restart_attempts: int = 3
    restart_delay: int = 10  # seconds
    component_dependencies: Dict[str, List[str]] = field(default_factory=dict)
    scaling_config: Dict[str, Any] = field(default_factory=dict)
    resource_limits: Dict[str, Any] = field(default_factory=dict)

@dataclass 
class ComponentInfo:
    """Information about a system component."""
    name: str
    component_type: ComponentType
    instance: Any
    state: SystemState = SystemState.INITIALIZING
    health_score: float = 1.0
    last_health_check: Optional[datetime] = None
    restart_count: int = 0
    startup_time: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

class SystemOrchestrator:
    """Main system orchestration engine."""
    
    def __init__(self, config: Optional[OrchestrationConfig] = None):
        """Initialize the system orchestrator."""
        self.config = config or OrchestrationConfig()
        self.state = SystemState.INITIALIZING
        self.components: Dict[str, ComponentInfo] = {}
        self.startup_order: List[str] = []
        self.shutdown_order: List[str] = []
        
        # Event handlers
        self.event_handlers: Dict[str, List[Callable]] = {}
        
        # Background tasks
        self.background_tasks: List[asyncio.Task] = []
        self.health_check_task: Optional[asyncio.Task] = None
        
        # Metrics and monitoring
        self.startup_start_time: Optional[datetime] = None
        self.system_metrics: Dict[str, Any] = {}
        
        logger.info("SystemOrchestrator initialized")
    
    def register_component(self, 
                          name: str, 
                          component: Any,
                          component_type: ComponentType,
                          dependencies: Optional[List[str]] = None,
                          metadata: Optional[Dict[str, Any]] = None) -> None:
        """Register a component with the orchestrator."""
        
        info = ComponentInfo(
            name=name,
            component_type=component_type,
            instance=component,
            metadata=metadata or {}
        )
        
        self.components[name] = info
        
        # Store dependencies
        if dependencies:
            self.config.component_dependencies[name] = dependencies
        
        logger.info(f"Registered component: {name} ({component_type.value})")
    
    def _calculate_startup_order(self) -> List[str]:
        """Calculate optimal component startup order based on dependencies."""
        order = []
        visited = set()
        visiting = set()
        
        def visit(component_name: str):
            if component_name in visiting:
                raise ValueError(f"Circular dependency detected involving {component_name}")
            if component_name in visited:
                return
                
            visiting.add(component_name)
            
            # Visit dependencies first
            dependencies = self.config.component_dependencies.get(component_name, [])
            for dep in dependencies:
                if dep in self.components:
                    visit(dep)
            
            visiting.remove(component_name)
            visited.add(component_name)
            order.append(component_name)
        
        # Visit all components
        for component_name in self.components:
            visit(component_name)
        
        return order
    
    async def start_system(self) -> None:
        """Start the entire weather system."""
        
        logger.info("Starting weather system orchestration...")
        self.startup_start_time = datetime.now()
        self.state = SystemState.INITIALIZING
        
        try:
            # Calculate startup order
            self.startup_order = self._calculate_startup_order()
            self.shutdown_order = list(reversed(self.startup_order))
            
            logger.info(f"Component startup order: {' -> '.join(self.startup_order)}")
            
            # Start components in order
            for component_name in self.startup_order:
                await self._start_component(component_name)
            
            # Start health monitoring
            self.health_check_task = asyncio.create_task(self._health_monitor_loop())
            
            # Start background tasks
            await self._start_background_tasks()
            
            self.state = SystemState.RUNNING
            startup_time = (datetime.now() - self.startup_start_time).total_seconds()
            
            logger.info(f"Weather system started successfully in {startup_time:.2f} seconds")
            await self._emit_event("system_started", {"startup_time": startup_time})
            
        except Exception as e:
            self.state = SystemState.ERROR
            logger.error(f"Failed to start weather system: {e}")
            await self._emit_event("system_startup_failed", {"error": str(e)})
            raise
    
    async def _start_component(self, component_name: str) -> None:
        """Start a specific component."""
        
        if component_name not in self.components:
            raise ValueError(f"Component {component_name} not registered")
        
        component_info = self.components[component_name]
        logger.info(f"Starting component: {component_name}")
        
        try:
            component_info.startup_time = datetime.now()
            component_info.state = SystemState.INITIALIZING
            
            # Check if component has async start method
            component = component_info.instance
            if hasattr(component, 'start'):
                if asyncio.iscoroutinefunction(component.start):
                    await component.start()
                else:
                    component.start()
            elif hasattr(component, 'initialize'):
                if asyncio.iscoroutinefunction(component.initialize):
                    await component.initialize()
                else:
                    component.initialize()
            
            component_info.state = SystemState.RUNNING
            logger.info(f"Component {component_name} started successfully")
            
        except Exception as e:
            component_info.state = SystemState.ERROR
            logger.error(f"Failed to start component {component_name}: {e}")
            raise
    
    async def stop_system(self) -> None:
        """Gracefully stop the entire weather system."""
        
        logger.info("Stopping weather system...")
        self.state = SystemState.MAINTENANCE
        
        try:
            # Cancel health monitoring
            if self.health_check_task:
                self.health_check_task.cancel()
                try:
                    await self.health_check_task
                except asyncio.CancelledError:
                    pass
            
            # Cancel background tasks
            for task in self.background_tasks:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            
            # Stop components in reverse order
            for component_name in self.shutdown_order:
                await self._stop_component(component_name)
            
            self.state = SystemState.STOPPED
            logger.info("Weather system stopped successfully")
            await self._emit_event("system_stopped", {})
            
        except Exception as e:
            self.state = SystemState.ERROR
            logger.error(f"Error during system shutdown: {e}")
            raise
    
    async def _stop_component(self, component_name: str) -> None:
        """Stop a specific component."""
        
        if component_name not in self.components:
            return
        
        component_info = self.components[component_name]
        logger.info(f"Stopping component: {component_name}")
        
        try:
            component = component_info.instance
            if hasattr(component, 'stop'):
                if asyncio.iscoroutinefunction(component.stop):
                    await component.stop()
                else:
                    component.stop()
            elif hasattr(component, 'cleanup'):
                if asyncio.iscoroutinefunction(component.cleanup):
                    await component.cleanup()
                else:
                    component.cleanup()
            
            component_info.state = SystemState.STOPPED
            logger.info(f"Component {component_name} stopped successfully")
            
        except Exception as e:
            component_info.state = SystemState.ERROR
            logger.error(f"Failed to stop component {component_name}: {e}")
    
    async def _health_monitor_loop(self) -> None:
        """Background health monitoring loop."""
        
        while self.state in [SystemState.RUNNING, SystemState.DEGRADED]:
            try:
                await self._perform_health_checks()
                await asyncio.sleep(self.config.health_check_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Health monitoring error: {e}")
                await asyncio.sleep(5)  # Brief pause before retry
    
    async def _perform_health_checks(self) -> None:
        """Perform health checks on all components."""
        
        overall_health = 1.0
        degraded_components = []
        failed_components = []
        
        for component_name, component_info in self.components.items():
            try:
                health_score = await self._check_component_health(component_name)
                component_info.health_score = health_score
                component_info.last_health_check = datetime.now()
                
                if health_score < 0.5:
                    failed_components.append(component_name)
                    component_info.state = SystemState.ERROR
                elif health_score < 0.8:
                    degraded_components.append(component_name)
                    component_info.state = SystemState.DEGRADED
                else:
                    component_info.state = SystemState.RUNNING
                
                overall_health = min(overall_health, health_score)
                
            except Exception as e:
                logger.error(f"Health check failed for {component_name}: {e}")
                component_info.health_score = 0.0
                component_info.state = SystemState.ERROR
                failed_components.append(component_name)
                overall_health = 0.0
        
        # Update system state based on component health
        if failed_components:
            if self.config.enable_auto_recovery:
                await self._attempt_recovery(failed_components)
            if overall_health < 0.5:
                self.state = SystemState.ERROR
            else:
                self.state = SystemState.DEGRADED
        elif degraded_components:
            self.state = SystemState.DEGRADED
        else:
            self.state = SystemState.RUNNING
        
        # Store metrics
        self.system_metrics.update({
            'overall_health': overall_health,
            'degraded_components': degraded_components,
            'failed_components': failed_components,
            'last_health_check': datetime.now()
        })
    
    async def _check_component_health(self, component_name: str) -> float:
        """Check health of a specific component."""
        
        component_info = self.components[component_name]
        component = component_info.instance
        
        # Check if component has health check method
        if hasattr(component, 'health_check'):
            try:
                if asyncio.iscoroutinefunction(component.health_check):
                    result = await component.health_check()
                else:
                    result = component.health_check()
                
                # Handle different return types
                if isinstance(result, bool):
                    return 1.0 if result else 0.0
                elif isinstance(result, (int, float)):
                    return max(0.0, min(1.0, float(result)))
                elif isinstance(result, dict):
                    return result.get('score', 1.0)
                else:
                    return 1.0
                    
            except Exception as e:
                logger.error(f"Health check method failed for {component_name}: {e}")
                return 0.0
        
        # Default health check - just verify component exists and is callable
        return 1.0 if component else 0.0
    
    async def _attempt_recovery(self, failed_components: List[str]) -> None:
        """Attempt to recover failed components."""
        
        for component_name in failed_components:
            component_info = self.components[component_name]
            
            if component_info.restart_count >= self.config.max_restart_attempts:
                logger.error(f"Component {component_name} exceeded max restart attempts")
                continue
            
            logger.info(f"Attempting to recover component: {component_name}")
            
            try:
                # Stop component first
                await self._stop_component(component_name)
                
                # Wait before restart
                await asyncio.sleep(self.config.restart_delay)
                
                # Restart component
                await self._start_component(component_name)
                
                component_info.restart_count += 1
                logger.info(f"Component {component_name} recovered successfully")
                
            except Exception as e:
                logger.error(f"Failed to recover component {component_name}: {e}")
                component_info.restart_count += 1
    
    async def _start_background_tasks(self) -> None:
        """Start background system tasks."""
        
        # System metrics collection task
        metrics_task = asyncio.create_task(self._metrics_collection_loop())
        self.background_tasks.append(metrics_task)
        
        # Component coordination task
        coordination_task = asyncio.create_task(self._coordination_loop())
        self.background_tasks.append(coordination_task)
        
        logger.info("Background tasks started")
    
    async def _metrics_collection_loop(self) -> None:
        """Background metrics collection."""
        
        while self.state == SystemState.RUNNING:
            try:
                await self._collect_system_metrics()
                await asyncio.sleep(60)  # Collect metrics every minute
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Metrics collection error: {e}")
                await asyncio.sleep(30)
    
    async def _collect_system_metrics(self) -> None:
        """Collect comprehensive system metrics."""
        
        metrics = {
            'timestamp': datetime.now(),
            'system_state': self.state.value,
            'uptime': (datetime.now() - self.startup_start_time).total_seconds() if self.startup_start_time else 0,
            'component_count': len(self.components),
            'component_health': {name: info.health_score for name, info in self.components.items()},
            'memory_usage': self._get_memory_usage(),
            'active_tasks': len(self.background_tasks)
        }
        
        self.system_metrics.update(metrics)
    
    def _get_memory_usage(self) -> Dict[str, Any]:
        """Get system memory usage information."""
        try:
            import psutil
            process = psutil.Process()
            return {
                'rss': process.memory_info().rss,
                'vms': process.memory_info().vms,
                'percent': process.memory_percent()
            }
        except ImportError:
            return {'rss': 0, 'vms': 0, 'percent': 0.0}
    
    async def _coordination_loop(self) -> None:
        """Background component coordination."""
        
        while self.state == SystemState.RUNNING:
            try:
                await self._coordinate_components()
                await asyncio.sleep(30)  # Coordinate every 30 seconds
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Component coordination error: {e}")
                await asyncio.sleep(30)
    
    async def _coordinate_components(self) -> None:
        """Coordinate between system components."""
        
        # Check for component communication needs
        for component_name, component_info in self.components.items():
            component = component_info.instance
            
            # Check if component needs coordination
            if hasattr(component, 'needs_coordination'):
                try:
                    if asyncio.iscoroutinefunction(component.needs_coordination):
                        needs_coord = await component.needs_coordination()
                    else:
                        needs_coord = component.needs_coordination()
                    
                    if needs_coord:
                        await self._handle_coordination_request(component_name, needs_coord)
                        
                except Exception as e:
                    logger.error(f"Coordination check failed for {component_name}: {e}")
    
    async def _handle_coordination_request(self, component_name: str, request: Any) -> None:
        """Handle a coordination request from a component."""
        
        logger.info(f"Handling coordination request from {component_name}: {request}")
        
        # This would be expanded based on specific coordination needs
        # For now, just log the request
        await self._emit_event("coordination_request", {
            "component": component_name,
            "request": str(request)
        })
    
    def add_event_handler(self, event_type: str, handler: Callable) -> None:
        """Add an event handler."""
        if event_type not in self.event_handlers:
            self.event_handlers[event_type] = []
        self.event_handlers[event_type].append(handler)
    
    async def _emit_event(self, event_type: str, data: Dict[str, Any]) -> None:
        """Emit an event to all registered handlers."""
        
        if event_type in self.event_handlers:
            for handler in self.event_handlers[event_type]:
                try:
                    if asyncio.iscoroutinefunction(handler):
                        await handler(event_type, data)
                    else:
                        handler(event_type, data)
                except Exception as e:
                    logger.error(f"Event handler failed for {event_type}: {e}")
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive system status."""
        
        return {
            'state': self.state.value,
            'uptime': (datetime.now() - self.startup_start_time).total_seconds() if self.startup_start_time else 0,
            'components': {
                name: {
                    'type': info.component_type.value,
                    'state': info.state.value,
                    'health_score': info.health_score,
                    'restart_count': info.restart_count,
                    'last_health_check': info.last_health_check.isoformat() if info.last_health_check else None
                }
                for name, info in self.components.items()
            },
            'metrics': self.system_metrics,
            'background_tasks': len(self.background_tasks)
        }
    
    async def execute_system_command(self, command: str, parameters: Dict[str, Any] = None) -> Any:
        """Execute a system-level command."""
        
        parameters = parameters or {}
        
        if command == "restart_component":
            component_name = parameters.get("component")
            if component_name and component_name in self.components:
                await self._stop_component(component_name)
                await asyncio.sleep(2)
                await self._start_component(component_name)
                return {"status": "success", "message": f"Component {component_name} restarted"}
            else:
                return {"status": "error", "message": "Component not found"}
        
        elif command == "set_maintenance_mode":
            self.state = SystemState.MAINTENANCE
            await self._emit_event("maintenance_mode_enabled", {})
            return {"status": "success", "message": "System set to maintenance mode"}
        
        elif command == "clear_maintenance_mode":
            self.state = SystemState.RUNNING
            await self._emit_event("maintenance_mode_disabled", {})
            return {"status": "success", "message": "System returned to normal operation"}
        
        else:
            return {"status": "error", "message": f"Unknown command: {command}"}

async def main():
    """Main demonstration function."""
    
    print("🎭 System Orchestrator - Step 9 Component Demonstration")
    print("=" * 65)
    
    try:
        # Create mock components to demonstrate orchestration
        class MockDataIngestion:
            def __init__(self):
                self.running = False
            
            async def start(self):
                await asyncio.sleep(0.1)  # Simulate startup
                self.running = True
                print("  📥 Data ingestion component started")
            
            async def stop(self):
                self.running = False
                print("  📥 Data ingestion component stopped")
            
            def health_check(self):
                return 1.0 if self.running else 0.0
        
        class MockAnalytics:
            def __init__(self):
                self.running = False
            
            async def start(self):
                await asyncio.sleep(0.2)  # Simulate startup
                self.running = True
                print("  📊 Analytics component started")
            
            async def stop(self):
                self.running = False
                print("  📊 Analytics component stopped")
            
            def health_check(self):
                return 0.9 if self.running else 0.0
        
        class MockMLModels:
            def __init__(self):
                self.running = False
            
            async def start(self):
                await asyncio.sleep(0.3)  # Simulate startup
                self.running = True
                print("  🤖 ML models component started")
            
            async def stop(self):
                self.running = False
                print("  🤖 ML models component stopped")
            
            def health_check(self):
                return 0.95 if self.running else 0.0
        
        # Initialize orchestrator
        print("Initializing system orchestrator...")
        config = OrchestrationConfig(
            health_check_interval=5,  # Faster for demo
            enable_auto_recovery=True,
            max_restart_attempts=2
        )
        orchestrator = SystemOrchestrator(config)
        print("✓ System orchestrator initialized")
        
        # Register mock components
        print("\nRegistering system components...")
        data_ingestion = MockDataIngestion()
        analytics = MockAnalytics()
        ml_models = MockMLModels()
        
        orchestrator.register_component(
            "data_ingestion", 
            data_ingestion, 
            ComponentType.DATA_INGESTION
        )
        
        orchestrator.register_component(
            "analytics", 
            analytics, 
            ComponentType.ANALYTICS,
            dependencies=["data_ingestion"]  # Analytics depends on data ingestion
        )
        
        orchestrator.register_component(
            "ml_models", 
            ml_models, 
            ComponentType.ML_MODELS,
            dependencies=["data_ingestion", "analytics"]  # ML depends on both
        )
        
        print("✓ Components registered with dependencies")
        
        # Start the system
        print("\n🚀 Starting complete weather system...")
        await orchestrator.start_system()
        
        # Let the system run for a few seconds
        print("\n📊 System running - performing health checks...")
        await asyncio.sleep(8)
        
        # Get system status
        status = orchestrator.get_system_status()
        print(f"\n📈 System Status:")
        print(f"  • State: {status['state']}")
        print(f"  • Uptime: {status['uptime']:.1f} seconds")
        print(f"  • Components: {len(status['components'])}")
        
        for comp_name, comp_info in status['components'].items():
            health = comp_info['health_score']
            state = comp_info['state']
            print(f"    - {comp_name}: {state} (health: {health:.1f})")
        
        # Test system command
        print("\n🔧 Testing system command (restart component)...")
        result = await orchestrator.execute_system_command("restart_component", {"component": "analytics"})
        print(f"Command result: {result['message']}")
        
        await asyncio.sleep(2)
        
        # Stop the system
        print("\n🛑 Stopping weather system...")
        await orchestrator.stop_system()
        
        print("\n✅ Step 9: System Integration & Orchestration - Component Demo Complete!")
        print("\nOrchestrator Features Demonstrated:")
        print("  ✓ Component registration with dependencies")
        print("  ✓ Automatic startup order calculation")
        print("  ✓ Health monitoring and status tracking")
        print("  ✓ Graceful component startup/shutdown")
        print("  ✓ System command execution")
        print("  ✓ Background task management")
        print("  ✓ Event-driven architecture")
        
        return status
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise

if __name__ == "__main__":
    asyncio.run(main())
