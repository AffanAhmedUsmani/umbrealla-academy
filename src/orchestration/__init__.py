"""
Step 9: System Integration & Orchestration
==========================================

This module provides comprehensive system orchestration, bringing together:
- Core weather data processing
- Real-time streaming and messaging
- ML model training and inference
- Advanced analytics and reporting
- Monitoring and alerting
- Production deployment coordination

Key Components:
- SystemOrchestrator: Main coordination engine
- WorkflowEngine: Task and pipeline management
- ServiceRegistry: Component discovery and health checking
- ConfigManager: Centralized configuration management
- EventBroker: Inter-component communication
- HealthMonitor: System-wide health monitoring
"""

__version__ = "3.0.0"
__author__ = "Weather System Team"

# Main orchestration components
from .system_orchestrator import SystemOrchestrator, OrchestrationConfig
from .workflow_engine import WorkflowEngine, WorkflowDefinition, TaskDefinition
from .service_registry import ServiceRegistry, ServiceInfo, HealthStatus
from .config_manager import ConfigManager, ConfigScope
from .event_broker import EventBroker, Event, EventType
from .health_monitor import HealthMonitor, HealthCheck, ComponentHealth

__all__ = [
    'SystemOrchestrator',
    'OrchestrationConfig', 
    'WorkflowEngine',
    'WorkflowDefinition',
    'TaskDefinition',
    'ServiceRegistry',
    'ServiceInfo',
    'HealthStatus',
    'ConfigManager',
    'ConfigScope',
    'EventBroker',
    'Event',
    'EventType',
    'HealthMonitor',
    'HealthCheck',
    'ComponentHealth'
]
