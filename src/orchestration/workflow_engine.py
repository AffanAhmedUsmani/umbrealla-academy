"""
Workflow Engine - Step 9 Component
==================================

Workflow engine for orchestrating complex multi-step weather data processing pipelines.
Supports task dependencies, parallel execution, and error recovery.
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Callable, Awaitable, Union
from dataclasses import dataclass, field
from enum import Enum
import json
import uuid

logger = logging.getLogger(__name__)

class TaskStatus(Enum):
    """Status of workflow tasks."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"

class WorkflowStatus(Enum):
    """Status of entire workflows."""
    CREATED = "created"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    PAUSED = "paused"

@dataclass
class TaskDefinition:
    """Definition of a workflow task."""
    id: str
    name: str
    function: Callable[..., Awaitable[Any]]
    dependencies: List[str] = field(default_factory=list)
    parameters: Dict[str, Any] = field(default_factory=dict)
    timeout: Optional[int] = None
    retry_count: int = 0
    retry_delay: int = 5
    allow_failure: bool = False

@dataclass
class TaskResult:
    """Result of a task execution."""
    task_id: str
    status: TaskStatus
    result: Any = None
    error: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    duration: float = 0.0
    retry_attempts: int = 0

@dataclass
class WorkflowDefinition:
    """Definition of a complete workflow."""
    id: str
    name: str
    description: str
    tasks: List[TaskDefinition]
    parameters: Dict[str, Any] = field(default_factory=dict)
    timeout: Optional[int] = None
    max_concurrent_tasks: int = 5

class WorkflowEngine:
    """Engine for executing workflows with task dependencies."""
    
    def __init__(self):
        """Initialize the workflow engine."""
        self.workflows: Dict[str, WorkflowDefinition] = {}
        self.task_results: Dict[str, Dict[str, TaskResult]] = {}
        self.workflow_status: Dict[str, WorkflowStatus] = {}
        self.running_workflows: Dict[str, asyncio.Task] = {}
        
        logger.info("WorkflowEngine initialized")
    
    def register_workflow(self, workflow: WorkflowDefinition) -> None:
        """Register a workflow definition."""
        self.workflows[workflow.id] = workflow
        self.workflow_status[workflow.id] = WorkflowStatus.CREATED
        logger.info(f"Registered workflow: {workflow.name}")
    
    async def execute_workflow(self, workflow_id: str, parameters: Optional[Dict[str, Any]] = None) -> Dict[str, TaskResult]:
        """Execute a workflow with its tasks."""
        
        if workflow_id not in self.workflows:
            raise ValueError(f"Workflow {workflow_id} not found")
        
        workflow = self.workflows[workflow_id]
        workflow_params = {**workflow.parameters, **(parameters or {})}
        
        logger.info(f"Starting workflow execution: {workflow.name}")
        self.workflow_status[workflow_id] = WorkflowStatus.RUNNING
        
        # Initialize task results
        self.task_results[workflow_id] = {}
        for task in workflow.tasks:
            self.task_results[workflow_id][task.id] = TaskResult(
                task_id=task.id,
                status=TaskStatus.PENDING
            )
        
        try:
            # Execute tasks with dependency management
            await self._execute_tasks_with_dependencies(workflow, workflow_params)
            
            # Check final workflow status
            all_results = self.task_results[workflow_id]
            failed_tasks = [t for t in all_results.values() if t.status == TaskStatus.FAILED]
            
            if failed_tasks:
                self.workflow_status[workflow_id] = WorkflowStatus.FAILED
                logger.error(f"Workflow {workflow.name} failed with {len(failed_tasks)} failed tasks")
            else:
                self.workflow_status[workflow_id] = WorkflowStatus.COMPLETED
                logger.info(f"Workflow {workflow.name} completed successfully")
            
            return self.task_results[workflow_id]
            
        except Exception as e:
            self.workflow_status[workflow_id] = WorkflowStatus.FAILED
            logger.error(f"Workflow {workflow.name} execution failed: {e}")
            raise
    
    async def _execute_tasks_with_dependencies(self, workflow: WorkflowDefinition, parameters: Dict[str, Any]) -> None:
        """Execute tasks respecting dependencies and concurrency limits."""
        
        tasks_by_id = {task.id: task for task in workflow.tasks}
        pending_tasks = set(task.id for task in workflow.tasks)
        running_tasks: Dict[str, asyncio.Task] = {}
        
        while pending_tasks or running_tasks:
            # Find ready tasks (dependencies satisfied)
            ready_tasks = []
            for task_id in pending_tasks:
                task_def = tasks_by_id[task_id]
                dependencies_met = all(
                    self.task_results[workflow.id][dep_id].status == TaskStatus.COMPLETED
                    for dep_id in task_def.dependencies
                    if dep_id in self.task_results[workflow.id]
                )
                if dependencies_met:
                    ready_tasks.append(task_id)
            
            # Start new tasks (respecting concurrency limit)
            for task_id in ready_tasks[:workflow.max_concurrent_tasks - len(running_tasks)]:
                if len(running_tasks) < workflow.max_concurrent_tasks:
                    task_def = tasks_by_id[task_id]
                    
                    # Start task execution
                    task_coro = self._execute_single_task(workflow.id, task_def, parameters)
                    running_tasks[task_id] = asyncio.create_task(task_coro)
                    pending_tasks.remove(task_id)
                    
                    logger.info(f"Started task: {task_def.name}")
            
            # Wait for at least one task to complete
            if running_tasks:
                done, pending = await asyncio.wait(
                    running_tasks.values(),
                    return_when=asyncio.FIRST_COMPLETED
                )
                
                # Process completed tasks
                for task in done:
                    # Find which task ID this corresponds to
                    completed_task_id = None
                    for tid, task_obj in running_tasks.items():
                        if task_obj == task:
                            completed_task_id = tid
                            break
                    
                    if completed_task_id:
                        del running_tasks[completed_task_id]
                        
                        # Check if task failed and should stop workflow
                        result = self.task_results[workflow.id][completed_task_id]
                        if result.status == TaskStatus.FAILED and not tasks_by_id[completed_task_id].allow_failure:
                            # Cancel remaining tasks
                            for remaining_task in running_tasks.values():
                                remaining_task.cancel()
                            return
            
            await asyncio.sleep(0.1)  # Brief pause to prevent busy waiting
    
    async def _execute_single_task(self, workflow_id: str, task_def: TaskDefinition, workflow_params: Dict[str, Any]) -> None:
        """Execute a single task with retry logic."""
        
        task_result = self.task_results[workflow_id][task_def.id]
        task_result.status = TaskStatus.RUNNING
        task_result.start_time = datetime.now()
        
        for attempt in range(task_def.retry_count + 1):
            try:
                task_result.retry_attempts = attempt
                
                # Prepare task parameters
                task_params = {**workflow_params, **task_def.parameters}
                
                # Add results from dependency tasks
                for dep_id in task_def.dependencies:
                    if dep_id in self.task_results[workflow_id]:
                        dep_result = self.task_results[workflow_id][dep_id]
                        if dep_result.result is not None:
                            task_params[f"{dep_id}_result"] = dep_result.result
                
                # Execute task with timeout
                if task_def.timeout:
                    result = await asyncio.wait_for(
                        task_def.function(**task_params),
                        timeout=task_def.timeout
                    )
                else:
                    result = await task_def.function(**task_params)
                
                # Task succeeded
                task_result.status = TaskStatus.COMPLETED
                task_result.result = result
                task_result.end_time = datetime.now()
                task_result.duration = (task_result.end_time - task_result.start_time).total_seconds()
                
                logger.info(f"Task {task_def.name} completed successfully (attempt {attempt + 1})")
                return
                
            except asyncio.TimeoutError:
                error_msg = f"Task {task_def.name} timed out after {task_def.timeout} seconds"
                logger.error(error_msg)
                task_result.error = error_msg
                
            except Exception as e:
                error_msg = f"Task {task_def.name} failed: {str(e)}"
                logger.error(error_msg)
                task_result.error = error_msg
            
            # Retry logic
            if attempt < task_def.retry_count:
                logger.info(f"Retrying task {task_def.name} in {task_def.retry_delay} seconds (attempt {attempt + 2})")
                await asyncio.sleep(task_def.retry_delay)
        
        # All attempts failed
        task_result.status = TaskStatus.FAILED
        task_result.end_time = datetime.now()
        task_result.duration = (task_result.end_time - task_result.start_time).total_seconds()
        logger.error(f"Task {task_def.name} failed after {task_def.retry_count + 1} attempts")
    
    def get_workflow_status(self, workflow_id: str) -> Dict[str, Any]:
        """Get detailed status of a workflow."""
        
        if workflow_id not in self.workflows:
            raise ValueError(f"Workflow {workflow_id} not found")
        
        workflow = self.workflows[workflow_id]
        status = self.workflow_status[workflow_id]
        results = self.task_results.get(workflow_id, {})
        
        task_summary = {}
        for task_id, result in results.items():
            task_summary[task_id] = {
                'status': result.status.value,
                'duration': result.duration,
                'retry_attempts': result.retry_attempts,
                'error': result.error
            }
        
        return {
            'workflow_id': workflow_id,
            'name': workflow.name,
            'status': status.value,
            'total_tasks': len(workflow.tasks),
            'completed_tasks': len([r for r in results.values() if r.status == TaskStatus.COMPLETED]),
            'failed_tasks': len([r for r in results.values() if r.status == TaskStatus.FAILED]),
            'task_details': task_summary
        }
    
    async def cancel_workflow(self, workflow_id: str) -> None:
        """Cancel a running workflow."""
        
        if workflow_id in self.running_workflows:
            self.running_workflows[workflow_id].cancel()
            self.workflow_status[workflow_id] = WorkflowStatus.CANCELLED
            logger.info(f"Cancelled workflow: {workflow_id}")

async def main():
    """Demonstration of the workflow engine."""
    
    print("🔄 Workflow Engine - Step 9 Component Demonstration")
    print("=" * 60)
    
    try:
        # Initialize workflow engine
        print("Initializing workflow engine...")
        engine = WorkflowEngine()
        print("✓ Workflow engine initialized")
        
        # Define sample tasks
        async def data_ingestion_task(**params):
            """Simulate data ingestion."""
            await asyncio.sleep(0.5)  # Simulate work
            return {"records_ingested": 1000, "source": "weather_api"}
        
        async def data_validation_task(**params):
            """Simulate data validation."""
            await asyncio.sleep(0.3)
            ingestion_result = params.get("data_ingestion_result", {})
            records = ingestion_result.get("records_ingested", 0)
            return {"records_validated": records, "validation_errors": 5}
        
        async def analytics_task(**params):
            """Simulate analytics processing."""
            await asyncio.sleep(0.4)
            validation_result = params.get("data_validation_result", {})
            records = validation_result.get("records_validated", 0)
            return {"analytics_computed": True, "insights_generated": 25}
        
        async def ml_training_task(**params):
            """Simulate ML model training."""
            await asyncio.sleep(0.6)
            analytics_result = params.get("analytics_result", {})
            return {"model_trained": True, "accuracy": 0.95}
        
        async def reporting_task(**params):
            """Simulate report generation."""
            await asyncio.sleep(0.2)
            ml_result = params.get("ml_training_result", {})
            analytics_result = params.get("analytics_result", {})
            return {"report_generated": True, "insights": 25, "model_accuracy": 0.95}
        
        # Create workflow definition
        print("\nCreating weather data processing workflow...")
        
        tasks = [
            TaskDefinition(
                id="data_ingestion",
                name="Data Ingestion",
                function=data_ingestion_task,
                retry_count=2
            ),
            TaskDefinition(
                id="data_validation", 
                name="Data Validation",
                function=data_validation_task,
                dependencies=["data_ingestion"],
                retry_count=1
            ),
            TaskDefinition(
                id="analytics",
                name="Analytics Processing", 
                function=analytics_task,
                dependencies=["data_validation"],
                timeout=10
            ),
            TaskDefinition(
                id="ml_training",
                name="ML Model Training",
                function=ml_training_task,
                dependencies=["data_validation"],
                timeout=15
            ),
            TaskDefinition(
                id="reporting",
                name="Report Generation",
                function=reporting_task,
                dependencies=["analytics", "ml_training"]
            )
        ]
        
        workflow = WorkflowDefinition(
            id="weather_pipeline",
            name="Weather Data Processing Pipeline",
            description="Complete weather data processing from ingestion to reporting",
            tasks=tasks,
            max_concurrent_tasks=3
        )
        
        # Register workflow
        engine.register_workflow(workflow)
        print("✓ Workflow registered with 5 tasks")
        
        # Execute workflow
        print("\n🚀 Executing weather data processing workflow...")
        print("Task dependencies:")
        print("  data_ingestion → data_validation → [analytics, ml_training] → reporting")
        
        results = await engine.execute_workflow("weather_pipeline")
        
        # Display results
        status = engine.get_workflow_status("weather_pipeline")
        print(f"\n📊 Workflow Execution Results:")
        print(f"  • Status: {status['status']}")
        print(f"  • Total tasks: {status['total_tasks']}")
        print(f"  • Completed: {status['completed_tasks']}")
        print(f"  • Failed: {status['failed_tasks']}")
        
        print(f"\n📋 Task Details:")
        for task_id, details in status['task_details'].items():
            duration = details['duration']
            status_icon = "✓" if details['status'] == 'completed' else "❌"
            print(f"  {status_icon} {task_id}: {details['status']} ({duration:.2f}s)")
            if details['error']:
                print(f"    Error: {details['error']}")
        
        print("\n📄 Task Results:")
        for task_id, result in results.items():
            if result.result:
                print(f"  • {task_id}: {result.result}")
        
        print("\n✅ Step 9: Workflow Engine - Component Demo Complete!")
        print("\nWorkflow Engine Features Demonstrated:")
        print("  ✓ Task dependency management")
        print("  ✓ Parallel task execution")
        print("  ✓ Retry logic with configurable attempts")
        print("  ✓ Timeout handling")
        print("  ✓ Workflow status tracking")
        print("  ✓ Result passing between tasks")
        print("  ✓ Error handling and reporting")
        
        return status
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise

if __name__ == "__main__":
    asyncio.run(main())
