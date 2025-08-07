"""
Message Queue System for Real-time Processing
Implements Redis-based pub/sub and task queues for scalable processing.
"""

import asyncio
import json
import logging
import pickle
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Callable, Union
from dataclasses import dataclass, asdict
import uuid
from enum import Enum

# Redis imports with fallback
try:
    import redis.asyncio as redis
    import redis.exceptions
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    print("Warning: Redis not available, using in-memory queues")

logger = logging.getLogger(__name__)

class MessagePriority(Enum):
    """Message priority levels."""
    LOW = 1
    NORMAL = 2
    HIGH = 3
    CRITICAL = 4

@dataclass
class QueueMessage:
    """Message for queue processing."""
    
    id: str
    topic: str
    payload: Dict[str, Any]
    priority: MessagePriority = MessagePriority.NORMAL
    timestamp: datetime = None
    retry_count: int = 0
    max_retries: int = 3
    delay_seconds: float = 0
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()
        if self.metadata is None:
            self.metadata = {}
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'id': self.id,
            'topic': self.topic,
            'payload': self.payload,
            'priority': self.priority.value,
            'timestamp': self.timestamp.isoformat(),
            'retry_count': self.retry_count,
            'max_retries': self.max_retries,
            'delay_seconds': self.delay_seconds,
            'metadata': self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'QueueMessage':
        """Create from dictionary."""
        return cls(
            id=data['id'],
            topic=data['topic'],
            payload=data['payload'],
            priority=MessagePriority(data['priority']),
            timestamp=datetime.fromisoformat(data['timestamp']),
            retry_count=data.get('retry_count', 0),
            max_retries=data.get('max_retries', 3),
            delay_seconds=data.get('delay_seconds', 0),
            metadata=data.get('metadata', {})
        )

class InMemoryQueue:
    """In-memory queue implementation as fallback."""
    
    def __init__(self, maxsize: int = 10000):
        self.maxsize = maxsize
        self.queue = asyncio.Queue(maxsize)
        self.dlq = asyncio.Queue()  # Dead letter queue
        self.subscribers = {}
        
    async def put(self, message: QueueMessage) -> bool:
        """Put message in queue."""
        try:
            self.queue.put_nowait(message)
            return True
        except asyncio.QueueFull:
            logger.warning("Queue full, dropping message")
            return False
    
    async def get(self, timeout: Optional[float] = None) -> Optional[QueueMessage]:
        """Get message from queue."""
        try:
            return await asyncio.wait_for(self.queue.get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None
    
    async def publish(self, topic: str, message: QueueMessage) -> None:
        """Publish message to subscribers."""
        if topic in self.subscribers:
            for callback in self.subscribers[topic]:
                try:
                    if asyncio.iscoroutinefunction(callback):
                        await callback(message)
                    else:
                        callback(message)
                except Exception as e:
                    logger.error(f"Error in subscriber callback: {e}")
    
    async def subscribe(self, topic: str, callback: Callable) -> None:
        """Subscribe to topic."""
        if topic not in self.subscribers:
            self.subscribers[topic] = []
        self.subscribers[topic].append(callback)
    
    def qsize(self) -> int:
        """Get queue size."""
        return self.queue.qsize()

class RedisQueueManager:
    """Redis-based queue manager."""
    
    def __init__(self, redis_url: str = "redis://localhost:6379", db: int = 0):
        self.redis_url = redis_url
        self.db = db
        self.redis_client = None
        self.pubsub = None
        self.connected = False
        
        # Queue names
        self.task_queue = "weather:tasks"
        self.high_priority_queue = "weather:tasks:high"
        self.low_priority_queue = "weather:tasks:low"
        self.dlq = "weather:tasks:dlq"
        
        # Pub/sub channels
        self.channels = {
            'data_updates': 'weather:data',
            'alerts': 'weather:alerts',
            'system_events': 'weather:system'
        }
        
        logger.info(f"RedisQueueManager initialized for {redis_url}")
    
    async def connect(self) -> bool:
        """Connect to Redis."""
        try:
            self.redis_client = redis.from_url(
                self.redis_url,
                db=self.db,
                decode_responses=False  # We'll handle encoding manually
            )
            
            # Test connection
            await self.redis_client.ping()
            self.connected = True
            
            logger.info("Connected to Redis successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to connect to Redis: {e}")
            self.connected = False
            return False
    
    async def disconnect(self) -> None:
        """Disconnect from Redis."""
        if self.pubsub:
            await self.pubsub.close()
        
        if self.redis_client:
            await self.redis_client.close()
        
        self.connected = False
        logger.info("Disconnected from Redis")
    
    async def put_task(self, message: QueueMessage) -> bool:
        """Put task in appropriate queue based on priority."""
        if not self.connected:
            return False
        
        try:
            # Serialize message
            serialized = json.dumps(message.to_dict())
            
            # Choose queue based on priority
            if message.priority == MessagePriority.CRITICAL or message.priority == MessagePriority.HIGH:
                queue_name = self.high_priority_queue
            elif message.priority == MessagePriority.LOW:
                queue_name = self.low_priority_queue
            else:
                queue_name = self.task_queue
            
            # Add to queue
            await self.redis_client.lpush(queue_name, serialized)
            
            logger.debug(f"Task {message.id} added to {queue_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to put task: {e}")
            return False
    
    async def get_task(self, timeout: int = 10) -> Optional[QueueMessage]:
        """Get task from queue (blocking)."""
        if not self.connected:
            return None
        
        try:
            # Try high priority first, then normal, then low
            queues = [self.high_priority_queue, self.task_queue, self.low_priority_queue]
            
            result = await self.redis_client.brpop(queues, timeout=timeout)
            
            if result:
                queue_name, serialized = result
                data = json.loads(serialized)
                message = QueueMessage.from_dict(data)
                
                logger.debug(f"Got task {message.id} from {queue_name.decode()}")
                return message
            
            return None
            
        except Exception as e:
            logger.error(f"Failed to get task: {e}")
            return None
    
    async def publish(self, channel: str, message: QueueMessage) -> bool:
        """Publish message to channel."""
        if not self.connected:
            return False
        
        try:
            serialized = json.dumps(message.to_dict())
            await self.redis_client.publish(channel, serialized)
            
            logger.debug(f"Published message to {channel}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to publish message: {e}")
            return False
    
    async def subscribe(self, channels: List[str], callback: Callable) -> None:
        """Subscribe to channels."""
        if not self.connected:
            return
        
        try:
            self.pubsub = self.redis_client.pubsub()
            await self.pubsub.subscribe(*channels)
            
            logger.info(f"Subscribed to channels: {channels}")
            
            # Listen for messages
            async for message in self.pubsub.listen():
                if message['type'] == 'message':
                    try:
                        data = json.loads(message['data'])
                        queue_message = QueueMessage.from_dict(data)
                        
                        if asyncio.iscoroutinefunction(callback):
                            await callback(queue_message)
                        else:
                            callback(queue_message)
                            
                    except Exception as e:
                        logger.error(f"Error processing subscribed message: {e}")
        
        except Exception as e:
            logger.error(f"Failed to subscribe: {e}")
    
    async def get_queue_stats(self) -> Dict[str, int]:
        """Get queue statistics."""
        if not self.connected:
            return {}
        
        try:
            stats = {}
            
            for queue_name in [self.task_queue, self.high_priority_queue, self.low_priority_queue, self.dlq]:
                length = await self.redis_client.llen(queue_name)
                stats[queue_name] = length
            
            return stats
            
        except Exception as e:
            logger.error(f"Failed to get queue stats: {e}")
            return {}

class TaskProcessor:
    """Processes tasks from the queue."""
    
    def __init__(self, queue_manager: Union[RedisQueueManager, InMemoryQueue], worker_id: str = None):
        self.queue_manager = queue_manager
        self.worker_id = worker_id or f"worker_{uuid.uuid4().hex[:8]}"
        self.running = False
        self.processors: Dict[str, Callable] = {}
        self.processed_count = 0
        self.error_count = 0
        
        logger.info(f"TaskProcessor {self.worker_id} initialized")
    
    def register_processor(self, topic: str, processor: Callable) -> None:
        """Register a processor for a specific topic."""
        self.processors[topic] = processor
        logger.info(f"Registered processor for topic: {topic}")
    
    async def start(self) -> None:
        """Start processing tasks."""
        self.running = True
        logger.info(f"TaskProcessor {self.worker_id} started")
        
        while self.running:
            try:
                # Get task from queue
                if isinstance(self.queue_manager, RedisQueueManager):
                    message = await self.queue_manager.get_task(timeout=5)
                else:
                    message = await self.queue_manager.get(timeout=5.0)
                
                if message is None:
                    continue
                
                # Process message
                await self._process_message(message)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in task processing loop: {e}")
                self.error_count += 1
                await asyncio.sleep(1)  # Brief pause on error
        
        logger.info(f"TaskProcessor {self.worker_id} stopped")
    
    async def stop(self) -> None:
        """Stop processing tasks."""
        self.running = False
    
    async def _process_message(self, message: QueueMessage) -> None:
        """Process a single message."""
        
        start_time = time.time()
        
        try:
            # Check if we have a processor for this topic
            if message.topic not in self.processors:
                logger.warning(f"No processor for topic: {message.topic}")
                return
            
            processor = self.processors[message.topic]
            
            # Process message
            if asyncio.iscoroutinefunction(processor):
                result = await processor(message)
            else:
                result = processor(message)
            
            # Log success
            processing_time = time.time() - start_time
            self.processed_count += 1
            
            logger.debug(
                f"Processed message {message.id} in {processing_time:.3f}s "
                f"(topic: {message.topic})"
            )
            
        except Exception as e:
            # Handle processing error
            logger.error(f"Error processing message {message.id}: {e}")
            self.error_count += 1
            
            # Retry logic
            if message.retry_count < message.max_retries:
                message.retry_count += 1
                message.delay_seconds = min(message.delay_seconds * 2 + 1, 60)  # Exponential backoff
                
                # Re-queue for retry
                await asyncio.sleep(message.delay_seconds)
                
                if isinstance(self.queue_manager, RedisQueueManager):
                    await self.queue_manager.put_task(message)
                else:
                    await self.queue_manager.put(message)
                
                logger.info(f"Requeued message {message.id} for retry {message.retry_count}")
            else:
                # Send to dead letter queue
                logger.error(f"Message {message.id} exceeded max retries, sending to DLQ")
                # In a real implementation, you'd send to DLQ here
    
    def get_stats(self) -> Dict[str, Any]:
        """Get processor statistics."""
        return {
            'worker_id': self.worker_id,
            'running': self.running,
            'processed_count': self.processed_count,
            'error_count': self.error_count,
            'registered_topics': list(self.processors.keys())
        }

class StreamingMessageBroker:
    """Main message broker for streaming system."""
    
    def __init__(self, use_redis: bool = True, redis_url: str = "redis://localhost:6379"):
        self.use_redis = use_redis and REDIS_AVAILABLE
        
        if self.use_redis:
            self.queue_manager = RedisQueueManager(redis_url)
        else:
            self.queue_manager = InMemoryQueue()
        
        self.processors: List[TaskProcessor] = []
        self.connected = False
        
        logger.info(f"StreamingMessageBroker initialized (Redis: {self.use_redis})")
    
    async def start(self) -> bool:
        """Start the message broker."""
        
        if self.use_redis:
            self.connected = await self.queue_manager.connect()
            if not self.connected:
                logger.warning("Failed to connect to Redis, falling back to in-memory")
                self.queue_manager = InMemoryQueue()
                self.use_redis = False
                self.connected = True
        else:
            self.connected = True
        
        logger.info("StreamingMessageBroker started")
        return self.connected
    
    async def stop(self) -> None:
        """Stop the message broker."""
        
        # Stop all processors
        for processor in self.processors:
            await processor.stop()
        
        # Disconnect queue manager
        if self.use_redis:
            await self.queue_manager.disconnect()
        
        self.connected = False
        logger.info("StreamingMessageBroker stopped")
    
    def create_processor(self, worker_id: str = None) -> TaskProcessor:
        """Create a new task processor."""
        
        processor = TaskProcessor(self.queue_manager, worker_id)
        self.processors.append(processor)
        return processor
    
    async def submit_task(self, topic: str, payload: Dict[str, Any], 
                         priority: MessagePriority = MessagePriority.NORMAL) -> str:
        """Submit a task to the queue."""
        
        message = QueueMessage(
            id=str(uuid.uuid4()),
            topic=topic,
            payload=payload,
            priority=priority
        )
        
        if self.use_redis:
            success = await self.queue_manager.put_task(message)
        else:
            success = await self.queue_manager.put(message)
        
        if success:
            logger.debug(f"Submitted task {message.id} to topic {topic}")
            return message.id
        else:
            logger.error(f"Failed to submit task to topic {topic}")
            return None
    
    async def publish_event(self, channel: str, payload: Dict[str, Any]) -> bool:
        """Publish an event to subscribers."""
        
        message = QueueMessage(
            id=str(uuid.uuid4()),
            topic=channel,
            payload=payload
        )
        
        if self.use_redis:
            return await self.queue_manager.publish(channel, message)
        else:
            await self.queue_manager.publish(channel, message)
            return True
    
    async def subscribe_to_events(self, channels: List[str], callback: Callable) -> None:
        """Subscribe to event channels."""
        
        if self.use_redis:
            await self.queue_manager.subscribe(channels, callback)
        else:
            for channel in channels:
                await self.queue_manager.subscribe(channel, callback)
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get broker statistics."""
        
        stats = {
            'connected': self.connected,
            'using_redis': self.use_redis,
            'processors': len(self.processors),
            'processor_stats': [p.get_stats() for p in self.processors]
        }
        
        if self.use_redis:
            queue_stats = await self.queue_manager.get_queue_stats()
            stats['queue_stats'] = queue_stats
        else:
            stats['queue_size'] = self.queue_manager.qsize()
        
        return stats

# Task processors for weather system
async def process_weather_data(message: QueueMessage) -> Any:
    """Process weather data message."""
    
    payload = message.payload
    sensor_id = payload.get('sensor_id')
    data = payload.get('data', {})
    
    logger.info(f"Processing weather data from {sensor_id}: {data}")
    
    # Simulate processing
    await asyncio.sleep(0.1)
    
    # Example processing: calculate derived metrics
    if 'temperature' in data and 'humidity' in data:
        # Heat index calculation (simplified)
        temp_f = data['temperature'] * 9/5 + 32
        humidity = data['humidity']
        heat_index = temp_f + 0.5 * (humidity - 10)
        
        logger.debug(f"Calculated heat index: {heat_index:.1f}°F for sensor {sensor_id}")
    
    return {"status": "processed", "sensor_id": sensor_id}

async def process_alert(message: QueueMessage) -> Any:
    """Process alert message."""
    
    payload = message.payload
    alert_type = payload.get('type')
    severity = payload.get('severity', 'info')
    
    logger.warning(f"Processing {severity} alert: {alert_type}")
    
    # Simulate alert processing (email, SMS, etc.)
    await asyncio.sleep(0.05)
    
    return {"status": "alert_sent", "type": alert_type}

async def process_system_event(message: QueueMessage) -> Any:
    """Process system event message."""
    
    payload = message.payload
    event_type = payload.get('event_type')
    
    logger.info(f"Processing system event: {event_type}")
    
    # Simulate system event handling
    await asyncio.sleep(0.02)
    
    return {"status": "event_processed", "event_type": event_type}

async def demo_message_queue_system(duration: int = 30) -> None:
    """Demonstrate the message queue system."""
    
    print("🗂️  Message Queue System - Step 6 Component")
    print("=" * 60)
    
    # Create broker
    broker = StreamingMessageBroker(use_redis=False)  # Use in-memory for demo
    
    try:
        # Start broker
        await broker.start()
        print("✓ Message broker started")
        
        # Create processors
        processor1 = broker.create_processor("weather_processor")
        processor2 = broker.create_processor("alert_processor")
        
        # Register task processors
        processor1.register_processor("weather_data", process_weather_data)
        processor1.register_processor("system_event", process_system_event)
        processor2.register_processor("alert", process_alert)
        
        print("✓ Task processors registered")
        
        # Start processors
        processor_tasks = [
            asyncio.create_task(processor1.start()),
            asyncio.create_task(processor2.start())
        ]
        
        print("✓ Processors started")
        
        # Submit sample tasks
        print(f"\n📨 Submitting sample tasks for {duration} seconds...")
        
        task_count = 0
        
        for i in range(duration):
            # Submit weather data tasks
            if i % 2 == 0:
                task_id = await broker.submit_task(
                    "weather_data",
                    {
                        "sensor_id": f"sensor_{i % 5:02d}",
                        "data": {
                            "temperature": 20 + i % 15,
                            "humidity": 60 + i % 20,
                            "pressure": 1013 + i % 20
                        }
                    },
                    priority=MessagePriority.NORMAL
                )
                task_count += 1
            
            # Submit alerts occasionally
            if i % 10 == 0:
                task_id = await broker.submit_task(
                    "alert",
                    {
                        "type": "temperature_anomaly",
                        "severity": "warning",
                        "sensor_id": f"sensor_{i % 3:02d}",
                        "value": 35.5
                    },
                    priority=MessagePriority.HIGH
                )
                task_count += 1
            
            # Submit system events
            if i % 15 == 0:
                task_id = await broker.submit_task(
                    "system_event",
                    {
                        "event_type": "sensor_online",
                        "sensor_id": f"sensor_{i % 5:02d}"
                    },
                    priority=MessagePriority.LOW
                )
                task_count += 1
            
            await asyncio.sleep(1)
            
            if (i + 1) % 10 == 0:
                stats = await broker.get_stats()
                processed_total = sum(p['processed_count'] for p in stats['processor_stats'])
                error_total = sum(p['error_count'] for p in stats['processor_stats'])
                
                print(f"  [{i+1:02d}s] Tasks: {task_count} submitted, "
                      f"{processed_total} processed, "
                      f"{error_total} errors")
        
        # Final statistics
        print("\n📊 Final Statistics:")
        final_stats = await broker.get_stats()
        
        for processor_stat in final_stats['processor_stats']:
            print(f"  • {processor_stat['worker_id']}: "
                  f"{processor_stat['processed_count']} processed, "
                  f"{processor_stat['error_count']} errors")
        
        print(f"\n✓ Total tasks submitted: {task_count}")
        print("✓ Message queue system demonstration completed!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        # Stop processors
        for task in processor_tasks:
            task.cancel()
        
        await asyncio.gather(*processor_tasks, return_exceptions=True)
        
        # Stop broker
        await broker.stop()
        print("✓ Message broker stopped")

if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Run demonstration
    asyncio.run(demo_message_queue_system(20))
