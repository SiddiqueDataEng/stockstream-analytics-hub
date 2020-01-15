"""
Kafka Producer Utility
Handles sending data to Kafka topics
"""

import json
import logging
from typing import Dict, Any, Optional
from kafka import KafkaProducer as Producer
from kafka.errors import KafkaError

class KafkaProducer:
    """Kafka producer for streaming stock data"""
    
    def __init__(self, bootstrap_servers: str):
        self.bootstrap_servers = bootstrap_servers
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Initialize producer
        self.producer = Producer(
            bootstrap_servers=bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode('utf-8'),
            key_serializer=lambda k: k.encode('utf-8') if k else None,
            acks='all',  # Wait for all replicas to acknowledge
            retries=3,
            retry_backoff_ms=1000,
            request_timeout_ms=30000,
            compression_type='gzip'
        )
    
    def send_message(self, topic: str, data: Dict[str, Any], key: Optional[str] = None) -> bool:
        """Send message to Kafka topic"""
        try:
            # Use symbol as key for partitioning if available
            if not key and 'symbol' in data:
                key = data['symbol']
            
            future = self.producer.send(topic, value=data, key=key)
            
            # Wait for the message to be sent
            record_metadata = future.get(timeout=10)
            
            self.logger.info(
                f"Message sent to topic '{topic}' "
                f"partition {record_metadata.partition} "
                f"offset {record_metadata.offset}"
            )
            
            return True
            
        except KafkaError as e:
            self.logger.error(f"Failed to send message to Kafka: {str(e)}")
            return False
        except Exception as e:
            self.logger.error(f"Unexpected error sending message: {str(e)}")
            return False
    
    def send_batch(self, topic: str, messages: list, key_field: str = 'symbol') -> int:
        """Send multiple messages to Kafka topic"""
        successful_sends = 0
        
        for message in messages:
            key = message.get(key_field) if key_field else None
            if self.send_message(topic, message, key):
                successful_sends += 1
        
        return successful_sends
    
    def flush(self) -> None:
        """Flush any pending messages"""
        try:
            self.producer.flush()
            self.logger.info("Kafka producer flushed successfully")
        except Exception as e:
            self.logger.error(f"Error flushing Kafka producer: {str(e)}")
    
    def close(self) -> None:
        """Close the producer"""
        try:
            self.producer.flush()
            self.producer.close()
            self.logger.info("Kafka producer closed successfully")
        except Exception as e:
            self.logger.error(f"Error closing Kafka producer: {str(e)}")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()