import json
import time

from kafka import KafkaProducer

from event_generator import generate_event


producer = KafkaProducer(
    bootstrap_servers="localhost:9092"
)


while True:

    event = generate_event()

    producer.send(
        "ecommerce-events",
        value=json.dumps(event).encode("utf-8")
    )

    producer.flush()

    print("Event sent:", event)

    time.sleep(2)