import argparse
import json
import os
import time

from dotenv import load_dotenv
from kafka import KafkaProducer
from kafka.errors import KafkaError

from event_generator import EventGenerator


load_dotenv()


def build_producer(bootstrap_servers):
    return KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        key_serializer=lambda k: k.encode("utf-8"),
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        acks="all",
        retries=3,
    )


def main():
    parser = argparse.ArgumentParser(description="Stream synthetic e-commerce events to Kafka.")
    parser.add_argument(
        "--bootstrap-servers",
        default=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
    )
    parser.add_argument(
        "--topic",
        default=os.getenv("KAFKA_TOPIC", "ecommerce-events"),
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=float(os.getenv("PRODUCER_INTERVAL_SECONDS", "2.0")),
        help="Seconds to sleep between events.",
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=0,
        help="Stop after N events (0 = stream continuously).",
    )
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    generator = EventGenerator(seed=args.seed)
    producer = build_producer(args.bootstrap_servers)
    sent = 0

    print(f"Streaming to Kafka topic '{args.topic}' at {args.bootstrap_servers} ...")
    try:
        while args.max_events <= 0 or sent < args.max_events:
            event = generator.generate_event()
            try:
                future = producer.send(
                    args.topic,
                    key=event["customer_id"],
                    value=event,
                )
                future.get(timeout=10)
                sent += 1
                print(
                    f"[{sent}] Sent {event['event_id']} | "
                    f"{event['customer_id']} | {event['event_type']}"
                )
            except KafkaError as exc:
                print(f"Failed to send event {event['event_id']}: {exc}")

            if args.interval > 0:
                time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nStopping producer...")
    finally:
        producer.flush()
        producer.close()
        print(f"Producer closed. Total events sent: {sent}")


if __name__ == "__main__":
    main()
