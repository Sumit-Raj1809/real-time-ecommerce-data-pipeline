import os

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    count,
    current_timestamp,
    from_json,
    sum as spark_sum,
    to_date,
    to_timestamp,
    window,
)
from pyspark.sql.types import (
    ArrayType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def get_config():
    checkpoint_base = os.getenv(
        "CHECKPOINT_BASE_PATH", "hdfs://localhost:9000/ecommerce/checkpoints"
    ).rstrip("/")
    return {
        "kafka_bootstrap_servers": os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"),
        "kafka_topic": os.getenv("KAFKA_TOPIC", "ecommerce-events"),
        "kafka_starting_offsets": os.getenv("KAFKA_STARTING_OFFSETS", "latest"),
        "processed_events_path": os.getenv(
            "PROCESSED_EVENTS_PATH", "hdfs://localhost:9000/ecommerce/processed/events"
        ),
        "city_metrics_path": os.getenv(
            "CITY_METRICS_PATH", "hdfs://localhost:9000/ecommerce/processed/orders_by_city"
        ),
        "dead_letter_path": os.getenv(
            "DEAD_LETTER_PATH", "hdfs://localhost:9000/ecommerce/processed/dead_letter"
        ),
        "events_checkpoint": f"{checkpoint_base}/events",
        "city_metrics_checkpoint": f"{checkpoint_base}/orders_by_city",
        "dead_letter_checkpoint": f"{checkpoint_base}/dead_letter",
        "watermark_delay": os.getenv("WATERMARK_DELAY", "10 minutes"),
        "window_duration": os.getenv("WINDOW_DURATION", "5 minutes"),
        "slide_duration": os.getenv("SLIDE_DURATION", "1 minute"),
        "shuffle_partitions": os.getenv("SPARK_SHUFFLE_PARTITIONS", "8"),
        "enable_console_sink": os.getenv("ENABLE_CONSOLE_SINK", "false").lower() == "true",
    }


def build_event_schema():
    item_schema = StructType([
        StructField("product_id", StringType(), True),
        StructField("quantity", IntegerType(), True),
        StructField("unit_price", DoubleType(), True),
        StructField("line_total", DoubleType(), True),
    ])

    return StructType([
        StructField("event_id", StringType(), True),
        StructField("timestamp", StringType(), True),
        StructField("customer_id", StringType(), True),
        StructField("event_type", StringType(), True),
        StructField("order_id", StringType(), True),
        StructField("product_id", StringType(), True),
        StructField("quantity", IntegerType(), True),
        StructField("unit_price", DoubleType(), True),
        StructField("total_amount", DoubleType(), True),
        StructField("payment_method", StringType(), True),
        StructField("payment_attempts", IntegerType(), True),
        StructField("city", StringType(), True),
        StructField("items", ArrayType(item_schema), True),
    ])


def main():
    cfg = get_config()
    event_schema = build_event_schema()

    spark = (
        SparkSession.builder
        .appName("ECommerceKafkaStreaming")
        .config("spark.sql.shuffle.partitions", cfg["shuffle_partitions"])
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    raw_kafka_df = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", cfg["kafka_bootstrap_servers"])
        .option("subscribe", cfg["kafka_topic"])
        .option("startingOffsets", cfg["kafka_starting_offsets"])
        .load()
    )

    parsed_df = (
        raw_kafka_df
        .selectExpr(
            "CAST(key AS STRING) AS kafka_key",
            "CAST(value AS STRING) AS json_data",
            "timestamp AS kafka_timestamp",
        )
        .withColumn("event", from_json(col("json_data"), event_schema))
        .withColumn("event_time", to_timestamp(col("event.timestamp")))
    )

    # Separate valid records from corrupt/unparseable JSON payloads.
    is_valid = (
        col("event").isNotNull()
        & col("event.event_id").isNotNull()
        & col("event.customer_id").isNotNull()
        & col("event.event_type").isNotNull()
        & col("event_time").isNotNull()
    )

    valid_events = (
        parsed_df
        .filter(is_valid)
        .select("event.*", "event_time", "kafka_timestamp")
        .withColumn("event_date", to_date(col("event_time")))
        .withColumn("ingested_at", current_timestamp())
    )

    dead_letter_events = (
        parsed_df
        .filter(~is_valid)
        .select("kafka_key", "json_data", "kafka_timestamp")
        .withColumn("failed_at", current_timestamp())
    )

    # Windowed real-time order metrics by city.
    orders_by_city = (
        valid_events
        .filter(col("event_type") == "order_placed")
        .withWatermark("event_time", cfg["watermark_delay"])
        .groupBy(
            window(col("event_time"), cfg["window_duration"], cfg["slide_duration"]),
            col("city"),
        )
        .agg(
            count("order_id").alias("order_count"),
            spark_sum("total_amount").alias("total_revenue"),
        )
        .select(
            col("window.start").alias("window_start"),
            col("window.end").alias("window_end"),
            col("city"),
            col("order_count"),
            col("total_revenue"),
        )
    )

    # Sink 1: Partitioned raw parsed events to Parquet.
    events_query = (
        valid_events.writeStream
        .format("parquet")
        .outputMode("append")
        .partitionBy("event_date")
        .option("path", cfg["processed_events_path"])
        .option("checkpointLocation", cfg["events_checkpoint"])
        .start()
    )

    # Sink 2: Windowed orders-by-city metrics to Parquet.
    city_metrics_query = (
        orders_by_city.writeStream
        .format("parquet")
        .outputMode("append")
        .option("path", cfg["city_metrics_path"])
        .option("checkpointLocation", cfg["city_metrics_checkpoint"])
        .start()
    )

    # Sink 3: Dead-letter queue for malformed JSON payloads.
    dead_letter_query = (
        dead_letter_events.writeStream
        .format("parquet")
        .outputMode("append")
        .option("path", cfg["dead_letter_path"])
        .option("checkpointLocation", cfg["dead_letter_checkpoint"])
        .start()
    )

    queries = [events_query, city_metrics_query, dead_letter_query]

    if cfg["enable_console_sink"]:
        console_query = (
            orders_by_city.writeStream
            .format("console")
            .outputMode("update")
            .option("truncate", False)
            .start()
        )
        queries.append(console_query)

    print(
        f"Streaming started from '{cfg['kafka_topic']}' ({cfg['kafka_bootstrap_servers']}, "
        f"startingOffsets={cfg['kafka_starting_offsets']}, shuffle_partitions={cfg['shuffle_partitions']}).\n"
        f"  Events:       {cfg['processed_events_path']}\n"
        f"  City metrics: {cfg['city_metrics_path']}\n"
        f"  Dead letter:  {cfg['dead_letter_path']}",
        flush=True,
    )

    try:
        spark.streams.awaitAnyTermination()
    except KeyboardInterrupt:
        print("\nStopping streaming queries...")
    finally:
        for query in queries:
            if query.isActive:
                query.stop()
        spark.stop()


if __name__ == "__main__":
    main()
