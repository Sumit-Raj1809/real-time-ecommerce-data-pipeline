import os

from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    coalesce,
    col,
    count,
    current_timestamp,
    datediff,
    first,
    from_json,
    lit,
    max as spark_max,
    min as spark_min,
    sum as spark_sum,
    to_timestamp,
    when,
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
        "model_path": os.getenv(
            "MODEL_OUTPUT_PATH", "hdfs://localhost:9000/ecommerce/models/purchase_propensity"
        ),
        "raw_data_path": os.getenv(
            "RAW_DATA_PATH", "hdfs://localhost:9000/ecommerce/raw/historical_events.jsonl"
        ),
        "scoring_output_path": os.getenv(
            "SCORING_OUTPUT_PATH", "hdfs://localhost:9000/ecommerce/processed/customer_scores"
        ),
        "scoring_checkpoint": f"{checkpoint_base}/customer_scores",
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


def compute_customer_features(events_df, reference_time):
    base = events_df.groupBy("customer_id").agg(
        coalesce(first("city", ignorenulls=True), lit("Unknown")).alias("city"),
        count(lit(1)).alias("total_events"),
        count(when(col("event_type") == "product_view", 1)).alias("product_views"),
        count(when(col("event_type") == "add_to_cart", 1)).alias("cart_additions"),
        count(when(col("event_type") == "remove_from_cart", 1)).alias("cart_removals"),
        count(when(col("event_type") == "order_placed", 1)).alias("previous_orders"),
        count(when(col("event_type") == "payment_success", 1)).alias("paid_orders"),
        count(when(col("event_type") == "payment_failed", 1)).alias("payment_failures"),
        count(when(col("event_type") == "complaint", 1)).alias("complaints"),
        count(when(col("event_type") == "return_requested", 1)).alias("returns"),
        count(when(col("event_type") == "order_cancelled", 1)).alias("cancelled_orders"),
        coalesce(
            spark_sum(when(col("event_type") == "order_placed", col("total_amount")).otherwise(0.0)),
            lit(0.0),
        ).alias("total_spending"),
        count(when(col("event_type") == "login", 1)).alias("login_count"),
        spark_min("event_time").alias("first_event_time"),
        spark_max("event_time").alias("last_event_time"),
    )

    browse_events = col("login_count") + col("product_views")

    return (
        base
        .withColumn(
            "avg_order_value",
            when(col("previous_orders") > 0, col("total_spending") / col("previous_orders")).otherwise(0.0),
        )
        .withColumn(
            "view_to_cart_rate",
            col("cart_additions") / (col("product_views") + lit(1.0)),
        )
        .withColumn(
            "browse_to_cart_rate",
            col("cart_additions") / (browse_events + lit(1.0)),
        )
        .withColumn(
            "orders_per_browse",
            col("previous_orders") / (browse_events + lit(1.0)),
        )
        .withColumn(
            "order_rate",
            col("previous_orders") / (col("total_events") + lit(1.0)),
        )
        .withColumn(
            "cart_to_order_rate",
            col("previous_orders") / (col("cart_additions") + lit(1.0)),
        )
        .withColumn(
            "payment_failure_rate",
            col("payment_failures") / (col("paid_orders") + col("payment_failures") + lit(1.0)),
        )
        .withColumn(
            "days_since_last_event",
            coalesce(datediff(lit(reference_time), col("last_event_time")), lit(0)).cast("double"),
        )
        .withColumn(
            "active_span_days",
            coalesce(datediff(col("last_event_time"), col("first_event_time")), lit(0)).cast("double"),
        )
        .drop("first_event_time", "last_event_time")
    )


def main():
    cfg = get_config()
    event_schema = build_event_schema()

    spark = (
        SparkSession.builder
        .appName("ECommerceRealTimeMLScoring")
        .config("spark.sql.shuffle.partitions", cfg["shuffle_partitions"])
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    model = PipelineModel.load(cfg["model_path"])
    print(f"Loaded PipelineModel from {cfg['model_path']}", flush=True)

    # Pre-load historical baseline events for active customers in each micro-batch.
    raw_history = spark.read.json(cfg["raw_data_path"]).select(
        "customer_id",
        "city",
        "event_type",
        "total_amount",
        to_timestamp(col("timestamp")).alias("event_time"),
    ).cache()
    print(f"Cached historical baseline events: {raw_history.count()}", flush=True)

    stream_df = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", cfg["kafka_bootstrap_servers"])
        .option("subscribe", cfg["kafka_topic"])
        .option("startingOffsets", cfg["kafka_starting_offsets"])
        .load()
        .selectExpr("CAST(value AS STRING) AS json_data")
        .select(from_json(col("json_data"), event_schema).alias("event"))
        .filter(col("event").isNotNull() & col("event.customer_id").isNotNull())
        .select(
            col("event.customer_id").alias("customer_id"),
            col("event.city").alias("city"),
            col("event.event_type").alias("event_type"),
            col("event.total_amount").alias("total_amount"),
            to_timestamp(col("event.timestamp")).alias("event_time"),
        )
        .filter(col("event_time").isNotNull())
    )

    def score_batch(batch_df, batch_id):
        if batch_df.isEmpty():
            return

        active_customers = batch_df.select("customer_id").distinct()
        history_for_active = raw_history.join(active_customers, on="customer_id", how="inner")
        combined = history_for_active.unionByName(batch_df)

        reference_time = batch_df.agg(spark_max("event_time")).collect()[0][0]
        features_df = compute_customer_features(combined, reference_time)

        scored = (
            model.transform(features_df)
            .withColumn("purchase_probability", vector_to_array(col("probability"))[1])
            .withColumn(
                "propensity_tier",
                when(col("purchase_probability") >= 0.7, lit("high"))
                .when(col("purchase_probability") >= 0.4, lit("medium"))
                .otherwise(lit("low")),
            )
            .withColumn("batch_id", lit(batch_id))
            .withColumn("scored_at", current_timestamp())
            .select(
                "customer_id",
                "city",
                "previous_orders",
                "total_spending",
                "purchase_probability",
                "prediction",
                "propensity_tier",
                "batch_id",
                "scored_at",
            )
        )

        scored.write.mode("append").parquet(cfg["scoring_output_path"])
        if cfg["enable_console_sink"]:
            print(f"\n--- Scored Batch {batch_id} ---", flush=True)
            scored.show(20, truncate=False)

    query = (
        stream_df.writeStream
        .foreachBatch(score_batch)
        .option("checkpointLocation", cfg["scoring_checkpoint"])
        .start()
    )

    try:
        query.awaitTermination()
    except KeyboardInterrupt:
        print("\nStopping scoring stream...")
    finally:
        if query.isActive:
            query.stop()
        raw_history.unpersist()
        spark.stop()


if __name__ == "__main__":
    main()
