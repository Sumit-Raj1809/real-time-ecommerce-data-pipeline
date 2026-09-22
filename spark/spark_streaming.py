from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col
from pyspark.sql.functions import from_json, col, sum, count
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    IntegerType,
    DoubleType,
    ArrayType
)


spark = (
    SparkSession.builder
    .appName("ECommerceKafkaStreaming")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# Schema of one e-commerce event
item_schema = StructType([
    StructField("product_id", StringType(), True),
    StructField("quantity", IntegerType(), True),
    StructField("unit_price", DoubleType(), True),
    StructField("line_total", DoubleType(), True)
])

event_schema = StructType([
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
    StructField("items", ArrayType(item_schema), True)
])


# Read events from Kafka
df = (
    spark.readStream
    .format("kafka")
    .option("kafka.bootstrap.servers", "172.19.128.1:9092")
    .option("subscribe", "ecommerce-events")
    .option("startingOffsets", "latest")
    .load()
)


# Convert Kafka value from bytes to string
json_df = df.selectExpr(
    "CAST(value AS STRING) AS json_data"
)


# Parse JSON into individual columns
events = json_df.select(
    from_json(col("json_data"), event_schema).alias("event")
).select("event.*")
# Keep only completed orders
order_events = events.filter(
    col("event_type") == "order_placed"
)


# Calculate total orders by city
orders_by_city = order_events.groupBy(
    "city"
).agg(
    count("order_id").alias("order_count"),
    sum("total_amount").alias("total_revenue")
)


# Write processed events to HDFS
query = (
    events.writeStream
    .format("parquet")
    .outputMode("append")
    .option(
        "path",
        "hdfs://localhost:9000/ecommerce/processed/events"
    )
    .option(
        "checkpointLocation",
        "hdfs://localhost:9000/ecommerce/checkpoints/events"
    )
    .start()
)

query.awaitTermination()


query.awaitTermination()