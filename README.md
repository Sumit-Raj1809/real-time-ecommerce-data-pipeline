# Real-Time E-Commerce Data Pipeline

End-to-end streaming data engineering and ML pipeline simulating realistic e-commerce customer events, ingesting them through **Kafka**, processing and aggregating them with **Spark Structured Streaming**, storing partitioned Parquet data in **HDFS** (or local storage), training purchase-propensity models with **Spark ML**, and scoring live customers in real time.

## Architecture

```mermaid
flowchart LR
    Gen["EventGenerator<br/>(producer/event_generator.py)"] --> Hist["Historical Generator<br/>(historical_events.jsonl)"]
    Gen --> KP["Kafka Producer<br/>(producer/kafka_producer.py)"]
    KP --> Kafka["Kafka Topic<br/>ecommerce-events"]
    Kafka --> SS["Spark Streaming<br/>(spark/spark_streaming.py)"]
    SS --> Events["Parquet Events<br/>(partitioned by event_date)"]
    SS --> Metrics["Windowed City Metrics<br/>(orders_by_city)"]
    SS --> DLQ["Dead-Letter Queue<br/>(corrupt JSON)"]
    Hist --> HDFS["HDFS / Local Storage"]
    HDFS --> Train["ML Training<br/>(ml/train_model.py)"]
    Train --> Model["Saved PipelineModel"]
    Kafka --> Score["Real-Time Scoring<br/>(spark/spark_ml_scoring.py)"]
    Model --> Score
    HDFS --> Score
    Score --> Scores["Customer Scores<br/>(Parquet)"]
```

## Project Structure

```text
.
├── .env.example                       # Configurable Kafka/HDFS/Spark settings
├── requirements.txt                   # Python dependencies
├── producer/
│   ├── event_generator.py             # Stateful simulator (seedable, bounded memory)
│   ├── historical_data_generator.py   # Batch JSONL generator with simulated timestamps
│   └── kafka_producer.py              # Keyed Kafka producer with retries & graceful stop
├── spark/
│   ├── spark_streaming.py             # Kafka -> Parquet events, city metrics & dead-letter
│   └── spark_ml_scoring.py            # Live streaming ML inference using saved model
├── ml/
│   └── train_model.py                 # Feature engineering, LR/RF/GBT comparison & save
└── tests/
    └── test_event_generator.py        # Unit tests for schema, lifecycle & timestamps
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env for your Kafka broker (e.g. WSL host IP) and HDFS/local paths.
```

## Usage

### 1. Generate historical data (with realistic simulated timestamps)

```bash
python producer/historical_data_generator.py --num-events 100000 --days 90 --seed 42
```

Upload to HDFS (if using HDFS):

```bash
hdfs dfs -mkdir -p /ecommerce/raw
hdfs dfs -put -f historical_events.jsonl /ecommerce/raw/historical_events.jsonl
```

### 2. Stream live events to Kafka

```bash
python producer/kafka_producer.py --interval 1.0
```

Events are keyed by `customer_id` to preserve per-customer ordering across Kafka partitions.

### 3. Run Spark Structured Streaming

```bash
spark-submit \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.13:<SPARK_VERSION> \
  spark/spark_streaming.py
```

Outputs:
- `PROCESSED_EVENTS_PATH` — valid events partitioned by `event_date`
- `CITY_METRICS_PATH` — watermarked sliding-window order count & revenue by city
- `DEAD_LETTER_PATH` — malformed JSON payloads for inspection

### 4. Train and compare ML models

```bash
spark-submit ml/train_model.py
```

Or run against local data without HDFS:

```bash
python ml/train_model.py --input historical_events.jsonl --model-output ./models/purchase_propensity
```

Compares **Logistic Regression**, **Random Forest**, and **GBTClassifier** on a temporal split using ROC-AUC, PR-AUC, F1, Precision, Recall, and Accuracy, then saves the best `PipelineModel`.

### 5. Run real-time ML scoring

```bash
spark-submit \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.13:<SPARK_VERSION> \
  spark/spark_ml_scoring.py
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```
