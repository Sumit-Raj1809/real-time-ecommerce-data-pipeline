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

## Docker Quick Start (Recommended on Windows)

Run **Kafka + Spark** in Linux containers so you do not need `winutils.exe`, `HADOOP_HOME`, or a separate Kafka/HDFS install.

1. Start **Docker Desktop**, then run:
   ```bash
   docker compose up -d --build
   ```
2. Train & **save** the ML model inside Linux Spark (writes straight to `./models/purchase_propensity`):
   ```bash
   docker compose exec spark /opt/spark/bin/spark-submit ml/train_model.py
   ```
3. Start **Spark Structured Streaming** in Terminal 1:
   ```bash
   docker compose exec spark /opt/spark/bin/spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.5 spark/spark_streaming.py
   ```
4. Start **Real-Time ML Scoring** in Terminal 2:
   ```bash
   docker compose exec spark /opt/spark/bin/spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.5 spark/spark_ml_scoring.py
   ```
5. Stream live events from VS Code (Windows) in Terminal 3:
   ```bash
   python producer/kafka_producer.py --interval 1.0
   ```
6. Stop everything when finished:
   ```bash
   docker compose down
   ```

## Local Setup (Without Docker)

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

## Live Dashboard (Streamlit)

The dashboard in `dashboard/app.py` works in **two modes automatically**:
- **Live mode (local)**: reads real-time Parquet files from `output/processed/` (`events`, `orders_by_city`, `customer_scores`, `dead_letter`) and `models/metrics.json`.
- **Cloud Demo mode (Streamlit Community Cloud)**: generates a deterministic snapshot with `EventGenerator` and displays committed `dashboard/model_metrics.json` — so a live resume link always works with zero Kafka/Spark infrastructure.

Run locally:
```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

Deploy free on **Streamlit Community Cloud**:
1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Pick your repo, branch `main`, and set **Main file path** to `dashboard/app.py`.
4. Click **Deploy** — put the generated URL on your resume!

## Running Tests

```bash
python -m unittest discover -s tests -v
```
