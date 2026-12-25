import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    GBTClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    coalesce,
    col,
    count,
    datediff,
    first,
    lit,
    max as spark_max,
    min as spark_min,
    regexp_extract,
    sum as spark_sum,
    to_timestamp,
    when,
)

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


NUMERIC_FEATURE_COLS = [
    "total_events",
    "product_views",
    "cart_additions",
    "cart_removals",
    "previous_orders",
    "paid_orders",
    "payment_failures",
    "complaints",
    "returns",
    "cancelled_orders",
    "total_spending",
    "login_count",
    "avg_order_value",
    "view_to_cart_rate",
    "browse_to_cart_rate",
    "orders_per_browse",
    "order_rate",
    "cart_to_order_rate",
    "payment_failure_rate",
    "days_since_last_event",
    "active_span_days",
]


def load_events(spark, input_path):
    """Load event data from either JSON/JSONL or Parquet."""
    normalized = input_path.lower().rstrip("/")
    if normalized.endswith(".parquet") or "/processed/" in normalized:
        df = spark.read.parquet(input_path)
    else:
        df = spark.read.json(input_path)

    if "event_time" not in df.columns:
        df = df.withColumn("event_time", to_timestamp(col("timestamp")))

    return df.withColumn(
        "event_num",
        regexp_extract(col("event_id"), r"\d+", 0).cast("int"),
    )


def build_customer_features(history_df, reference_time):
    """Aggregate behavioral, smoothed ratio, and recency features per customer."""
    base = history_df.groupBy("customer_id").agg(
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
        # Laplace-smoothed ratios avoid noisy 0/1 spikes for low-activity customers.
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


def add_class_weights(train_df):
    """Add balanced inverse-frequency class weights computed strictly on training data."""
    counts = {
        int(row["future_purchase"]): row["count"]
        for row in train_df.groupBy("future_purchase").count().collect()
    }
    if 0 not in counts or 1 not in counts:
        raise ValueError(
            f"Training split must contain both classes (0 and 1); found class counts: {counts}"
        )

    total_train = counts[0] + counts[1]
    weight_0 = total_train / (2.0 * counts[0])
    weight_1 = total_train / (2.0 * counts[1])
    print(
        f"Class counts (train): {counts} | Weights: {{0: {weight_0:.3f}, 1: {weight_1:.3f}}}",
        flush=True,
    )

    return train_df.withColumn(
        "class_weight",
        when(col("future_purchase") == 0, lit(weight_0)).otherwise(lit(weight_1)),
    )


def build_feature_stages(include_city=False):
    stages = []
    input_cols = list(NUMERIC_FEATURE_COLS)
    if include_city:
        stages.extend([
            StringIndexer(
                inputCol="city",
                outputCol="city_idx",
                handleInvalid="keep",
            ),
            OneHotEncoder(
                inputCols=["city_idx"],
                outputCols=["city_ohe"],
                handleInvalid="keep",
            ),
        ])
        input_cols.append("city_ohe")

    stages.append(
        VectorAssembler(
            inputCols=input_cols,
            outputCol="features",
            handleInvalid="keep",
        )
    )
    return stages


def evaluate_predictions(predictions):
    roc_eval = BinaryClassificationEvaluator(
        labelCol="future_purchase",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC",
    )
    pr_eval = BinaryClassificationEvaluator(
        labelCol="future_purchase",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderPR",
    )
    acc_eval = MulticlassClassificationEvaluator(
        labelCol="future_purchase",
        predictionCol="prediction",
        metricName="accuracy",
    )
    f1_eval = MulticlassClassificationEvaluator(
        labelCol="future_purchase",
        predictionCol="prediction",
        metricName="f1",
    )
    precision_eval = MulticlassClassificationEvaluator(
        labelCol="future_purchase",
        predictionCol="prediction",
        metricName="weightedPrecision",
    )
    recall_eval = MulticlassClassificationEvaluator(
        labelCol="future_purchase",
        predictionCol="prediction",
        metricName="weightedRecall",
    )
    return {
        "roc_auc": roc_eval.evaluate(predictions),
        "pr_auc": pr_eval.evaluate(predictions),
        "accuracy": acc_eval.evaluate(predictions),
        "f1": f1_eval.evaluate(predictions),
        "precision": precision_eval.evaluate(predictions),
        "recall": recall_eval.evaluate(predictions),
    }


def get_assembled_feature_names(sample_df, pipeline_model):
    """Extract feature names matching the VectorAssembler output order."""
    assembler_meta = sample_df.schema["features"].metadata
    names = []
    if "ml_attr" in assembler_meta and "attrs" in assembler_meta["ml_attr"]:
        attrs = assembler_meta["ml_attr"]["attrs"]
        indexed = []
        for group in attrs.values():
            indexed.extend(group)
        indexed.sort(key=lambda item: item["idx"])
        names = [item["name"] for item in indexed]
    if not names:
        clf = pipeline_model.stages[-1]
        size = len(clf.coefficients) if hasattr(clf, "coefficients") else 0
        names = [f"feature_{i}" for i in range(size)]
    return names


def extract_model_insights(pipeline_model, feature_names):
    clf = pipeline_model.stages[-1]
    if hasattr(clf, "featureImportances"):
        values = clf.featureImportances.toArray()
        pairs = sorted(zip(feature_names, values), key=lambda x: x[1], reverse=True)
        return "feature_importances", [(name, float(val)) for name, val in pairs]
    if hasattr(clf, "coefficients"):
        values = clf.coefficients.toArray()
        pairs = sorted(zip(feature_names, values), key=lambda x: abs(x[1]), reverse=True)
        return "coefficients", [(name, float(val)) for name, val in pairs]
    return "none", []


def save_metrics_json(metrics_path, payload):
    path = Path(metrics_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved training metrics summary to: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train and compare Spark ML purchase propensity models.")
    parser.add_argument(
        "--input",
        default=os.getenv(
            "RAW_DATA_PATH", "hdfs://localhost:9000/ecommerce/raw/historical_events.jsonl"
        ),
    )
    parser.add_argument(
        "--model-output",
        default=os.getenv(
            "MODEL_OUTPUT_PATH", "hdfs://localhost:9000/ecommerce/models/purchase_propensity"
        ),
    )
    parser.add_argument(
        "--metrics-output",
        default=os.getenv("METRICS_OUTPUT_PATH", "./models/metrics.json"),
    )
    parser.add_argument(
        "--cutoff-ratio",
        type=float,
        default=float(os.getenv("FEATURE_CUTOFF_RATIO", "0.80")),
    )
    parser.add_argument(
        "--shuffle-partitions",
        type=int,
        default=int(os.getenv("SPARK_SHUFFLE_PARTITIONS", "8")),
        help="Spark SQL shuffle partitions (use 8 locally for fast training).",
    )
    parser.add_argument(
        "--include-city",
        action="store_true",
        help="Include one-hot encoded city (off by default to avoid noise when city is random).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-save", action="store_true")
    args = parser.parse_args()

    spark = (
        SparkSession.builder
        .appName("ECommerceMLTraining")
        .config("spark.sql.shuffle.partitions", str(args.shuffle_partitions))
        .config("spark.default.parallelism", str(args.shuffle_partitions))
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    try:
        df = load_events(spark, args.input)
        total_events = df.count()
        print(
            f"Loaded {total_events} events from {args.input} "
            f"(shuffle_partitions={args.shuffle_partitions}, include_city={args.include_city})",
            flush=True,
        )

        bounds = df.agg(
            spark_min("event_num").alias("min_event"),
            spark_max("event_num").alias("max_event"),
        ).collect()[0]
        min_event, max_event = bounds["min_event"], bounds["max_event"]
        cutoff = int(min_event + (max_event - min_event) * args.cutoff_ratio)

        history_df = df.filter(col("event_num") <= cutoff)
        future_df = df.filter(col("event_num") > cutoff)

        reference_time = history_df.agg(spark_max("event_time")).collect()[0][0]
        print(
            f"Temporal split cutoff={cutoff} | reference_time={reference_time} | "
            f"history={history_df.count()} | future={future_df.count()}",
            flush=True,
        )

        customer_features = build_customer_features(history_df, reference_time)
        future_labels = future_df.groupBy("customer_id").agg(
            spark_max(when(col("event_type") == "order_placed", 1).otherwise(0)).alias(
                "future_purchase"
            )
        )

        ml_data = (
            customer_features
            .join(future_labels, on="customer_id", how="left")
            .fillna({"future_purchase": 0})
        )

        print(f"Total customers in ML dataset: {ml_data.count()}", flush=True)
        print("Label distribution:", flush=True)
        ml_data.groupBy("future_purchase").count().orderBy("future_purchase").show()

        train_df, test_df = ml_data.randomSplit([0.8, 0.2], seed=args.seed)
        train_df = add_class_weights(train_df).cache()
        test_df = test_df.cache()
        print(f"Train customers: {train_df.count()} | Test customers: {test_df.count()}", flush=True)

        feature_stages = build_feature_stages(include_city=args.include_city)
        candidates = {
            "LogisticRegression": LogisticRegression(
                featuresCol="features",
                labelCol="future_purchase",
                weightCol="class_weight",
                maxIter=100,
                regParam=0.1,
            ),
            "RandomForest": RandomForestClassifier(
                featuresCol="features",
                labelCol="future_purchase",
                weightCol="class_weight",
                numTrees=100,
                maxDepth=5,
                seed=args.seed,
            ),
            "GBTClassifier": GBTClassifier(
                featuresCol="features",
                labelCol="future_purchase",
                weightCol="class_weight",
                maxIter=30,
                maxDepth=4,
                seed=args.seed,
            ),
        }

        all_results = {}
        best_name = None
        best_model = None
        best_metrics = None
        best_predictions = None

        print("\n========== MODEL COMPARISON ==========", flush=True)
        print(
            f"{'Model':20s} {'ROC-AUC':>8s} {'PR-AUC':>8s} "
            f"{'F1':>8s} {'Prec':>8s} {'Recall':>8s} {'Acc':>8s}",
            flush=True,
        )
        for name, estimator in candidates.items():
            pipeline = Pipeline(stages=feature_stages + [estimator])
            fitted_model = pipeline.fit(train_df)
            preds = fitted_model.transform(test_df)
            metrics = evaluate_predictions(preds)
            all_results[name] = metrics

            print(
                f"{name:20s} {metrics['roc_auc']:8.4f} {metrics['pr_auc']:8.4f} "
                f"{metrics['f1']:8.4f} {metrics['precision']:8.4f} "
                f"{metrics['recall']:8.4f} {metrics['accuracy']:8.4f}",
                flush=True,
            )

            rank_key = (metrics["roc_auc"], metrics["pr_auc"])
            best_key = (
                (best_metrics["roc_auc"], best_metrics["pr_auc"])
                if best_metrics is not None
                else (-1.0, -1.0)
            )
            if rank_key > best_key:
                best_name = name
                best_model = fitted_model
                best_metrics = metrics
                best_predictions = preds

        print(
            f"\nBest model: {best_name} "
            f"(ROC-AUC={best_metrics['roc_auc']:.4f}, PR-AUC={best_metrics['pr_auc']:.4f})",
            flush=True,
        )
        print("\n========== BEST MODEL CONFUSION MATRIX ==========", flush=True)
        (
            best_predictions
            .groupBy("future_purchase", "prediction")
            .count()
            .orderBy("future_purchase", "prediction")
            .show()
        )

        feature_names = get_assembled_feature_names(best_predictions, best_model)
        insight_kind, insights = extract_model_insights(best_model, feature_names)
        if insights:
            label = "Top features" if insight_kind == "feature_importances" else "Top coefficients"
            print(f"\n{label} for {best_name}:", flush=True)
            for name, value in insights[:10]:
                fmt = f"{value:.4f}" if insight_kind == "feature_importances" else f"{value:+.4f}"
                print(f"  {name:24s} {fmt}", flush=True)

        summary = {
            "trained_at": datetime.now().isoformat(),
            "input": args.input,
            "model_output": args.model_output,
            "cutoff_ratio": args.cutoff_ratio,
            "include_city": args.include_city,
            "best_model": best_name,
            "metrics": all_results,
            "insight_type": insight_kind,
            "top_features": dict(insights[:10]),
        }
        save_metrics_json(args.metrics_output, summary)

        if not args.skip_save:
            try:
                best_model.write().overwrite().save(args.model_output)
                print(f"Saved best PipelineModel ({best_name}) to: {args.model_output}", flush=True)
            except Exception as exc:
                msg = str(exc)
                if "HADOOP_HOME" in msg or "winutils" in msg:
                    print(
                        "\n[WARNING] Spark could not save the PipelineModel to local Windows disk "
                        "because HADOOP_HOME / winutils.exe is missing.\n"
                        "To enable native Spark model saving:\n"
                        "  - Option A: Run inside Docker/WSL (Linux needs no winutils.exe).\n"
                        "  - Option B: Place winutils.exe + hadoop.dll in C:\\hadoop\\bin and set HADOOP_HOME=C:\\hadoop.\n"
                        "Training metrics were still saved to "
                        f"{args.metrics_output}.",
                        flush=True,
                    )
                else:
                    raise
        else:
            print("Skipped saving model (--skip-save enabled).", flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
