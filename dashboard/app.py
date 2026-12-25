import json
import random
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "producer"))

from event_generator import DEFAULT_PRODUCTS, EventGenerator  # noqa: E402


OUTPUT_DIR = REPO_ROOT / "output" / "processed"
LIVE_METRICS_PATH = REPO_ROOT / "models" / "metrics.json"
FALLBACK_METRICS_PATH = Path(__file__).resolve().parent / "model_metrics.json"

PRODUCT_MAP = {pid: meta["name"] for pid, meta in DEFAULT_PRODUCTS.items()}
CATEGORY_MAP = {pid: meta["category"] for pid, meta in DEFAULT_PRODUCTS.items()}

FUNNEL_ORDER = [
    "login",
    "product_view",
    "add_to_cart",
    "order_placed",
    "payment_success",
    "order_delivered",
]

ISSUE_EVENTS = [
    "payment_failed",
    "order_cancelled",
    "complaint",
    "return_requested",
    "refund_processed",
]

TIER_COLORS = {
    "high": "#10b981",
    "medium": "#f59e0b",
    "low": "#ef4444",
}

st.set_page_config(
    page_title="Real-Time E-Commerce Analytics & ML",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        .status-badge {
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            margin-bottom: 0.5rem;
        }
        .badge-live {
            background: rgba(16, 185, 129, 0.16);
            color: #10b981;
            border: 1px solid rgba(16, 185, 129, 0.4);
        }
        .badge-demo {
            background: rgba(59, 130, 246, 0.16);
            color: #3b82f6;
            border: 1px solid rgba(59, 130, 246, 0.4);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def scan_sink_stats(subdir):
    folder = OUTPUT_DIR / subdir
    if not folder.exists():
        return {"exists": False, "files": 0, "size_kb": 0.0, "last_updated": None}
    parquet_files = [f for f in folder.rglob("*.parquet") if f.is_file()]
    non_empty = [f for f in parquet_files if f.stat().st_size > 0]
    total_bytes = sum(f.stat().st_size for f in parquet_files)
    latest_mtime = max((f.stat().st_mtime for f in parquet_files), default=None)
    return {
        "exists": True,
        "files": len(parquet_files),
        "non_empty_files": len(non_empty),
        "size_kb": round(total_bytes / 1024, 1),
        "last_updated": datetime.fromtimestamp(latest_mtime) if latest_mtime else None,
    }


def load_parquet_dir(subdir):
    folder = OUTPUT_DIR / subdir
    if not folder.exists():
        return pd.DataFrame()
    files = sorted(f for f in folder.rglob("*.parquet") if f.is_file() and f.stat().st_size > 0)
    if not files:
        return pd.DataFrame()

    frames = []
    for file_path in files:
        try:
            df = pd.read_parquet(file_path)
            if not df.empty:
                # Preserve Hive partition column (event_date=YYYY-MM-DD) when present.
                if "event_date" not in df.columns:
                    for part in file_path.parts:
                        if part.startswith("event_date="):
                            df["event_date"] = part.split("=", 1)[1]
                            break
                frames.append(df)
        except Exception:
            continue
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_metrics():
    for candidate in (LIVE_METRICS_PATH, FALLBACK_METRICS_PATH):
        if candidate.exists():
            try:
                return json.loads(candidate.read_text(encoding="utf-8")), candidate
            except Exception:
                continue
    return None, None


@st.cache_data(show_spinner=False)
def generate_demo_snapshot(num_events=6000, seed=42):
    rng = random.Random(seed)
    generator = EventGenerator(seed=seed)
    base_time = datetime(2026, 12, 1, 8, 0, 0)
    total_seconds = 25 * 86400
    avg_step = total_seconds / num_events
    current_time = base_time

    records = []
    for _ in range(num_events):
        current_time = current_time + timedelta(seconds=rng.uniform(0.2 * avg_step, 1.8 * avg_step))
        event = generator.generate_event(timestamp=current_time)
        records.append({
            "event_id": event["event_id"],
            "event_time": current_time,
            "customer_id": event["customer_id"],
            "event_type": event["event_type"],
            "order_id": event["order_id"],
            "product_id": event["product_id"],
            "quantity": event["quantity"],
            "unit_price": event["unit_price"],
            "total_amount": event["total_amount"],
            "payment_method": event["payment_method"],
            "payment_attempts": event["payment_attempts"],
            "city": event["city"],
        })

    events_df = pd.DataFrame(records)

    # Derive realistic customer propensity scores aligned with the trained ML pipeline.
    grouped = events_df.groupby(["customer_id", "city"], as_index=False).agg(
        total_events=("event_id", "count"),
        product_views=("event_type", lambda s: (s == "product_view").sum()),
        cart_additions=("event_type", lambda s: (s == "add_to_cart").sum()),
        previous_orders=("event_type", lambda s: (s == "order_placed").sum()),
        total_spending=("total_amount", lambda s: s.fillna(0.0).sum()),
        last_seen=("event_time", "max"),
    )
    order_rate = grouped["previous_orders"] / (grouped["total_events"] + 1.0)
    view_to_cart = grouped["cart_additions"] / (grouped["product_views"] + 1.0)
    linear = -1.1 + 5.5 * order_rate + 1.8 * view_to_cart + 0.00018 * grouped["total_spending"]
    probs = 1.0 / (1.0 + np.exp(-np.clip(linear, -8, 8)))

    scores_df = pd.DataFrame({
        "customer_id": grouped["customer_id"],
        "city": grouped["city"],
        "previous_orders": grouped["previous_orders"].astype(int),
        "total_spending": grouped["total_spending"].round(2),
        "purchase_probability": np.round(probs, 4),
        "prediction": (probs >= 0.5).astype(float),
        "propensity_tier": np.where(
            probs >= 0.7, "high", np.where(probs >= 0.4, "medium", "low")
        ),
        "batch_id": 0,
        "scored_at": grouped["last_seen"],
    }).sort_values("purchase_probability", ascending=False).reset_index(drop=True)

    return events_df, scores_df


def normalize_events_df(df):
    if df.empty:
        return df
    out = df.copy()
    if "event_time" in out.columns:
        out["event_time"] = pd.to_datetime(out["event_time"], errors="coerce")
    elif "timestamp" in out.columns:
        out["event_time"] = pd.to_datetime(out["timestamp"], errors="coerce")
    if "total_amount" in out.columns:
        out["total_amount"] = pd.to_numeric(out["total_amount"], errors="coerce")
    if "product_id" in out.columns:
        out["product_name"] = out["product_id"].map(PRODUCT_MAP).fillna("Unknown")
        out["category"] = out["product_id"].map(CATEGORY_MAP).fillna("Unknown")
    return out


def normalize_scores_df(df):
    if df.empty:
        return df
    out = df.copy()
    if "scored_at" in out.columns:
        out["scored_at"] = pd.to_datetime(out["scored_at"], errors="coerce")
    if "purchase_probability" in out.columns:
        out["purchase_probability"] = pd.to_numeric(out["purchase_probability"], errors="coerce")
    # Keep only the latest score per customer for clean real-time views.
    if "scored_at" in out.columns and "customer_id" in out.columns:
        out = out.sort_values("scored_at").drop_duplicates(subset=["customer_id"], keep="last")
    return out.sort_values("purchase_probability", ascending=False).reset_index(drop=True)


def format_inr(value):
    return f"₹{value:,.0f}"


def main():
    # Sidebar controls
    st.sidebar.title("Controls")
    live_events_raw = load_parquet_dir("events")
    live_scores_raw = load_parquet_dir("customer_scores")
    has_live_events = not live_events_raw.empty

    mode_options = ["Auto (Live if available)", "Demo Snapshot (Cloud)", "Live Parquet"]
    selected_mode = st.sidebar.radio("Data Source", mode_options, index=0)

    use_live = (
        selected_mode == "Live Parquet"
        or (selected_mode == "Auto (Live if available)" and has_live_events)
    )

    if use_live and has_live_events:
        events_df = normalize_events_df(live_events_raw)
        scores_df = normalize_scores_df(live_scores_raw)
        mode_label = "live"
    else:
        demo_events, demo_scores = generate_demo_snapshot()
        events_df = normalize_events_df(demo_events)
        scores_df = normalize_scores_df(demo_scores)
        mode_label = "demo"

    available_cities = sorted(events_df["city"].dropna().unique().tolist()) if "city" in events_df.columns else []
    selected_cities = st.sidebar.multiselect("Filter by City", available_cities, default=available_cities)

    if selected_cities:
        filtered_events = events_df[events_df["city"].isin(selected_cities)]
        filtered_scores = scores_df[scores_df["city"].isin(selected_cities)] if not scores_df.empty else scores_df
    else:
        filtered_events = events_df
        filtered_scores = scores_df

    refresh_choice = st.sidebar.selectbox("Auto-Refresh (Live Mode)", ["Off", "5s", "10s", "30s"], index=0)
    if st.sidebar.button("Refresh Now", use_container_width=True):
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "**Stack:** Kafka (KRaft) · Spark Structured Streaming · Spark MLlib · Parquet · Docker · Streamlit"
    )
    st.sidebar.markdown(
        "[GitHub Repository](https://github.com/Sumit-Raj1809/real-time-ecommerce-data-pipeline)"
    )

    # Header
    if mode_label == "live":
        st.markdown('<span class="status-badge badge-live">● LIVE PIPELINE DATA (KAFKA → SPARK → PARQUET)</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-badge badge-demo">● CLOUD DEMO SNAPSHOT (GENERATED BY EVENT SIMULATOR)</span>', unsafe_allow_html=True)

    st.title("Real-Time E-Commerce Data Pipeline & ML Dashboard")
    st.caption(
        "Streaming ingestion, customer funnel analytics, city-level revenue monitoring, "
        "and real-time purchase propensity scoring."
    )

    metrics_data, metrics_source = load_metrics()

    tab_overview, tab_funnel, tab_ml, tab_health = st.tabs(
        ["Overview", "Funnel & Commerce", "ML & Live Scores", "Pipeline Health"]
    )

    # ------------------------------------------------------------
    # TAB 1: OVERVIEW
    # ------------------------------------------------------------
    with tab_overview:
        total_events = len(filtered_events)
        orders_df = filtered_events[filtered_events["event_type"] == "order_placed"]
        total_orders = len(orders_df)
        total_revenue = float(orders_df["total_amount"].fillna(0.0).sum())
        avg_order_value = total_revenue / total_orders if total_orders else 0.0
        active_customers = int(filtered_events["customer_id"].nunique())
        views_count = int((filtered_events["event_type"] == "product_view").sum())
        conversion_rate = (total_orders / views_count * 100) if views_count else 0.0

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Total Events", f"{total_events:,}")
        c2.metric("Orders Placed", f"{total_orders:,}")
        c3.metric("Total Revenue", format_inr(total_revenue))
        c4.metric("Avg Order Value", format_inr(avg_order_value))
        c5.metric("View → Order", f"{conversion_rate:.1f}%")
        c6.metric("Active Customers", f"{active_customers:,}")

        st.markdown("---")
        left, right = st.columns([3, 2])

        with left:
            st.subheader("Revenue & Orders Trend")
            if not orders_df.empty and "event_time" in orders_df.columns and orders_df["event_time"].notna().any():
                time_span = (orders_df["event_time"].max() - orders_df["event_time"].min()).total_seconds()
                freq = "D" if time_span > 2 * 86400 else ("h" if time_span > 3 * 3600 else "min")
                trend = (
                    orders_df.dropna(subset=["event_time"])
                    .set_index("event_time")
                    .resample(freq)
                    .agg(order_count=("order_id", "count"), revenue=("total_amount", "sum"))
                    .reset_index()
                )
                fig_trend = go.Figure()
                fig_trend.add_trace(
                    go.Scatter(
                        x=trend["event_time"],
                        y=trend["revenue"],
                        mode="lines+markers",
                        name="Revenue (₹)",
                        line={"color": "#10b981", "width": 2.5},
                        fill="tozeroy",
                        fillcolor="rgba(16, 185, 129, 0.12)",
                    )
                )
                fig_trend.update_layout(
                    height=340,
                    margin={"l": 10, "r": 10, "t": 15, "b": 10},
                    xaxis_title="Time",
                    yaxis_title="Revenue (₹)",
                    hovermode="x unified",
                )
                st.plotly_chart(fig_trend, use_container_width=True)
            else:
                st.info("No order_placed events in the current selection yet.")

        with right:
            st.subheader("Revenue by City")
            if not orders_df.empty:
                city_rev = (
                    orders_df.groupby("city", as_index=False)
                    .agg(order_count=("order_id", "count"), total_revenue=("total_amount", "sum"))
                    .sort_values("total_revenue", ascending=True)
                )
                fig_city = px.bar(
                    city_rev,
                    x="total_revenue",
                    y="city",
                    orientation="h",
                    text="order_count",
                    color="total_revenue",
                    color_continuous_scale="Tealgrn",
                    labels={"total_revenue": "Revenue (₹)", "city": "City", "order_count": "Orders"},
                )
                fig_city.update_traces(texttemplate="%{text} orders", textposition="outside")
                fig_city.update_layout(
                    height=340,
                    margin={"l": 10, "r": 25, "t": 15, "b": 10},
                    coloraxis_showscale=False,
                )
                st.plotly_chart(fig_city, use_container_width=True)
            else:
                st.info("Waiting for city order metrics.")

        st.subheader("Event Type Distribution")
        event_counts = (
            filtered_events["event_type"]
            .value_counts()
            .rename_axis("event_type")
            .reset_index(name="count")
        )
        fig_events = px.bar(
            event_counts,
            x="event_type",
            y="count",
            color="count",
            color_continuous_scale="Blues",
            labels={"event_type": "Event Type", "count": "Count"},
        )
        fig_events.update_layout(
            height=300,
            margin={"l": 10, "r": 10, "t": 10, "b": 10},
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_events, use_container_width=True)

    # ------------------------------------------------------------
    # TAB 2: FUNNEL & COMMERCE
    # ------------------------------------------------------------
    with tab_funnel:
        f_left, f_right = st.columns([3, 2])

        with f_left:
            st.subheader("Customer Conversion Funnel")
            counts_by_type = filtered_events["event_type"].value_counts().to_dict()
            funnel_df = pd.DataFrame({
                "stage": FUNNEL_ORDER,
                "count": [int(counts_by_type.get(stage, 0)) for stage in FUNNEL_ORDER],
            })
            fig_funnel = go.Figure(
                go.Funnel(
                    y=funnel_df["stage"],
                    x=funnel_df["count"],
                    textinfo="value+percent initial",
                    marker={"color": ["#3b82f6", "#2563eb", "#0ea5e9", "#14b8a6", "#10b981", "#059669"]},
                )
            )
            fig_funnel.update_layout(height=360, margin={"l": 10, "r": 10, "t": 15, "b": 10})
            st.plotly_chart(fig_funnel, use_container_width=True)

        with f_right:
            st.subheader("Payment Methods")
            payments_df = filtered_events[filtered_events["payment_method"].notna()]
            if not payments_df.empty:
                pay_counts = (
                    payments_df["payment_method"]
                    .value_counts()
                    .rename_axis("payment_method")
                    .reset_index(name="count")
                )
                fig_pay = px.pie(
                    pay_counts,
                    names="payment_method",
                    values="count",
                    hole=0.45,
                    color_discrete_sequence=["#10b981", "#3b82f6", "#f59e0b"],
                )
                fig_pay.update_layout(height=360, margin={"l": 10, "r": 10, "t": 15, "b": 10})
                st.plotly_chart(fig_pay, use_container_width=True)
            else:
                st.info("No payment events yet in the current selection.")

        p_left, p_right = st.columns(2)

        with p_left:
            st.subheader("Top Products (Views & Cart Adds)")
            prod_events = filtered_events[
                filtered_events["event_type"].isin(["product_view", "add_to_cart"])
                & filtered_events["product_id"].notna()
            ]
            if not prod_events.empty:
                prod_summary = (
                    prod_events.groupby(["product_name", "event_type"], as_index=False)
                    .size()
                    .rename(columns={"size": "count"})
                )
                fig_prod = px.bar(
                    prod_summary,
                    x="product_name",
                    y="count",
                    color="event_type",
                    barmode="group",
                    color_discrete_map={"product_view": "#3b82f6", "add_to_cart": "#10b981"},
                    labels={"product_name": "Product", "count": "Events", "event_type": "Action"},
                )
                fig_prod.update_layout(height=320, margin={"l": 10, "r": 10, "t": 15, "b": 10})
                st.plotly_chart(fig_prod, use_container_width=True)
            else:
                st.info("No product interaction events yet.")

        with p_right:
            st.subheader("Post-Order & Friction Events")
            issues_df = pd.DataFrame({
                "event_type": ISSUE_EVENTS,
                "count": [int(counts_by_type.get(ev, 0)) for ev in ISSUE_EVENTS],
            })
            fig_issues = px.bar(
                issues_df,
                x="event_type",
                y="count",
                color="count",
                color_continuous_scale="OrRd",
                labels={"event_type": "Event Type", "count": "Count"},
            )
            fig_issues.update_layout(
                height=320,
                margin={"l": 10, "r": 10, "t": 15, "b": 10},
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig_issues, use_container_width=True)

    # ------------------------------------------------------------
    # TAB 3: ML & LIVE SCORES
    # ------------------------------------------------------------
    with tab_ml:
        if metrics_data:
            st.subheader(
                f"Trained Model Benchmark (Winner: {metrics_data.get('best_model', 'N/A')})"
            )
            st.caption(
                f"Trained on 100,000 events (80/20 temporal split) · Source: `{metrics_source.name}`"
            )
            m_left, m_right = st.columns([3, 2])

            with m_left:
                rows = []
                for model_name, vals in metrics_data.get("metrics", {}).items():
                    for metric_key in ("roc_auc", "pr_auc", "f1", "accuracy"):
                        rows.append({
                            "Model": model_name,
                            "Metric": metric_key.upper().replace("_", "-"),
                            "Score": vals.get(metric_key, 0.0),
                        })
                bench_df = pd.DataFrame(rows)
                fig_bench = px.bar(
                    bench_df,
                    x="Metric",
                    y="Score",
                    color="Model",
                    barmode="group",
                    text_auto=".3f",
                    range_y=[0.4, 0.9],
                    color_discrete_sequence=["#10b981", "#3b82f6", "#f59e0b"],
                )
                fig_bench.update_layout(height=340, margin={"l": 10, "r": 10, "t": 15, "b": 10})
                st.plotly_chart(fig_bench, use_container_width=True)

            with m_right:
                insight_title = (
                    "Top Feature Importances"
                    if metrics_data.get("insight_type") == "feature_importances"
                    else "Top Model Coefficients"
                )
                top_feats = metrics_data.get("top_features", {})
                feat_df = pd.DataFrame(
                    [{"feature": k, "value": v} for k, v in top_feats.items()]
                ).iloc[::-1]
                fig_feat = px.bar(
                    feat_df,
                    x="value",
                    y="feature",
                    orientation="h",
                    color="value",
                    color_continuous_scale="RdYlGn",
                    title=insight_title,
                    labels={"value": "Weight / Importance", "feature": "Feature"},
                )
                fig_feat.update_layout(
                    height=340,
                    margin={"l": 10, "r": 10, "t": 35, "b": 10},
                    coloraxis_showscale=False,
                )
                st.plotly_chart(fig_feat, use_container_width=True)
        else:
            st.warning("No model metrics file found (`models/metrics.json` or `dashboard/model_metrics.json`).")

        st.markdown("---")
        st.subheader("Real-Time Customer Propensity Scores")
        if not filtered_scores.empty:
            s1, s2 = st.columns([2, 3])
            with s1:
                tier_counts = (
                    filtered_scores["propensity_tier"]
                    .value_counts()
                    .reindex(["high", "medium", "low"], fill_value=0)
                    .rename_axis("tier")
                    .reset_index(name="customers")
                )
                fig_tier = px.pie(
                    tier_counts,
                    names="tier",
                    values="customers",
                    color="tier",
                    color_discrete_map=TIER_COLORS,
                    hole=0.45,
                    title="Propensity Tier Split",
                )
                fig_tier.update_layout(height=300, margin={"l": 10, "r": 10, "t": 35, "b": 10})
                st.plotly_chart(fig_tier, use_container_width=True)

            with s2:
                fig_hist = px.histogram(
                    filtered_scores,
                    x="purchase_probability",
                    nbins=20,
                    color="propensity_tier",
                    color_discrete_map=TIER_COLORS,
                    title="Purchase Probability Distribution",
                    labels={"purchase_probability": "Predicted Purchase Probability"},
                )
                fig_hist.update_layout(height=300, margin={"l": 10, "r": 10, "t": 35, "b": 10})
                st.plotly_chart(fig_hist, use_container_width=True)

            tc1, tc2 = st.columns([2, 2])
            tier_filter = tc1.multiselect(
                "Filter by Propensity Tier",
                ["high", "medium", "low"],
                default=["high", "medium", "low"],
            )
            search_customer = tc2.text_input("Search Customer ID (e.g. C1042)", "").strip().upper()

            display_scores = filtered_scores[filtered_scores["propensity_tier"].isin(tier_filter)]
            if search_customer:
                display_scores = display_scores[
                    display_scores["customer_id"].str.contains(search_customer, na=False)
                ]

            st.dataframe(
                display_scores[
                    [
                        "customer_id",
                        "city",
                        "previous_orders",
                        "total_spending",
                        "purchase_probability",
                        "propensity_tier",
                        "scored_at",
                    ]
                ].head(100),
                use_container_width=True,
                hide_index=True,
            )

            csv_bytes = display_scores.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Scored Customers (CSV)",
                data=csv_bytes,
                file_name="customer_propensity_scores.csv",
                mime="text/csv",
            )
        else:
            st.info(
                "No live `customer_scores` Parquet files found yet. "
                "Start `spark/spark_ml_scoring.py` or switch Data Source to **Demo Snapshot (Cloud)**."
            )

    # ------------------------------------------------------------
    # TAB 4: PIPELINE HEALTH
    # ------------------------------------------------------------
    with tab_health:
        st.subheader("Streaming Sink Health (Local Parquet Output)")
        sink_cols = st.columns(4)
        for col_ui, sink_name in zip(sink_cols, ["events", "orders_by_city", "customer_scores", "dead_letter"]):
            stats = scan_sink_stats(sink_name)
            with col_ui:
                status_text = "Active" if stats["files"] > 0 else "Empty / Not Started"
                st.metric(sink_name, status_text, f"{stats['files']} files · {stats['size_kb']} KB")
                if stats["last_updated"]:
                    st.caption(f"Last write: {stats['last_updated'].strftime('%Y-%m-%d %H:%M:%S')}")

        st.markdown("---")
        st.subheader("End-to-End Architecture")
        st.markdown(
            """
            1. **Event Simulator (`producer/event_generator.py`)**: Stateful customer lifecycle simulator with `purchase_propensity`, bounded memory, and reproducible seeding.
            2. **Kafka Producer (`producer/kafka_producer.py`)**: Streams JSON events keyed by `customer_id` into Apache Kafka (KRaft mode).
            3. **Spark Structured Streaming (`spark/spark_streaming.py`)**: Validates schemas, routes malformed JSON to `dead_letter`, writes date-partitioned Parquet events, and computes watermarked sliding-window city metrics.
            4. **ML Training Pipeline (`ml/train_model.py`)**: Compares Logistic Regression, Random Forest, and GBTClassifier on an 80/20 temporal split with Laplace-smoothed behavioral ratios and saves the best `PipelineModel`.
            5. **Real-Time Scoring (`spark/spark_ml_scoring.py`)**: Scores live Kafka micro-batches against the saved `PipelineModel` + historical baseline and outputs customer `purchase_probability` & propensity tiers.
            6. **Dashboard (`dashboard/app.py`)**: Dual-mode Streamlit UI supporting live local Parquet monitoring and a cloud-deployable demo snapshot.
            """
        )

    if use_live and refresh_choice != "Off":
        seconds = int(refresh_choice.rstrip("s"))
        time.sleep(seconds)
        st.rerun()


if __name__ == "__main__":
    main()
