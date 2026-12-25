import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "producer"))

from event_generator import EventGenerator, generate_event  # noqa: E402
from historical_data_generator import generate_historical_data  # noqa: E402


EXPECTED_FIELDS = {
    "event_id",
    "timestamp",
    "customer_id",
    "event_type",
    "order_id",
    "product_id",
    "quantity",
    "unit_price",
    "total_amount",
    "payment_method",
    "payment_attempts",
    "city",
    "items",
}


class TestEventGenerator(unittest.TestCase):
    def test_event_schema_and_module_compat(self):
        event = generate_event()
        self.assertEqual(set(event.keys()), EXPECTED_FIELDS)
        # Validate ISO timestamp parses cleanly.
        datetime.fromisoformat(event["timestamp"])

    def test_seed_reproducibility(self):
        g1 = EventGenerator(seed=123)
        g2 = EventGenerator(seed=123)
        fixed_ts = "2026-01-01T00:00:00"
        events1 = [g1.generate_event(timestamp=fixed_ts) for _ in range(200)]
        events2 = [g2.generate_event(timestamp=fixed_ts) for _ in range(200)]
        self.assertEqual(events1, events2)

    def test_lifecycle_invariants(self):
        gen = EventGenerator(seed=42, customer_ids=[f"C{i}" for i in range(1, 21)])
        order_history = {}
        for _ in range(5000):
            ev = gen.generate_event(timestamp="2026-01-01T12:00:00")
            etype = ev["event_type"]
            oid = ev["order_id"]

            if etype == "order_placed":
                self.assertIsNotNone(oid)
                self.assertGreater(ev["total_amount"], 0)
                self.assertTrue(ev["items"])
                self.assertNotIn(oid, order_history)
                order_history[oid] = "awaiting_payment"
            elif etype == "payment_success":
                self.assertIn(order_history[oid], {"awaiting_payment", "payment_failed"})
                self.assertIsNotNone(ev["payment_method"])
                order_history[oid] = "paid"
            elif etype == "payment_failed":
                self.assertIn(order_history[oid], {"awaiting_payment", "payment_failed"})
                self.assertLessEqual(ev["payment_attempts"], 3)
                order_history[oid] = "cancelled" if ev["payment_attempts"] >= 3 else "payment_failed"
            elif etype == "order_packed":
                self.assertEqual(order_history[oid], "paid")
                order_history[oid] = "packed"
            elif etype == "order_shipped":
                self.assertEqual(order_history[oid], "packed")
                order_history[oid] = "shipped"
            elif etype == "order_delivered":
                self.assertEqual(order_history[oid], "shipped")
                order_history[oid] = "delivered"
            elif etype == "order_cancelled":
                self.assertIn(order_history[oid], {"awaiting_payment", "payment_failed"})
                order_history[oid] = "cancelled"
            elif etype == "complaint":
                self.assertIn(order_history[oid], {"paid", "packed", "shipped", "delivered"})
            elif etype == "return_requested":
                self.assertEqual(order_history[oid], "delivered")
                order_history[oid] = "return_requested"
            elif etype == "refund_processed":
                self.assertEqual(order_history[oid], "return_requested")
                order_history[oid] = "refunded"

    def test_memory_pruning_caps_terminal_orders(self):
        gen = EventGenerator(
            seed=7,
            customer_ids=[f"C{i}" for i in range(1, 11)],
            max_orders_in_memory=25,
        )
        for _ in range(4000):
            gen.generate_event(timestamp="2026-01-01T12:00:00")
        # Orders can exceed cap only if all remaining orders are non-terminal.
        terminal_count = sum(
            1
            for o in gen.orders.values()
            if o["status"] in {"cancelled", "refunded", "delivered"}
        )
        self.assertLessEqual(terminal_count, 25)

    def test_historical_data_generator_monotonic_timestamps(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "events.jsonl"
            generate_historical_data(
                num_events=250,
                output_file=out_path,
                seed=99,
                days=30,
                start_time="2026-01-01T00:00:00",
            )
            lines = out_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 250)
            timestamps = [datetime.fromisoformat(json.loads(line)["timestamp"]) for line in lines]
            for prev, curr in zip(timestamps, timestamps[1:]):
                self.assertLess(prev, curr)
            span_days = (timestamps[-1] - timestamps[0]).total_seconds() / 86400
            self.assertGreater(span_days, 20)


if __name__ == "__main__":
    unittest.main()
