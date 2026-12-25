import random
from collections import OrderedDict
from datetime import datetime


DEFAULT_CUSTOMER_IDS = [f"C{i}" for i in range(1001, 2001)]

DEFAULT_CITIES = [
    "Delhi",
    "Mumbai",
    "Bangalore",
    "Kolkata",
    "Hyderabad",
]

DEFAULT_PRODUCTS = {
    "P101": {"name": "Wireless Mouse", "category": "Electronics", "price": 799},
    "P102": {"name": "Keyboard", "category": "Electronics", "price": 1499},
    "P103": {"name": "Headphones", "category": "Audio", "price": 1999},
    "P104": {"name": "Backpack", "category": "Fashion", "price": 1299},
    "P105": {"name": "Water Bottle", "category": "Lifestyle", "price": 499},
}

DEFAULT_PAYMENT_METHODS = [
    "UPI",
    "Credit Card",
    "Debit Card",
]

EVENT_WEIGHTS = {
    "login": 3,
    "product_view": 5,
    "add_to_cart": 4,
    "remove_from_cart": 1,
    "order_placed": 3,
    "payment_success": 3,
    "payment_failed": 1,
    "order_packed": 2,
    "order_shipped": 2,
    "order_delivered": 2,
    "order_cancelled": 1,
    "complaint": 1,
    "return_requested": 1,
    "refund_processed": 1,
}

TERMINAL_FINAL_STATUSES = {"cancelled", "refunded"}
TERMINAL_RETAINABLE_STATUSES = {"delivered"}
MAX_PAYMENT_ATTEMPTS = 3


class EventGenerator:
    """Stateful e-commerce event simulator with reproducible seeding and bounded memory."""

    def __init__(
        self,
        seed=None,
        customer_ids=None,
        cities=None,
        products=None,
        payment_methods=None,
        max_orders_in_memory=50000,
    ):
        self._rng = random.Random(seed)
        self.customer_ids = list(customer_ids or DEFAULT_CUSTOMER_IDS)
        self.cities = list(cities or DEFAULT_CITIES)
        self.products = dict(products or DEFAULT_PRODUCTS)
        self.product_ids = list(self.products.keys())
        self.payment_methods = list(payment_methods or DEFAULT_PAYMENT_METHODS)
        self.max_orders_in_memory = max_orders_in_memory

        self.customer_profiles = {
            customer_id: {
                "city": self._rng.choice(self.cities),
                "purchase_propensity": self._rng.uniform(0.05, 0.8),
            }
            for customer_id in self.customer_ids
        }

        self.cart = {}
        self.orders = OrderedDict()
        self.customer_orders = {cid: set() for cid in self.customer_ids}
        self.event_number = 1001
        self.order_number = 5001

    def get_customer_orders(self, customer_id, allowed_statuses):
        """Return order IDs for a customer matching any allowed status."""
        order_ids = self.customer_orders.get(customer_id, ())
        return [
            order_id
            for order_id in order_ids
            if order_id in self.orders
            and self.orders[order_id]["status"] in allowed_statuses
        ]

    def _prune_orders_if_needed(self):
        """Evict oldest terminal orders so long-running streaming stays memory-bounded."""
        if self.max_orders_in_memory is None or len(self.orders) <= self.max_orders_in_memory:
            return

        # First evict strictly terminal orders (cancelled / refunded).
        to_remove = []
        excess = len(self.orders) - self.max_orders_in_memory
        for order_id, order in self.orders.items():
            if order["status"] in TERMINAL_FINAL_STATUSES:
                to_remove.append(order_id)
                if len(to_remove) >= excess:
                    break

        # If still over cap, evict oldest delivered orders.
        if len(to_remove) < excess:
            for order_id, order in self.orders.items():
                if order["status"] in TERMINAL_RETAINABLE_STATUSES:
                    to_remove.append(order_id)
                    if len(to_remove) >= excess:
                        break

        for order_id in to_remove:
            order = self.orders.pop(order_id, None)
            if order:
                self.customer_orders[order["customer_id"]].discard(order_id)

    def create_order_from_cart(self, customer_id):
        """Convert the customer's current cart into a single order."""
        cart_items = self.cart[customer_id]

        items = []
        total_amount = 0
        for product_id, quantity in cart_items.items():
            unit_price = self.products[product_id]["price"]
            line_total = unit_price * quantity
            items.append({
                "product_id": product_id,
                "quantity": quantity,
                "unit_price": unit_price,
                "line_total": line_total,
            })
            total_amount += line_total

        order_id = f"O{self.order_number}"
        self.orders[order_id] = {
            "customer_id": customer_id,
            "items": items,
            "total_amount": total_amount,
            "status": "awaiting_payment",
            "payment_method": None,
            "payment_attempts": 0,
        }
        self.customer_orders[customer_id].add(order_id)
        self.cart[customer_id] = {}
        self.order_number += 1

        self._prune_orders_if_needed()
        return order_id

    def choose_event_type(self, customer_id):
        """Select a valid next event type for the customer based on state and propensity."""
        eligible_events = ["login", "product_view", "add_to_cart"]
        propensity = self.customer_profiles[customer_id]["purchase_propensity"]
        weights = [
            EVENT_WEIGHTS["login"],
            EVENT_WEIGHTS["product_view"],
            EVENT_WEIGHTS["add_to_cart"] * propensity,
        ]

        if self.cart.get(customer_id):
            eligible_events.extend(["remove_from_cart", "order_placed"])
            weights.extend([
                EVENT_WEIGHTS["remove_from_cart"],
                EVENT_WEIGHTS["order_placed"] * propensity,
            ])

        if self.get_customer_orders(customer_id, {"awaiting_payment", "payment_failed"}):
            eligible_events.extend(["payment_success", "payment_failed", "order_cancelled"])
            weights.extend([
                EVENT_WEIGHTS["payment_success"],
                EVENT_WEIGHTS["payment_failed"],
                EVENT_WEIGHTS["order_cancelled"],
            ])

        if self.get_customer_orders(customer_id, {"paid"}):
            eligible_events.append("order_packed")
            weights.append(EVENT_WEIGHTS["order_packed"])

        if self.get_customer_orders(customer_id, {"packed"}):
            eligible_events.append("order_shipped")
            weights.append(EVENT_WEIGHTS["order_shipped"])

        if self.get_customer_orders(customer_id, {"shipped"}):
            eligible_events.append("order_delivered")
            weights.append(EVENT_WEIGHTS["order_delivered"])

        if self.get_customer_orders(customer_id, {"paid", "packed", "shipped", "delivered"}):
            eligible_events.append("complaint")
            weights.append(EVENT_WEIGHTS["complaint"])

        if self.get_customer_orders(customer_id, {"delivered"}):
            eligible_events.append("return_requested")
            weights.append(EVENT_WEIGHTS["return_requested"])

        if self.get_customer_orders(customer_id, {"return_requested"}):
            eligible_events.append("refund_processed")
            weights.append(EVENT_WEIGHTS["refund_processed"])

        return self._rng.choices(eligible_events, weights=weights, k=1)[0]

    def generate_event(self, timestamp=None):
        """Generate a single valid e-commerce event."""
        customer_id = self._rng.choice(self.customer_ids)
        event_type = self.choose_event_type(customer_id)
        city = self.customer_profiles[customer_id]["city"]

        order_id = None
        product_id = None
        quantity = None
        unit_price = None
        total_amount = None
        payment_method = None
        payment_attempts = None
        items = None

        if event_type == "login":
            pass

        elif event_type == "product_view":
            product_id = self._rng.choice(self.product_ids)
            unit_price = self.products[product_id]["price"]

        elif event_type == "add_to_cart":
            product_id = self._rng.choice(self.product_ids)
            quantity = self._rng.randint(1, 5)
            unit_price = self.products[product_id]["price"]
            customer_cart = self.cart.setdefault(customer_id, {})
            customer_cart[product_id] = customer_cart.get(product_id, 0) + quantity

        elif event_type == "remove_from_cart":
            customer_cart = self.cart[customer_id]
            product_id = self._rng.choice(list(customer_cart.keys()))
            max_quantity = customer_cart[product_id]
            quantity = self._rng.randint(1, max_quantity)
            unit_price = self.products[product_id]["price"]
            customer_cart[product_id] -= quantity
            if customer_cart[product_id] == 0:
                del customer_cart[product_id]

        elif event_type == "order_placed":
            order_id = self.create_order_from_cart(customer_id)
            order = self.orders[order_id]
            total_amount = order["total_amount"]
            items = order["items"]
            payment_attempts = order["payment_attempts"]

        elif event_type in {"payment_success", "payment_failed"}:
            payment_orders = self.get_customer_orders(
                customer_id, {"awaiting_payment", "payment_failed"}
            )
            order_id = self._rng.choice(payment_orders)
            order = self.orders[order_id]
            total_amount = order["total_amount"]
            payment_method = self._rng.choice(self.payment_methods)
            order["payment_method"] = payment_method
            order["payment_attempts"] += 1
            payment_attempts = order["payment_attempts"]

            if event_type == "payment_success":
                order["status"] = "paid"
            elif order["payment_attempts"] >= MAX_PAYMENT_ATTEMPTS:
                # Auto-cancel order after max failed payment attempts.
                order["status"] = "cancelled"
            else:
                order["status"] = "payment_failed"

        elif event_type == "order_packed":
            order_id = self._rng.choice(self.get_customer_orders(customer_id, {"paid"}))
            order = self.orders[order_id]
            order["status"] = "packed"
            total_amount = order["total_amount"]
            payment_attempts = order["payment_attempts"]

        elif event_type == "order_shipped":
            order_id = self._rng.choice(self.get_customer_orders(customer_id, {"packed"}))
            order = self.orders[order_id]
            order["status"] = "shipped"
            total_amount = order["total_amount"]
            payment_attempts = order["payment_attempts"]

        elif event_type == "order_delivered":
            order_id = self._rng.choice(self.get_customer_orders(customer_id, {"shipped"}))
            order = self.orders[order_id]
            order["status"] = "delivered"
            total_amount = order["total_amount"]
            payment_attempts = order["payment_attempts"]

        elif event_type == "order_cancelled":
            order_id = self._rng.choice(
                self.get_customer_orders(customer_id, {"awaiting_payment", "payment_failed"})
            )
            order = self.orders[order_id]
            order["status"] = "cancelled"
            total_amount = order["total_amount"]
            payment_attempts = order["payment_attempts"]

        elif event_type == "complaint":
            order_id = self._rng.choice(
                self.get_customer_orders(
                    customer_id, {"paid", "packed", "shipped", "delivered"}
                )
            )
            order = self.orders[order_id]
            total_amount = order["total_amount"]
            selected_item = self._rng.choice(order["items"])
            product_id = selected_item["product_id"]
            quantity = 1
            payment_attempts = order["payment_attempts"]

        elif event_type == "return_requested":
            order_id = self._rng.choice(self.get_customer_orders(customer_id, {"delivered"}))
            order = self.orders[order_id]
            order["status"] = "return_requested"
            total_amount = order["total_amount"]
            payment_attempts = order["payment_attempts"]

        elif event_type == "refund_processed":
            order_id = self._rng.choice(
                self.get_customer_orders(customer_id, {"return_requested"})
            )
            order = self.orders[order_id]
            order["status"] = "refunded"
            total_amount = order["total_amount"]
            payment_attempts = order["payment_attempts"]

        if timestamp is None:
            timestamp_str = datetime.now().isoformat()
        elif isinstance(timestamp, datetime):
            timestamp_str = timestamp.isoformat()
        else:
            timestamp_str = str(timestamp)

        event = {
            "event_id": f"E{self.event_number}",
            "timestamp": timestamp_str,
            "customer_id": customer_id,
            "event_type": event_type,
            "order_id": order_id,
            "product_id": product_id,
            "quantity": quantity,
            "unit_price": unit_price,
            "total_amount": total_amount,
            "payment_method": payment_method,
            "payment_attempts": payment_attempts,
            "city": city,
            "items": items,
        }

        self.event_number += 1
        return event


# Module-level compatibility helpers for existing scripts.
_default_generator = EventGenerator()
customer_ids = _default_generator.customer_ids
cities = _default_generator.cities
customer_profiles = _default_generator.customer_profiles
products = _default_generator.products
product_ids = _default_generator.product_ids
payment_methods = _default_generator.payment_methods
cart = _default_generator.cart
orders = _default_generator.orders
event_weights = EVENT_WEIGHTS


def generate_event(timestamp=None):
    return _default_generator.generate_event(timestamp=timestamp)
