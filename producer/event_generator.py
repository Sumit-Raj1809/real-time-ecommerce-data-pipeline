import json
import time
import random
from datetime import datetime


# ============================================================
# 1. CUSTOMER DATA
# ============================================================

customer_ids = [
    "C1001",
    "C1002",
    "C1003",
    "C1004",
    "C1005"
]

cities = [
    "Delhi",
    "Mumbai",
    "Bangalore",
    "Kolkata",
    "Hyderabad"
]

# Each customer gets one fixed city.
customer_profiles = {
    customer_id: {
        "city": random.choice(cities)
    }
    for customer_id in customer_ids
}


# ============================================================
# 2. PRODUCT CATALOG
# ============================================================

products = {
    "P101": {
        "name": "Wireless Mouse",
        "category": "Electronics",
        "price": 799
    },

    "P102": {
        "name": "Keyboard",
        "category": "Electronics",
        "price": 1499
    },

    "P103": {
        "name": "Headphones",
        "category": "Audio",
        "price": 1999
    },

    "P104": {
        "name": "Backpack",
        "category": "Fashion",
        "price": 1299
    },

    "P105": {
        "name": "Water Bottle",
        "category": "Lifestyle",
        "price": 499
    }
}

product_ids = list(products.keys())


# ============================================================
# 3. PAYMENT METHODS
# ============================================================

payment_methods = [
    "UPI",
    "Credit Card",
    "Debit Card"
]


# ============================================================
# 4. STATE
# ============================================================

# Cart:
#
# {
#     "C1001": {
#         "P101": 2,
#         "P103": 1
#     }
# }
#
# Meaning:
# C1001 has:
# P101 -> 2 pieces
# P103 -> 1 piece

cart = {}


# Orders:
#
# {
#     "O5001": {
#         "customer_id": "C1001",
#         "items": [
#             {
#                 "product_id": "P101",
#                 "quantity": 2,
#                 "unit_price": 799,
#                 "line_total": 1598
#             }
#         ],
#         "total_amount": 1598,
#         "status": "awaiting_payment",
#         "payment_method": None
#     }
# }

orders = {}


# ============================================================
# 5. ID COUNTERS
# ============================================================

event_number = 1001
order_number = 5001


# ============================================================
# 6. EVENT WEIGHTS
# ============================================================

# Higher number = more likely to be selected
event_weights = {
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
    "refund_processed": 1
}


# ============================================================
# 7. HELPER FUNCTION:
#    GET CUSTOMER ORDERS
# ============================================================

def get_customer_orders(customer_id, allowed_statuses):
    """
    Return order IDs belonging to the customer
    whose current status is one of the allowed statuses.
    """

    return [
        order_id
        for order_id, order in orders.items()
        if order["customer_id"] == customer_id
        and order["status"] in allowed_statuses
    ]


# ============================================================
# 8. HELPER FUNCTION:
#    CREATE ORDER FROM CART
# ============================================================

def create_order_from_cart(customer_id):
    """
    Convert the customer's complete cart into one order.
    """

    global order_number

    cart_items = cart[customer_id]

    items = []
    total_amount = 0

    for product_id, quantity in cart_items.items():

        unit_price = products[product_id]["price"]

        line_total = unit_price * quantity

        items.append({
            "product_id": product_id,
            "quantity": quantity,
            "unit_price": unit_price,
            "line_total": line_total
        })

        total_amount += line_total

    order_id = f"O{order_number}"

    orders[order_id] = {
        "customer_id": customer_id,
        "items": items,
        "total_amount": total_amount,
        "status": "awaiting_payment",
        "payment_method": None,
        "payment_attempts": 0
    }

    # Customer checked out.
    # Empty the cart.
    cart[customer_id] = {}

    order_number += 1

    return order_id


# ============================================================
# 9. HELPER FUNCTION:
#    CHOOSE ONLY VALID EVENTS
# ============================================================

def choose_event_type(customer_id):

    eligible_events = []
    weights = []

    # --------------------------------------------------------
    # Events that are generally possible
    # --------------------------------------------------------

    eligible_events.extend([
        "login",
        "product_view",
        "add_to_cart"
    ])

    weights.extend([
        event_weights["login"],
        event_weights["product_view"],
        event_weights["add_to_cart"]
    ])


    # --------------------------------------------------------
    # Remove from cart
    # Only possible if cart contains something
    # --------------------------------------------------------

    if customer_id in cart and cart[customer_id]:

        eligible_events.append("remove_from_cart")
        weights.append(event_weights["remove_from_cart"])


    # --------------------------------------------------------
    # Order placed
    # Only possible if cart contains something
    # --------------------------------------------------------

    if customer_id in cart and cart[customer_id]:

        eligible_events.append("order_placed")
        weights.append(event_weights["order_placed"])


    # --------------------------------------------------------
    # Payment
    # Only possible when an order is waiting for payment
    # or previously failed
    # --------------------------------------------------------

    payment_orders = get_customer_orders(
        customer_id,
        {"awaiting_payment", "payment_failed"}
    )

    if payment_orders:

        eligible_events.extend([
            "payment_success",
            "payment_failed"
        ])

        weights.extend([
            event_weights["payment_success"],
            event_weights["payment_failed"]
        ])


    # --------------------------------------------------------
    # Order packed
    # Only after successful payment
    # --------------------------------------------------------

    packed_orders = get_customer_orders(
        customer_id,
        {"paid"}
    )

    if packed_orders:

        eligible_events.append("order_packed")
        weights.append(event_weights["order_packed"])


    # --------------------------------------------------------
    # Order shipped
    # Only after packing
    # --------------------------------------------------------

    shipped_orders = get_customer_orders(
        customer_id,
        {"packed"}
    )

    if shipped_orders:

        eligible_events.append("order_shipped")
        weights.append(event_weights["order_shipped"])


    # --------------------------------------------------------
    # Order delivered
    # Only after shipping
    # --------------------------------------------------------

    delivered_orders = get_customer_orders(
        customer_id,
        {"shipped"}
    )

    if delivered_orders:

        eligible_events.append("order_delivered")
        weights.append(event_weights["order_delivered"])


    # --------------------------------------------------------
    # Cancellation
    # Allowed before shipping
    # --------------------------------------------------------

    cancellable_orders = get_customer_orders(
        customer_id,
        {
            "awaiting_payment",
            "payment_failed"
        }
    )

    if cancellable_orders:

        eligible_events.append("order_cancelled")
        weights.append(event_weights["order_cancelled"])


    # --------------------------------------------------------
    # Complaint
    # Only after an order exists
    # --------------------------------------------------------

    complaint_orders = get_customer_orders(
        customer_id,
        {
            "paid",
            "packed",
            "shipped",
            "delivered"
        }
    )

    if complaint_orders:

        eligible_events.append("complaint")
        weights.append(event_weights["complaint"])


    # --------------------------------------------------------
    # Return
    # Only after delivery
    # --------------------------------------------------------

    return_orders = get_customer_orders(
        customer_id,
        {"delivered"}
    )

    if return_orders:

        eligible_events.append("return_requested")
        weights.append(event_weights["return_requested"])


    # --------------------------------------------------------
    # Refund
    # Only after return request
    # --------------------------------------------------------

    refund_orders = get_customer_orders(
        customer_id,
        {"return_requested"}
    )

    if refund_orders:

        eligible_events.append("refund_processed")
        weights.append(event_weights["refund_processed"])


    # Randomly select from valid events
    return random.choices(
        eligible_events,
        weights=weights,
        k=1
    )[0]


# ============================================================
# 10. MAIN EVENT LOOP
# ============================================================

while True:

    # --------------------------------------------------------
    # Select customer
    # --------------------------------------------------------

    customer_id = random.choice(customer_ids)

    # --------------------------------------------------------
    # Select an event that is valid for current state
    # --------------------------------------------------------

    event_type = choose_event_type(customer_id)

    # Customer always stays in the same city.
    city = customer_profiles[customer_id]["city"]


    # --------------------------------------------------------
    # Default values
    # --------------------------------------------------------

    order_id = None
    product_id = None
    quantity = None
    unit_price = None
    total_amount = None
    payment_method = None
    items = None


    # ========================================================
    # LOGIN
    # ========================================================

    if event_type == "login":

        pass


    # ========================================================
    # PRODUCT VIEW
    # ========================================================

    elif event_type == "product_view":

        product_id = random.choice(product_ids)

        unit_price = products[product_id]["price"]


    # ========================================================
    # ADD TO CART
    # ========================================================

    elif event_type == "add_to_cart":

        product_id = random.choice(product_ids)

        quantity = random.randint(1, 5)

        unit_price = products[product_id]["price"]

        # Create customer's cart if it doesn't exist.
        if customer_id not in cart:
            cart[customer_id] = {}

        # Product already exists in cart.
        if product_id in cart[customer_id]:

            cart[customer_id][product_id] += quantity

        # Product is being added for the first time.
        else:

            cart[customer_id][product_id] = quantity


    # ========================================================
    # REMOVE FROM CART
    # ========================================================

    elif event_type == "remove_from_cart":

        # Choose a product that actually exists
        # in the customer's cart.
        product_id = random.choice(
            list(cart[customer_id].keys())
        )

        # Current quantity in cart.
        max_quantity = cart[customer_id][product_id]

        # Remove between 1 and current quantity.
        quantity = random.randint(1, max_quantity)

        unit_price = products[product_id]["price"]

        # Reduce cart quantity.
        cart[customer_id][product_id] -= quantity

        # If nothing remains, remove the product completely.
        if cart[customer_id][product_id] == 0:

            del cart[customer_id][product_id]


    # ========================================================
    # ORDER PLACED
    # ========================================================

    elif event_type == "order_placed":

        order_id = create_order_from_cart(customer_id)

        order = orders[order_id]

        total_amount = order["total_amount"]

        items = order["items"]


    # ========================================================
    # PAYMENT SUCCESS / FAILURE
    # ========================================================

    elif event_type in ["payment_success", "payment_failed"]:

        payment_orders = get_customer_orders(
            customer_id,
            {
                "awaiting_payment",
                "payment_failed"
            }
        )

        order_id = random.choice(payment_orders)

        order = orders[order_id]

        total_amount = order["total_amount"]

        payment_method = random.choice(payment_methods)

        order["payment_method"] = payment_method

        order["payment_attempts"] += 1

        if event_type == "payment_success":

            order["status"] = "paid"

        else:

            if order["payment_attempts"] >= 3:

                order["status"] = "cancelled"

            else:

                order["status"] = "payment_failed"

        # ========================================================
        # ORDER PACKED
        # ========================================================

    elif event_type == "order_packed":

        order_id = random.choice(
            get_customer_orders(customer_id, {"paid"})
        )

        orders[order_id]["status"] = "packed"

        total_amount = orders[order_id]["total_amount"]


    # ========================================================
    # ORDER SHIPPED
    # ========================================================

    elif event_type == "order_shipped":

        order_id = random.choice(
            get_customer_orders(customer_id, {"packed"})
        )

        orders[order_id]["status"] = "shipped"

        total_amount = orders[order_id]["total_amount"]


    # ========================================================
    # ORDER DELIVERED
    # ========================================================

    elif event_type == "order_delivered":

        order_id = random.choice(
            get_customer_orders(customer_id, {"shipped"})
        )

        orders[order_id]["status"] = "delivered"

        total_amount = orders[order_id]["total_amount"]


    # ========================================================
    # ORDER CANCELLED
    # ========================================================

    elif event_type == "order_cancelled":

        order_id = random.choice(
            get_customer_orders(
                customer_id,
                {
                    "awaiting_payment",
                    "payment_failed"
                }
            )
        )

        orders[order_id]["status"] = "cancelled"

        total_amount = orders[order_id]["total_amount"]


    # ========================================================
    # COMPLAINT
    # ========================================================

    elif event_type == "complaint":

        complaint_orders = get_customer_orders(
            customer_id,
            {
                "paid",
                "packed",
                "shipped",
                "delivered"
            }
        )

        order_id = random.choice(complaint_orders)

        order = orders[order_id]

        total_amount = order["total_amount"]

        selected_item = random.choice(order["items"])

        product_id = selected_item["product_id"]

        quantity = 1


    # ========================================================
    # RETURN REQUESTED
    # ========================================================

    elif event_type == "return_requested":

        order_id = random.choice(
            get_customer_orders(customer_id, {"delivered"})
        )

        orders[order_id]["status"] = "return_requested"

        total_amount = orders[order_id]["total_amount"]


    # ========================================================
    # REFUND PROCESSED
    # ========================================================

    elif event_type == "refund_processed":

        order_id = random.choice(
            get_customer_orders(customer_id, {"return_requested"})
        )

        orders[order_id]["status"] = "refunded"

        total_amount = orders[order_id]["total_amount"]


    # ========================================================
    # FINAL EVENT JSON
    # ========================================================
    payment_attempts = None
    if order_id is not None and order_id in orders:
        payment_attempts = orders[order_id]["payment_attempts"]

    event = {
        "event_id": f"E{event_number}",
        "timestamp": datetime.now().isoformat(),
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
        "items": items
    }


    # ========================================================
    # OUTPUT
    # ========================================================

    print(json.dumps(event, indent=2))


    # ========================================================
    # NEXT EVENT
    # ========================================================

    event_number += 1

    time.sleep(2)