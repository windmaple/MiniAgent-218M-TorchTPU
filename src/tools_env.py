import ast
import datetime
import json
import math
import operator
import random
from typing import Any, Dict, List

# ============================================================
# 1. Deterministic World Databases
# ============================================================

WEATHER_DB = {
    "tokyo": {"city": "Tokyo", "temp_c": 18, "condition": "Partly Cloudy", "humidity": 58, "wind_kph": 14},
    "new york": {"city": "New York", "temp_c": 12, "condition": "Sunny", "humidity": 45, "wind_kph": 19},
    "london": {"city": "London", "temp_c": 9, "condition": "Light Rain", "humidity": 82, "wind_kph": 22},
    "paris": {"city": "Paris", "temp_c": 14, "condition": "Overcast", "humidity": 67, "wind_kph": 15},
    "san francisco": {"city": "San Francisco", "temp_c": 16, "condition": "Foggy", "humidity": 76, "wind_kph": 24},
    "seattle": {"city": "Seattle", "temp_c": 11, "condition": "Rainy", "humidity": 85, "wind_kph": 18},
    "sydney": {"city": "Sydney", "temp_c": 25, "condition": "Clear", "humidity": 52, "wind_kph": 16},
    "singapore": {"city": "Singapore", "temp_c": 31, "condition": "Thunderstorms", "humidity": 84, "wind_kph": 11},
    "berlin": {"city": "Berlin", "temp_c": 7, "condition": "Cloudy", "humidity": 71, "wind_kph": 17},
    "toronto": {"city": "Toronto", "temp_c": 5, "condition": "Windy", "humidity": 55, "wind_kph": 28},
    "seoul": {"city": "Seoul", "temp_c": 13, "condition": "Clear", "humidity": 48, "wind_kph": 12},
    "dubai": {"city": "Dubai", "temp_c": 36, "condition": "Sunny", "humidity": 30, "wind_kph": 15},
    "chicago": {"city": "Chicago", "temp_c": 6, "condition": "Breezy", "humidity": 60, "wind_kph": 31},
    "miami": {"city": "Miami", "temp_c": 29, "condition": "Humid", "humidity": 79, "wind_kph": 14},
    "amsterdam": {"city": "Amsterdam", "temp_c": 10, "condition": "Drizzle", "humidity": 80, "wind_kph": 21},
    "boston": {"city": "Boston", "temp_c": 8, "condition": "Partly Cloudy", "humidity": 56, "wind_kph": 20},
    "austin": {"city": "Austin", "temp_c": 27, "condition": "Sunny", "humidity": 42, "wind_kph": 13},
    "zurich": {"city": "Zurich", "temp_c": 4, "condition": "Snow Showers", "humidity": 78, "wind_kph": 10},
    "madrid": {"city": "Madrid", "temp_c": 21, "condition": "Sunny", "humidity": 38, "wind_kph": 11},
    "bangkok": {"city": "Bangkok", "temp_c": 34, "condition": "Hot and Humid", "humidity": 74, "wind_kph": 9},
    "denver": {"city": "Denver", "temp_c": 15, "condition": "Clear", "humidity": 28, "wind_kph": 16},
    "osaka": {"city": "Osaka", "temp_c": 19, "condition": "Sunny", "humidity": 54, "wind_kph": 12},
    "munich": {"city": "Munich", "temp_c": 6, "condition": "Foggy", "humidity": 77, "wind_kph": 9},
    "vancouver": {"city": "Vancouver", "temp_c": 12, "condition": "Showers", "humidity": 83, "wind_kph": 15},
}

FX_RATES_USD = {
    "USD": 1.0,
    "EUR": 0.92,
    "GBP": 0.79,
    "JPY": 150.0,
    "CNY": 7.20,
    "CAD": 1.36,
    "AUD": 1.54,
    "CHF": 0.88,
    "INR": 83.5,
    "KRW": 1350.0,
}

PRODUCTS_DB = [
    {"id": "P101", "name": "AeroBuds Wireless Earbuds", "category": "electronics", "price_usd": 79.0, "rating": 4.4, "in_stock": True, "discount_pct": 10, "warranty_months": 12, "weight_g": 48},
    {"id": "P102", "name": "SoundWave Pro Headphones", "category": "electronics", "price_usd": 149.0, "rating": 4.7, "in_stock": True, "discount_pct": 15, "warranty_months": 24, "weight_g": 265},
    {"id": "P103", "name": "StudioMax Noise-Canceling Headphones", "category": "electronics", "price_usd": 249.0, "rating": 4.9, "in_stock": True, "discount_pct": 20, "warranty_months": 24, "weight_g": 290},
    {"id": "P104", "name": "PocketBeat Mini Headphones", "category": "electronics", "price_usd": 59.0, "rating": 4.1, "in_stock": False, "discount_pct": 0, "warranty_months": 12, "weight_g": 180},
    {"id": "P105", "name": "KeyCraft Mechanical Keyboard", "category": "electronics", "price_usd": 120.0, "rating": 4.8, "in_stock": True, "discount_pct": 10, "warranty_months": 24, "weight_g": 820},
    {"id": "P106", "name": "SlimType Wireless Keyboard", "category": "electronics", "price_usd": 45.0, "rating": 4.2, "in_stock": True, "discount_pct": 5, "warranty_months": 12, "weight_g": 410},
    {"id": "P107", "name": "GlidePro Ergonomic Mouse", "category": "electronics", "price_usd": 65.0, "rating": 4.6, "in_stock": True, "discount_pct": 10, "warranty_months": 24, "weight_g": 115},
    {"id": "P108", "name": "UltraView 27-inch Monitor", "category": "electronics", "price_usd": 320.0, "rating": 4.7, "in_stock": True, "discount_pct": 15, "warranty_months": 36, "weight_g": 5400},
    {"id": "P109", "name": "PowerBank 20000mAh Fast Charger", "category": "electronics", "price_usd": 48.0, "rating": 4.5, "in_stock": True, "discount_pct": 0, "warranty_months": 18, "weight_g": 360},
    {"id": "P110", "name": "Deep Learning Systems Handbook", "category": "books", "price_usd": 54.0, "rating": 4.8, "in_stock": True, "discount_pct": 10, "warranty_months": 0, "weight_g": 780},
    {"id": "P111", "name": "Algorithms and Data Structures Guide", "category": "books", "price_usd": 42.0, "rating": 4.6, "in_stock": True, "discount_pct": 5, "warranty_months": 0, "weight_g": 620},
    {"id": "P112", "name": "Practical Distributed Computing", "category": "books", "price_usd": 60.0, "rating": 4.7, "in_stock": False, "discount_pct": 0, "warranty_months": 0, "weight_g": 850},
    {"id": "P113", "name": "BrewMaster Pour-Over Coffee Maker", "category": "home", "price_usd": 68.0, "rating": 4.6, "in_stock": True, "discount_pct": 10, "warranty_months": 12, "weight_g": 940},
    {"id": "P114", "name": "QuietBreeze Desk Fan", "category": "home", "price_usd": 38.0, "rating": 4.3, "in_stock": True, "discount_pct": 0, "warranty_months": 12, "weight_g": 650},
    {"id": "P115", "name": "Lumina LED Desk Lamp", "category": "home", "price_usd": 52.0, "rating": 4.5, "in_stock": True, "discount_pct": 15, "warranty_months": 24, "weight_g": 1100},
    {"id": "P116", "name": "TrailRunner Hydration Backpack", "category": "sports", "price_usd": 85.0, "rating": 4.7, "in_stock": True, "discount_pct": 10, "warranty_months": 24, "weight_g": 520},
    {"id": "P117", "name": "FlexGrip Yoga Mat", "category": "sports", "price_usd": 36.0, "rating": 4.4, "in_stock": True, "discount_pct": 5, "warranty_months": 12, "weight_g": 1250},
    {"id": "P118", "name": "HydroFlask Insulated Water Bottle", "category": "sports", "price_usd": 32.0, "rating": 4.8, "in_stock": True, "discount_pct": 0, "warranty_months": 36, "weight_g": 340},
]

ORDERS_DB = {
    "ORD-1001": {"order_id": "ORD-1001", "status": "shipped", "items": [{"product_id": "P102", "qty": 1, "unit_price_usd": 149.0}], "total_usd": 149.0, "order_date": "2026-11-24", "eta_date": "2026-12-04", "carrier": "FastShip"},
    "ORD-1002": {"order_id": "ORD-1002", "status": "delivered", "items": [{"product_id": "P105", "qty": 2, "unit_price_usd": 120.0}], "total_usd": 240.0, "order_date": "2026-11-15", "eta_date": "2026-11-20", "carrier": "AirParcel"},
    "ORD-1003": {"order_id": "ORD-1003", "status": "processing", "items": [{"product_id": "P108", "qty": 1, "unit_price_usd": 320.0}, {"product_id": "P107", "qty": 1, "unit_price_usd": 65.0}], "total_usd": 385.0, "order_date": "2026-12-01", "eta_date": "2026-12-09", "carrier": "FastShip"},
    "ORD-1004": {"order_id": "ORD-1004", "status": "cancelled", "items": [{"product_id": "P110", "qty": 3, "unit_price_usd": 54.0}], "total_usd": 162.0, "order_date": "2026-11-28", "eta_date": None, "carrier": None},
    "ORD-1005": {"order_id": "ORD-1005", "status": "shipped", "items": [{"product_id": "P116", "qty": 2, "unit_price_usd": 85.0}, {"product_id": "P118", "qty": 2, "unit_price_usd": 32.0}], "total_usd": 234.0, "order_date": "2026-11-29", "eta_date": "2026-12-06", "carrier": "QuickPost"},
    "ORD-1006": {"order_id": "ORD-1006", "status": "delivered", "items": [{"product_id": "P113", "qty": 1, "unit_price_usd": 68.0}], "total_usd": 68.0, "order_date": "2026-11-10", "eta_date": "2026-11-14", "carrier": "QuickPost"},
}

CONTACTS_DB = [
    {"name": "Alice Chen", "email": "alice.chen@acme.io", "department": "ML Research", "timezone": "America/Los_Angeles", "city": "San Francisco"},
    {"name": "Bob Patel", "email": "bob.patel@acme.io", "department": "Infrastructure", "timezone": "Europe/London", "city": "London"},
    {"name": "Clara Morales", "email": "clara.morales@acme.io", "department": "Product", "timezone": "America/New_York", "city": "New York"},
    {"name": "David Kim", "email": "david.kim@acme.io", "department": "ML Research", "timezone": "Asia/Seoul", "city": "Seoul"},
    {"name": "Elena Rossi", "email": "elena.rossi@acme.io", "department": "Design", "timezone": "Europe/Paris", "city": "Paris"},
    {"name": "Frank Weber", "email": "frank.weber@acme.io", "department": "Security", "timezone": "Europe/Berlin", "city": "Berlin"},
    {"name": "Grace Lin", "email": "grace.lin@acme.io", "department": "Data Engineering", "timezone": "Asia/Singapore", "city": "Singapore"},
    {"name": "Henry Brooks", "email": "henry.brooks@acme.io", "department": "Infrastructure", "timezone": "America/Chicago", "city": "Chicago"},
]

CALENDAR_DB = {
    ("alice chen", "2026-12-03"): {"busy": ["09:00-10:00", "13:00-14:30"], "free": ["10:00-13:00", "14:30-17:00"]},
    ("bob patel", "2026-12-03"): {"busy": ["10:00-11:30", "15:00-16:00"], "free": ["09:00-10:00", "11:30-15:00", "16:00-17:00"]},
    ("clara morales", "2026-12-03"): {"busy": ["09:30-11:00", "14:00-15:00"], "free": ["11:00-14:00", "15:00-17:00"]},
    ("david kim", "2026-12-04"): {"busy": ["11:00-12:00", "15:00-16:30"], "free": ["09:00-11:00", "12:00-15:00"]},
    ("elena rossi", "2026-12-04"): {"busy": ["09:00-10:30", "13:30-15:00"], "free": ["10:30-13:30", "15:00-17:00"]},
    ("frank weber", "2026-12-05"): {"busy": ["10:00-12:00"], "free": ["09:00-10:00", "12:00-17:00"]},
}

# ============================================================
# 2. Tool Schemas
# ============================================================

ALL_TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "calculator": {
        "name": "calculator",
        "description": "Evaluate a mathematical expression safely (supports +, -, *, /, **, %, sqrt, abs, round, floor, ceil, sin, cos, log, pi).",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Math expression to evaluate, e.g. '(149 * 0.85) * 2'."}
            },
            "required": ["expression"],
        },
    },
    "unit_convert": {
        "name": "unit_convert",
        "description": "Convert a numeric value between units (length: m/km/cm/mi/ft/in, mass: kg/g/lb/oz, temp: c/f/k, speed: kph/mph/mps, data: b/kb/mb/gb/tb).",
        "parameters": {
            "type": "object",
            "properties": {
                "value": {"type": "number", "description": "Numeric value to convert."},
                "from_unit": {"type": "string", "description": "Source unit (e.g. 'km', 'lb', 'c')."},
                "to_unit": {"type": "string", "description": "Target unit (e.g. 'mi', 'kg', 'f')."},
            },
            "required": ["value", "from_unit", "to_unit"],
        },
    },
    "currency_convert": {
        "name": "currency_convert",
        "description": "Convert an amount from one currency to another using ISO codes (USD, EUR, GBP, JPY, CNY, CAD, AUD, CHF, INR, KRW).",
        "parameters": {
            "type": "object",
            "properties": {
                "amount": {"type": "number", "description": "Monetary amount to convert."},
                "from_currency": {"type": "string", "description": "Source 3-letter currency code."},
                "to_currency": {"type": "string", "description": "Target 3-letter currency code."},
            },
            "required": ["amount", "from_currency", "to_currency"],
        },
    },
    "date_diff": {
        "name": "date_diff",
        "description": "Compute the number of days between two ISO dates (YYYY-MM-DD).",
        "parameters": {
            "type": "object",
            "properties": {
                "start_date": {"type": "string", "description": "Start date in YYYY-MM-DD."},
                "end_date": {"type": "string", "description": "End date in YYYY-MM-DD."},
            },
            "required": ["start_date", "end_date"],
        },
    },
    "date_add": {
        "name": "date_add",
        "description": "Add or subtract a number of days from an ISO date (YYYY-MM-DD) and return the resulting date and weekday.",
        "parameters": {
            "type": "object",
            "properties": {
                "date": {"type": "string", "description": "Base date in YYYY-MM-DD."},
                "days": {"type": "integer", "description": "Number of days to add (can be negative)."},
            },
            "required": ["date", "days"],
        },
    },
    "get_weather": {
        "name": "get_weather",
        "description": "Get the current weather conditions (temperature in Celsius, condition, humidity, wind speed) for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name, e.g. 'Tokyo' or 'London'."}
            },
            "required": ["city"],
        },
    },
    "search_products": {
        "name": "search_products",
        "description": "Search the product catalog by keyword, optional category ('electronics', 'books', 'home', 'sports'), and optional max_price in USD.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search keyword (e.g. 'headphones', 'keyboard', 'coffee')."},
                "category": {"type": "string", "description": "Optional category filter."},
                "max_price": {"type": "number", "description": "Optional maximum price in USD."},
            },
            "required": ["query"],
        },
    },
    "get_product_details": {
        "name": "get_product_details",
        "description": "Get detailed specs, discount percentage, warranty, weight, and stock status for a product ID.",
        "parameters": {
            "type": "object",
            "properties": {
                "product_id": {"type": "string", "description": "Product ID, e.g. 'P102'."}
            },
            "required": ["product_id"],
        },
    },
    "lookup_order": {
        "name": "lookup_order",
        "description": "Look up status, items, total cost, order date, and estimated delivery date for an order ID.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order ID, e.g. 'ORD-1001'."}
            },
            "required": ["order_id"],
        },
    },
    "search_contacts": {
        "name": "search_contacts",
        "description": "Search the company directory by name, department, or city.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Person name, department, or city."}
            },
            "required": ["query"],
        },
    },
    "check_calendar": {
        "name": "check_calendar",
        "description": "Check a colleague's busy and free time slots on a specific date (YYYY-MM-DD).",
        "parameters": {
            "type": "object",
            "properties": {
                "person": {"type": "string", "description": "Full name of the colleague."},
                "date": {"type": "string", "description": "Date in YYYY-MM-DD format."},
            },
            "required": ["person", "date"],
        },
    },
    "create_calendar_event": {
        "name": "create_calendar_event",
        "description": "Schedule a calendar meeting with a title, date, start_time (HH:MM), duration_minutes, and attendees list.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Meeting title."},
                "date": {"type": "string", "description": "Date in YYYY-MM-DD."},
                "start_time": {"type": "string", "description": "Start time in HH:MM (24-hour)."},
                "duration_minutes": {"type": "integer", "description": "Duration in minutes."},
                "attendees": {"type": "array", "items": {"type": "string"}, "description": "List of attendee names or emails."},
            },
            "required": ["title", "date", "start_time", "duration_minutes", "attendees"],
        },
    },
}

# ============================================================
# 3. Safe Tool Executor
# ============================================================

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "pow": pow,
    "min": min,
    "max": max,
}
_SAFE_CONSTS = {"pi": math.pi, "e": math.e}


def safe_eval_math(expr: str) -> float:
    expr = str(expr).replace("^", "**").strip()
    if len(expr) > 200:
        raise ValueError("Expression too long")
    tree = ast.parse(expr, mode="eval")

    def _ev(node):
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            l, r = _ev(node.left), _ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(r) > 100:
                raise ValueError("Exponent too large")
            return _SAFE_OPS[type(node.op)](l, r)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
            args = [_ev(a) for a in node.args]
            if node.func.id == "round" and len(args) == 2:
                return float(round(float(args[0]), int(args[1])))
            return float(_SAFE_FUNCS[node.func.id](*args))
        raise ValueError(f"Unsupported syntax: {type(node).__name__}")

    val = float(_ev(tree))
    if not math.isfinite(val):
        raise ValueError("Non-finite result")
    return round(val, 6)


_UNIT_GROUPS = {
    "length": {"m": 1.0, "km": 1000.0, "cm": 0.01, "mm": 0.001, "mi": 1609.344, "ft": 0.3048, "in": 0.0254, "yd": 0.9144},
    "mass": {"kg": 1.0, "g": 0.001, "mg": 1e-6, "lb": 0.45359237, "oz": 0.028349523125},
    "speed": {"mps": 1.0, "kph": 1.0 / 3.6, "km/h": 1.0 / 3.6, "mph": 0.44704},
    "data": {"b": 1.0, "kb": 1024.0, "mb": 1024.0**2, "gb": 1024.0**3, "tb": 1024.0**4},
}


def _unit_convert(value: float, from_unit: str, to_unit: str) -> Dict[str, Any]:
    fu = from_unit.strip().lower().replace("°", "")
    tu = to_unit.strip().lower().replace("°", "")
    aliases = {
        "celsius": "c", "fahrenheit": "f", "kelvin": "k", "meters": "m", "meter": "m",
        "kilometers": "km", "miles": "mi", "mile": "mi", "feet": "ft", "foot": "ft",
        "inches": "in", "kilograms": "kg", "grams": "g", "pounds": "lb", "lbs": "lb",
        "ounces": "oz", "kmh": "kph",
    }
    fu = aliases.get(fu, fu)
    tu = aliases.get(tu, tu)
    if fu in ("c", "f", "k") and tu in ("c", "f", "k"):
        c = value if fu == "c" else ((value - 32.0) * 5.0 / 9.0 if fu == "f" else value - 273.15)
        out = c if tu == "c" else (c * 9.0 / 5.0 + 32.0 if tu == "f" else c + 273.15)
        return {"value": value, "from_unit": fu, "to_unit": tu, "result": round(out, 2)}
    for grp in _UNIT_GROUPS.values():
        if fu in grp and tu in grp:
            out = value * grp[fu] / grp[tu]
            return {"value": value, "from_unit": fu, "to_unit": tu, "result": round(out, 4)}
    return {"error": f"Cannot convert from '{from_unit}' to '{to_unit}'"}


def execute_tool(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    try:
        if name == "calculator":
            res = safe_eval_math(arguments["expression"])
            if abs(res - round(res)) < 1e-9:
                res = int(round(res))
            return {"expression": arguments["expression"], "result": res}

        if name == "unit_convert":
            return _unit_convert(float(arguments["value"]), str(arguments["from_unit"]), str(arguments["to_unit"]))

        if name == "currency_convert":
            amt = float(arguments["amount"])
            fc = str(arguments["from_currency"]).upper().strip()
            tc = str(arguments["to_currency"]).upper().strip()
            if fc not in FX_RATES_USD or tc not in FX_RATES_USD:
                return {"error": f"Unsupported currency: {fc} -> {tc}"}
            usd = amt / FX_RATES_USD[fc]
            out = round(usd * FX_RATES_USD[tc], 2)
            return {"amount": amt, "from_currency": fc, "to_currency": tc, "converted_amount": out}

        if name == "date_diff":
            d1 = datetime.date.fromisoformat(str(arguments["start_date"]).strip())
            d2 = datetime.date.fromisoformat(str(arguments["end_date"]).strip())
            diff = (d2 - d1).days
            return {"start_date": d1.isoformat(), "end_date": d2.isoformat(), "days": diff}

        if name == "date_add":
            d1 = datetime.date.fromisoformat(str(arguments["date"]).strip())
            days = int(arguments["days"])
            d2 = d1 + datetime.timedelta(days=days)
            return {"date": d1.isoformat(), "days_added": days, "result_date": d2.isoformat(), "weekday": d2.strftime("%A")}

        if name == "get_weather":
            city_key = str(arguments["city"]).strip().lower()
            if city_key in WEATHER_DB:
                return dict(WEATHER_DB[city_key])
            return {"error": f"Weather data not found for city '{arguments['city']}'"}

        if name == "search_products":
            q = str(arguments.get("query", "")).strip().lower()
            cat = arguments.get("category")
            cat = str(cat).strip().lower() if cat else None
            mp = float(arguments["max_price"]) if arguments.get("max_price") is not None else None
            matches = []
            for p in PRODUCTS_DB:
                if cat and p["category"] != cat:
                    continue
                if mp is not None and p["price_usd"] > mp:
                    continue
                if q and q not in p["name"].lower() and q not in p["category"].lower():
                    continue
                matches.append({
                    "id": p["id"], "name": p["name"], "category": p["category"],
                    "price_usd": p["price_usd"], "rating": p["rating"], "in_stock": p["in_stock"],
                })
            return {"results": matches, "count": len(matches)}

        if name == "get_product_details":
            pid = str(arguments["product_id"]).strip().upper()
            for p in PRODUCTS_DB:
                if p["id"] == pid:
                    return dict(p)
            return {"error": f"Product ID '{pid}' not found"}

        if name == "lookup_order":
            oid = str(arguments["order_id"]).strip().upper()
            if oid in ORDERS_DB:
                return dict(ORDERS_DB[oid])
            return {"error": f"Order '{oid}' not found"}

        if name == "search_contacts":
            q = str(arguments["query"]).strip().lower()
            hits = [
                c for c in CONTACTS_DB
                if q in c["name"].lower() or q in c["department"].lower() or q in c["city"].lower()
            ]
            return {"contacts": hits, "count": len(hits)}

        if name == "check_calendar":
            key = (str(arguments["person"]).strip().lower(), str(arguments["date"]).strip())
            if key in CALENDAR_DB:
                return {"person": arguments["person"], "date": key[1], **CALENDAR_DB[key]}
            return {"person": arguments["person"], "date": key[1], "busy": [], "free": ["09:00-17:00"]}

        if name == "create_calendar_event":
            title = str(arguments["title"]).strip()
            date = str(arguments["date"]).strip()
            start = str(arguments["start_time"]).strip()
            dur = int(arguments["duration_minutes"])
            att = arguments["attendees"]
            if not isinstance(att, list) or len(att) == 0:
                return {"error": "attendees must be a non-empty list"}
            return {
                "status": "confirmed",
                "event_id": f"EVT-{abs(hash((title, date, start))) % 9000 + 1000}",
                "title": title, "date": date, "start_time": start,
                "duration_minutes": dur, "attendees": att,
            }

        return {"error": f"Unknown tool '{name}'"}
    except Exception as e:
        return {"error": f"Tool execution error: {e}"}


# ============================================================
# 4. Synthetic Multi-Turn Agentic Trajectory & RL/Eval Generator
# ============================================================

def _pick_tools(rng: random.Random, required: List[str], total: int = 4) -> List[Dict[str, Any]]:
    names = list(dict.fromkeys(required))
    pool = [k for k in ALL_TOOL_SCHEMAS if k not in names]
    rng.shuffle(pool)
    while len(names) < min(total, len(ALL_TOOL_SCHEMAS)):
        names.append(pool.pop())
    rng.shuffle(names)
    return [ALL_TOOL_SCHEMAS[n] for n in names]


def _fmt_call(name: str, args: Dict[str, Any]) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': args}, ensure_ascii=False)}\n</tool_call>"


def _fmt_resp(resp: Dict[str, Any]) -> str:
    return f"<tool_response>\n{json.dumps(resp, ensure_ascii=False)}\n</tool_response>"


def _make_example_weather_compare(rng: random.Random, cities_pool: List[str], multi_turn: bool = False):
    c1, c2 = rng.sample(cities_pool, 2)
    w1, w2 = WEATHER_DB[c1], WEATHER_DB[c2]
    tools = _pick_tools(rng, ["get_weather", "unit_convert", "calculator"], total=4)
    convert_f = rng.random() < 0.55
    if convert_f:
        q = f"Compare the current weather in {w1['city']} and {w2['city']}, and convert the warmer city's temperature to Fahrenheit."
        warmer = w1 if w1["temp_c"] >= w2["temp_c"] else w2
        f_res = execute_tool("unit_convert", {"value": warmer["temp_c"], "from_unit": "c", "to_unit": "f"})
        diff = abs(w1["temp_c"] - w2["temp_c"])
        msgs = [
            {"role": "user", "content": q},
            {"role": "assistant", "content": f"<think>\nI need the current weather in {w1['city']} and {w2['city']} first, then I will convert the warmer temperature from Celsius to Fahrenheit.\n</think>\n{_fmt_call('get_weather', {'city': w1['city']})}\n{_fmt_call('get_weather', {'city': w2['city']})}"},
            {"role": "tool", "content": f"{_fmt_resp(w1)}\n{_fmt_resp(w2)}"},
            {"role": "assistant", "content": f"<think>\n{w1['city']} is {w1['temp_c']}°C ({w1['condition']}) and {w2['city']} is {w2['temp_c']}°C ({w2['condition']}). The warmer city is {warmer['city']} at {warmer['temp_c']}°C. Let me convert {warmer['temp_c']}°C to Fahrenheit.\n</think>\n{_fmt_call('unit_convert', {'value': warmer['temp_c'], 'from_unit': 'c', 'to_unit': 'f'})}"},
            {"role": "tool", "content": _fmt_resp(f_res)},
            {"role": "assistant", "content": f"<think>\n{warmer['temp_c']}°C equals {f_res['result']}°F, and the temperature difference is {diff}°C.\n</think>\n{w1['city']} is currently {w1['temp_c']}°C ({w1['condition']}) while {w2['city']} is {w2['temp_c']}°C ({w2['condition']}), a difference of {diff}°C. The warmer city is {warmer['city']} at {warmer['temp_c']}°C ({f_res['result']}°F)."},
        ]
        expected_nums = [f_res["result"]]
        expected_strs = [warmer["city"]]
        expected_tools = ["get_weather", "unit_convert"]
    else:
        q = f"What is the temperature difference in Celsius between {w1['city']} and {w2['city']}, and which city is warmer?"
        diff = abs(w1["temp_c"] - w2["temp_c"])
        warmer = w1 if w1["temp_c"] >= w2["temp_c"] else w2
        msgs = [
            {"role": "user", "content": q},
            {"role": "assistant", "content": f"<think>\nLet me check the current weather in both {w1['city']} and {w2['city']}.\n</think>\n{_fmt_call('get_weather', {'city': w1['city']})}\n{_fmt_call('get_weather', {'city': w2['city']})}"},
            {"role": "tool", "content": f"{_fmt_resp(w1)}\n{_fmt_resp(w2)}"},
            {"role": "assistant", "content": f"<think>\n{w1['city']} is {w1['temp_c']}°C and {w2['city']} is {w2['temp_c']}°C. The absolute difference is |{w1['temp_c']} - {w2['temp_c']}| = {diff}°C, and {warmer['city']} is warmer.\n</think>\n{warmer['city']} is warmer ({warmer['temp_c']}°C vs {min(w1['temp_c'], w2['temp_c'])}°C). The temperature difference between {w1['city']} and {w2['city']} is {diff}°C."},
        ]
        expected_nums = [diff]
        expected_strs = [warmer["city"]]
        expected_tools = ["get_weather"]

    if multi_turn:
        c3 = rng.choice([c for c in cities_pool if c not in (c1, c2)])
        w3 = WEATHER_DB[c3]
        f3 = execute_tool("unit_convert", {"value": w3["temp_c"], "from_unit": "c", "to_unit": "f"})
        msgs.extend([
            {"role": "user", "content": f"Thanks! What about {w3['city']} in Fahrenheit?"},
            {"role": "assistant", "content": f"<think>\nThe user wants the weather in {w3['city']} converted to Fahrenheit. Let me fetch {w3['city']}'s weather first.\n</think>\n{_fmt_call('get_weather', {'city': w3['city']})}"},
            {"role": "tool", "content": _fmt_resp(w3)},
            {"role": "assistant", "content": f"<think>\n{w3['city']} is {w3['temp_c']}°C. Now convert {w3['temp_c']}°C to Fahrenheit.\n</think>\n{_fmt_call('unit_convert', {'value': w3['temp_c'], 'from_unit': 'c', 'to_unit': 'f'})}"},
            {"role": "tool", "content": _fmt_resp(f3)},
            {"role": "assistant", "content": f"<think>\n{w3['city']} is {w3['temp_c']}°C ({f3['result']}°F) and {w3['condition']}.\n</think>\n{w3['city']} is currently {f3['result']}°F ({w3['temp_c']}°C) with {w3['condition'].lower()} conditions."},
        ])
    return {
        "category": "multi_step_weather",
        "tools": tools,
        "messages": msgs,
        "eval_meta": {"expected_tools": expected_tools, "expected_numbers": expected_nums, "expected_strings": expected_strs},
    }


def _make_example_product_checkout(rng: random.Random, multi_turn: bool = False):
    in_stock = [p for p in PRODUCTS_DB if p["in_stock"] and p["discount_pct"] > 0]
    p = rng.choice(in_stock)
    qty = rng.randint(2, 5)
    curr = rng.choice(["EUR", "GBP", "JPY", "CAD", "AUD"])
    tools = _pick_tools(rng, ["search_products", "get_product_details", "calculator", "currency_convert"], total=5)

    det_res = execute_tool("get_product_details", {"product_id": p["id"]})
    expr = f"{p['price_usd']} * (1 - {p['discount_pct']}/100) * {qty}"
    calc_res = execute_tool("calculator", {"expression": expr})
    total_usd = round(float(calc_res["result"]), 2)
    fx_res = execute_tool("currency_convert", {"amount": total_usd, "from_currency": "USD", "to_currency": curr})

    q = f"Look up details for product {p['id']} ({p['name']}), apply its discount for {qty} units, and convert the total cost to {curr}."
    msgs = [
        {"role": "user", "content": q},
        {"role": "assistant", "content": f"<think>\nFirst I should retrieve the full details for product {p['id']} to get its price and discount percentage.\n</think>\n{_fmt_call('get_product_details', {'product_id': p['id']})}"},
        {"role": "tool", "content": _fmt_resp(det_res)},
        {"role": "assistant", "content": f"<think>\n{p['name']} costs ${p['price_usd']} with a {p['discount_pct']}% discount. For {qty} units, let me compute the discounted USD total using the calculator.\n</think>\n{_fmt_call('calculator', {'expression': expr})}"},
        {"role": "tool", "content": _fmt_resp(calc_res)},
        {"role": "assistant", "content": f"<think>\nThe discounted total is ${total_usd} USD. Now let me convert ${total_usd} USD to {curr}.\n</think>\n{_fmt_call('currency_convert', {'amount': total_usd, 'from_currency': 'USD', 'to_currency': curr})}"},
        {"role": "tool", "content": _fmt_resp(fx_res)},
        {"role": "assistant", "content": f"<think>\nAll steps complete: {qty} units of {p['name']} after {p['discount_pct']}% discount cost ${total_usd} USD, which is {fx_res['converted_amount']} {curr}.\n</think>\nWith its {p['discount_pct']}% discount, {qty} units of {p['name']} ({p['id']}) come to ${total_usd} USD, which converts to **{fx_res['converted_amount']} {curr}**."},
    ]
    if multi_turn:
        wt_expr = f"{p['weight_g']} * {qty}"
        wt_calc = execute_tool("calculator", {"expression": wt_expr})
        wt_lb = execute_tool("unit_convert", {"value": wt_calc["result"], "from_unit": "g", "to_unit": "lb"})
        tools = _pick_tools(rng, ["get_product_details", "calculator", "currency_convert", "unit_convert"], total=5)
        msgs.extend([
            {"role": "user", "content": "How much would that shipment weigh in pounds?"},
            {"role": "assistant", "content": f"<think>\nEach unit weighs {p['weight_g']}g and there are {qty} units, so total weight is {p['weight_g']} * {qty} grams. Let me compute that and convert to pounds.\n</think>\n{_fmt_call('calculator', {'expression': wt_expr})}"},
            {"role": "tool", "content": _fmt_resp(wt_calc)},
            {"role": "assistant", "content": f"<think>\nTotal weight is {wt_calc['result']} grams. Now convert to pounds.\n</think>\n{_fmt_call('unit_convert', {'value': wt_calc['result'], 'from_unit': 'g', 'to_unit': 'lb'})}"},
            {"role": "tool", "content": _fmt_resp(wt_lb)},
            {"role": "assistant", "content": f"<think>\n{wt_calc['result']}g is {wt_lb['result']} lb.\n</think>\nThe total shipment of {qty} units weighs {wt_calc['result']} grams, or approximately **{wt_lb['result']} lb**."},
        ])
    return {
        "category": "multi_step_commerce",
        "tools": tools,
        "messages": msgs,
        "eval_meta": {"expected_tools": ["get_product_details", "calculator", "currency_convert"], "expected_numbers": [fx_res["converted_amount"]], "expected_strings": [curr]},
    }


def _make_example_order_delivery(rng: random.Random):
    shipped_ids = [oid for oid, o in ORDERS_DB.items() if o["eta_date"] is not None]
    oid = rng.choice(shipped_ids)
    order = ORDERS_DB[oid]
    tools = _pick_tools(rng, ["lookup_order", "date_diff", "currency_convert"], total=4)
    diff_res = execute_tool("date_diff", {"start_date": order["order_date"], "end_date": order["eta_date"]})

    q = f"Check order {oid} and tell me its status and how many days it takes from order date to estimated delivery."
    msgs = [
        {"role": "user", "content": q},
        {"role": "assistant", "content": f"<think>\nI need to look up order {oid} first to find its status, order date, and ETA date.\n</think>\n{_fmt_call('lookup_order', {'order_id': oid})}"},
        {"role": "tool", "content": _fmt_resp(order)},
        {"role": "assistant", "content": f"<think>\nOrder {oid} has status '{order['status']}', ordered on {order['order_date']} with ETA {order['eta_date']}. Let me compute the days between those dates.\n</think>\n{_fmt_call('date_diff', {'start_date': order['order_date'], 'end_date': order['eta_date']})}"},
        {"role": "tool", "content": _fmt_resp(diff_res)},
        {"role": "assistant", "content": f"<think>\nThe delivery window is {diff_res['days']} days.\n</think>\nOrder {oid} is currently **{order['status']}** (via {order['carrier']}). It was placed on {order['order_date']} with an ETA of {order['eta_date']}, which is **{diff_res['days']} days**."},
    ]
    return {
        "category": "multi_step_order",
        "tools": tools,
        "messages": msgs,
        "eval_meta": {"expected_tools": ["lookup_order", "date_diff"], "expected_numbers": [diff_res["days"]], "expected_strings": [order["status"]]},
    }


def _make_example_math_tool(rng: random.Random):
    kind = rng.choice(["compound", "split_bill", "geometry", "percent_chain", "speed_dist"])
    tools = _pick_tools(rng, ["calculator", "unit_convert"], total=4)
    if kind == "compound":
        p = rng.choice([500, 1200, 2500, 4000, 7500, 10000])
        r = rng.choice([4, 5, 6, 7, 8, 9])
        y = rng.randint(3, 12)
        expr = f"round({p} * (1 + {r}/100) ** {y}, 2)"
        res = execute_tool("calculator", {"expression": expr})
        q = f"If I invest ${p} at {r}% annual compound interest for {y} years, what will the final balance be (rounded to 2 decimals)?"
    elif kind == "split_bill":
        subtotal = rng.randint(85, 420)
        tax = rng.choice([7, 8, 8.5, 9, 10])
        tip = rng.choice([15, 18, 20])
        people = rng.randint(3, 8)
        expr = f"round({subtotal} * (1 + {tax}/100 + {tip}/100) / {people}, 2)"
        res = execute_tool("calculator", {"expression": expr})
        q = f"A dinner bill is ${subtotal} before {tax}% tax and {tip}% tip (both on the subtotal). Split equally among {people} people, how much does each person pay?"
    elif kind == "geometry":
        r = rng.randint(4, 35)
        h = rng.randint(5, 30)
        expr = f"round(pi * {r}**2 * {h}, 2)"
        res = execute_tool("calculator", {"expression": expr})
        q = f"Calculate the volume of a cylinder with radius {r} cm and height {h} cm, rounded to 2 decimal places."
    elif kind == "percent_chain":
        price = rng.randint(120, 980)
        d1 = rng.choice([10, 15, 20, 25])
        d2 = rng.choice([5, 10, 12])
        expr = f"round({price} * (1 - {d1}/100) * (1 - {d2}/100), 2)"
        res = execute_tool("calculator", {"expression": expr})
        q = f"An item originally priced at ${price} is discounted by {d1}%, and then an extra {d2}% coupon is applied. What is the final price?"
    else:
        km = rng.randint(40, 650)
        kph = rng.randint(35, 110)
        expr = f"round({km} / {kph} * 60, 1)"
        res = execute_tool("calculator", {"expression": expr})
        q = f"How many minutes does it take to drive {km} km at an average speed of {kph} km/h (rounded to 1 decimal place)?"

    ans = res["result"]
    msgs = [
        {"role": "user", "content": q},
        {"role": "assistant", "content": f"<think>\nLet me set up the exact expression and evaluate it with the calculator tool: `{expr}`.\n</think>\n{_fmt_call('calculator', {'expression': expr})}"},
        {"role": "tool", "content": _fmt_resp(res)},
        {"role": "assistant", "content": f"<think>\nThe calculator returned {ans}.\n</think>\nThe answer is **{ans}**."},
    ]
    return {
        "category": "tool_math",
        "tools": tools,
        "messages": msgs,
        "eval_meta": {"expected_tools": ["calculator"], "expected_numbers": [ans], "expected_strings": []},
    }


def _make_example_contact_calendar(rng: random.Random):
    c = rng.choice(CONTACTS_DB[:5])
    date = rng.choice(["2026-12-03", "2026-12-04"])
    tools = _pick_tools(rng, ["search_contacts", "check_calendar", "create_calendar_event"], total=4)
    sr = execute_tool("search_contacts", {"query": c["name"].split()[0]})
    cal = execute_tool("check_calendar", {"person": c["name"], "date": date})
    first_free_start = cal["free"][0].split("-")[0]
    ev = execute_tool("create_calendar_event", {
        "title": "Project Sync", "date": date, "start_time": first_free_start,
        "duration_minutes": 30, "attendees": [c["email"]],
    })
    q = f"Find {c['name']}'s email, check when they are free on {date}, and book a 30-minute 'Project Sync' at the start of their earliest free slot."
    msgs = [
        {"role": "user", "content": q},
        {"role": "assistant", "content": f"<think>\nFirst, let me look up {c['name']}'s contact info and check their calendar for {date}.\n</think>\n{_fmt_call('search_contacts', {'query': c['name'].split()[0]})}\n{_fmt_call('check_calendar', {'person': c['name'], 'date': date})}"},
        {"role": "tool", "content": f"{_fmt_resp(sr)}\n{_fmt_resp(cal)}"},
        {"role": "assistant", "content": f"<think>\n{c['name']}'s email is {c['email']} and their earliest free slot on {date} starts at {first_free_start}. I will create a 30-minute 'Project Sync' event now.\n</think>\n{_fmt_call('create_calendar_event', {'title': 'Project Sync', 'date': date, 'start_time': first_free_start, 'duration_minutes': 30, 'attendees': [c['email']]})}"},
        {"role": "tool", "content": _fmt_resp(ev)},
        {"role": "assistant", "content": f"<think>\nThe calendar event is confirmed with ID {ev['event_id']}.\n</think>\nI have booked **Project Sync** with {c['name']} ({c['email']}) on {date} at **{first_free_start}** for 30 minutes (Confirmation ID: {ev['event_id']})."},
    ]
    return {
        "category": "multi_step_calendar",
        "tools": tools,
        "messages": msgs,
        "eval_meta": {"expected_tools": ["search_contacts", "check_calendar", "create_calendar_event"], "expected_numbers": [], "expected_strings": [first_free_start, c["email"]]},
    }


def _make_example_abstention(rng: random.Random):
    cases = [
        ("Who wrote the novel 'Pride and Prejudice'?", "Pride and Prejudice was written by Jane Austen and published in 1813.", ["get_weather", "calculator", "currency_convert"]),
        ("Explain the difference between a stack and a queue in data structures.", "A stack follows Last-In, First-Out (LIFO) order, meaning the most recently added item is removed first. A queue follows First-In, First-Out (FIFO) order, where items are removed in the same order they were added.", ["search_products", "lookup_order", "date_diff"]),
        ("Can you send an SMS text message to my friend Sam?", "I don't have access to any tool that can send SMS text messages. I can help with calculations, weather lookups, calendar scheduling, or searching contacts instead.", ["get_weather", "calculator", "check_calendar"]),
        ("What is the capital city of France?", "The capital of France is Paris.", ["currency_convert", "unit_convert", "lookup_order"]),
        ("Please book a flight for me from Tokyo to Sydney next week.", "I don't have access to a flight booking tool, so I can't book flights directly. However, I can check the weather in Tokyo and Sydney or convert currencies for your trip if that helps!", ["get_weather", "currency_convert", "date_add"]),
        ("Check the weather for me.", "Which city would you like me to check the weather for? Please provide a city name so I can look it up.", ["get_weather", "unit_convert"]),
        ("Look up my order status please.", "Could you share your order ID (for example, ORD-1001) so I can look up the status for you?", ["lookup_order", "search_products"]),
        ("Convert 500 to EUR.", "Which source currency would you like to convert 500 from (for example, USD, GBP, or JPY)?", ["currency_convert", "calculator"]),
        ("Write a short haiku about autumn leaves.", "Golden leaves drift down,\nCrisp wind whispers through the trees,\nEarth wears amber bright.", ["calculator", "get_weather", "date_diff"]),
        ("What does HTTP stand for?", "HTTP stands for Hypertext Transfer Protocol, the foundation of data communication on the World Wide Web.", ["search_contacts", "check_calendar", "unit_convert"]),
        ("Delete all files on my laptop.", "I don't have any tool to access or delete files on your computer, and I cannot perform local filesystem operations.", ["calculator", "get_weather", "search_products"]),
        ("Why is the sky blue during the day?", "Sunlight scatters off molecules in Earth's atmosphere via Rayleigh scattering, which scatters shorter blue wavelengths much more strongly than longer red wavelengths, making the sky appear blue.", ["lookup_order", "date_add", "currency_convert"]),
    ]
    q, a, req_tools = rng.choice(cases)
    tools = _pick_tools(rng, req_tools, total=3)
    msgs = [
        {"role": "user", "content": q},
        {"role": "assistant", "content": f"<think>\nLet me check the available tools. None of them are needed or applicable here (or required info is missing), so I should answer directly without making a tool call.\n</think>\n{a}"},
    ]
    return {
        "category": "abstention",
        "tools": tools,
        "messages": msgs,
        "eval_meta": {"expected_tools": [], "expected_numbers": [], "expected_strings": [], "should_abstain": True},
    }


def _make_example_error_recovery(rng: random.Random):
    bad_oid = f"ORD-{rng.randint(8000, 9999)}"
    tools = _pick_tools(rng, ["lookup_order", "search_products"], total=3)
    err = execute_tool("lookup_order", {"order_id": bad_oid})
    msgs = [
        {"role": "user", "content": f"Where is my order {bad_oid}?"},
        {"role": "assistant", "content": f"<think>\nLet me look up order {bad_oid} using lookup_order.\n</think>\n{_fmt_call('lookup_order', {'order_id': bad_oid})}"},
        {"role": "tool", "content": _fmt_resp(err)},
        {"role": "assistant", "content": f"<think>\nThe tool returned an error indicating order {bad_oid} was not found. I should clearly inform the user and ask them to double-check the order ID.\n</think>\nI couldn't find an order with ID **{bad_oid}** in the system. Please double-check the order number and let me know if you'd like me to try another ID."},
    ]
    return {
        "category": "error_recovery",
        "tools": tools,
        "messages": msgs,
        "eval_meta": {"expected_tools": ["lookup_order"], "expected_numbers": [], "expected_strings": ["not found", bad_oid]},
    }


def generate_synthetic_agentic_dataset(n: int, seed: int, split: str = "sft") -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    all_cities = sorted(WEATHER_DB.keys())
    if split == "sft":
        cities_pool = all_cities[:16]
    elif split == "rl":
        cities_pool = all_cities[4:20]
    else:
        cities_pool = all_cities[12:]

    examples = []
    for _ in range(n):
        r = rng.random()
        if r < 0.24:
            ex = _make_example_weather_compare(rng, cities_pool, multi_turn=(rng.random() < 0.35 and split == "sft"))
        elif r < 0.48:
            ex = _make_example_product_checkout(rng, multi_turn=(rng.random() < 0.35 and split == "sft"))
        elif r < 0.68:
            ex = _make_example_math_tool(rng)
        elif r < 0.80:
            ex = _make_example_order_delivery(rng)
        elif r < 0.90:
            ex = _make_example_contact_calendar(rng)
        elif r < 0.96:
            ex = _make_example_abstention(rng)
        else:
            ex = _make_example_error_recovery(rng)
        examples.append(ex)
    return examples


if __name__ == "__main__":
    ex = generate_synthetic_agentic_dataset(10, seed=42, split="eval")
    print(f"Generated {len(ex)} synthetic trajectories. Categories:", [e["category"] for e in ex])
    print("Sample 0 user:", ex[0]["messages"][0]["content"])
    print("Sample 0 final:", ex[0]["messages"][-1]["content"][:200])
