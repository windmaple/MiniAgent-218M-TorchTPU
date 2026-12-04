import datetime
import hashlib
import json
import math
import random
import re
from typing import Any, Dict, List, Optional, Tuple

from tokenizer_utils import extract_think_and_response, parse_tool_calls
from tools_env import FX_RATES_USD, _unit_convert, safe_eval_math

NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def extract_numbers(text: str) -> List[float]:
    out = []
    for m in NUM_RE.findall(text):
        try:
            out.append(float(m.replace(",", "")))
        except Exception:
            pass
    return out


def _fmt_call(name: str, args: Dict[str, Any]) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': args}, ensure_ascii=False)}\n</tool_call>"


def _fmt_resp(resp: Dict[str, Any]) -> str:
    return f"<tool_response>\n{json.dumps(resp, ensure_ascii=False)}\n</tool_response>"


class BaseAgentEnv:
    env_name: str = "base"
    max_turns: int = 5

    def reset(self, seed: int) -> Tuple[List[Dict[str, Any]], str]:
        raise NotImplementedError

    def step(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    def evaluate(self, final_text: str, tool_calls_made: List[dict], malformed: int) -> Tuple[float, Dict[str, Any]]:
        raise NotImplementedError

    def gold_trajectory(self, seed: int) -> Dict[str, Any]:
        raise NotImplementedError


# ============================================================
# ENV 1: ShopCartEnv (Stateful E-Commerce Cart + Coupons + Checkout)
# ============================================================

SHOP_SCHEMAS = [
    {
        "name": "search_catalog",
        "description": "Search store items by category ('electronics', 'books', 'home', 'sports') and optional max_price in USD.",
        "parameters": {
            "type": "object",
            "properties": {
                "category": {"type": "string", "description": "Product category."},
                "max_price": {"type": "number", "description": "Optional max price in USD."},
            },
            "required": ["category"],
        },
    },
    {
        "name": "get_item_info",
        "description": "Get full details (price, rating, stock, discount_pct) for an item_id.",
        "parameters": {
            "type": "object",
            "properties": {"item_id": {"type": "string", "description": "Item ID like 'ITM-101'."}},
            "required": ["item_id"],
        },
    },
    {
        "name": "add_to_cart",
        "description": "Add a quantity of an in-stock item to the shopping cart.",
        "parameters": {
            "type": "object",
            "properties": {
                "item_id": {"type": "string"},
                "quantity": {"type": "integer"},
            },
            "required": ["item_id", "quantity"],
        },
    },
    {
        "name": "remove_from_cart",
        "description": "Remove an item from the shopping cart.",
        "parameters": {
            "type": "object",
            "properties": {"item_id": {"type": "string"}},
            "required": ["item_id"],
        },
    },
    {
        "name": "view_cart",
        "description": "View current items, subtotal, and applied coupon in the shopping cart.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "apply_coupon",
        "description": "Apply a discount coupon code to the cart.",
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string", "description": "Coupon code, e.g. 'SAVE10'."}},
            "required": ["code"],
        },
    },
    {
        "name": "checkout",
        "description": "Finalize the purchase of all items in the cart and return the order receipt and final total.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
]

_SHOP_NAMES = {
    "electronics": ["NovaBuds Earphones", "PulseWave Headphones", "ArcKey Mechanical Keyboard", "OptiGlide Mouse", "VoltCore Powerbank"],
    "books": ["Neural Systems Design", "Compiler Craftsmanship", "Distributed Consensus", "Modern Probability", "Algorithms Unlocked"],
    "home": ["AeroBrew Coffee Maker", "LumaBar Desk Lamp", "BreezeQuiet Fan", "ThermalMug Pro", "PureMist Humidifier"],
    "sports": ["TrailPack 20L", "FlexMat Pro", "HydroSteel Bottle", "PaceBand Tracker", "GripGloves Lite"],
}


class ShopCartEnv(BaseAgentEnv):
    env_name = "shop_cart"
    max_turns = 5

    def reset(self, seed: int) -> Tuple[List[Dict[str, Any]], str]:
        self.seed = seed
        self.rng = random.Random(seed)
        self.catalog: Dict[str, dict] = {}
        self.cart: Dict[str, int] = {}
        self.applied_coupon: Optional[str] = None
        self.checked_out = False
        self.final_total: Optional[float] = None

        target_cat = self.rng.choice(list(_SHOP_NAMES.keys()))
        other_cat = self.rng.choice([c for c in _SHOP_NAMES if c != target_cat])
        idx = 101
        target_items = []
        for name in _SHOP_NAMES[target_cat]:
            iid = f"ITM-{idx}"
            idx += 1
            item = {
                "item_id": iid,
                "name": name,
                "category": target_cat,
                "price_usd": float(self.rng.choice([35, 48, 62, 75, 88, 110, 135, 165, 210])),
                "rating": round(self.rng.uniform(3.9, 4.9), 1),
                "in_stock": True,
            }
            self.catalog[iid] = item
            target_items.append(item)

        # Make 1 item out-of-stock (possibly high rating) to test stock awareness!
        oos_item = self.rng.choice(target_items)
        oos_item["in_stock"] = False
        oos_item["rating"] = 4.9

        # Ensure unique highest-rated in-stock item under budget
        in_stock = [it for it in target_items if it["in_stock"]]
        budget = 150.0
        under = [it for it in in_stock if it["price_usd"] <= budget]
        if not under:
            in_stock[0]["price_usd"] = 80.0
            under = [in_stock[0]]
        # Ensure strictly highest rating among eligible
        best = max(under, key=lambda x: x["rating"])
        for it in under:
            if it["item_id"] != best["item_id"] and it["rating"] >= best["rating"]:
                it["rating"] = round(max(3.5, best["rating"] - 0.2), 1)

        # Add distractor item in other_cat
        oid = f"ITM-{idx}"
        other_item = {
            "item_id": oid,
            "name": _SHOP_NAMES[other_cat][0],
            "category": other_cat,
            "price_usd": 40.0,
            "rating": 4.5,
            "in_stock": True,
        }
        self.catalog[oid] = other_item

        self.coupon_code = self.rng.choice(["SAVE10", "DEAL15", "VIP20"])
        self.coupon_pct = {"SAVE10": 10, "DEAL15": 15, "VIP20": 20}[self.coupon_code]
        self.qty = self.rng.randint(2, 3)
        self.target_item = best
        self.target_cat = target_cat
        self.budget = budget

        self.mode = "cart_cleanup" if (seed % 3 == 0) else "best_rated_buy"
        if self.mode == "cart_cleanup":
            self.cart[oid] = 1
            self.bad_item = other_item
            prompt = (
                f"Check my shopping cart, remove the {other_cat} item, then find the highest-rated in-stock "
                f"{target_cat} item priced at or under ${int(budget)}, add {self.qty} of it to my cart, "
                f"apply coupon {self.coupon_code}, complete checkout, and tell me the final total."
            )
        else:
            prompt = (
                f"Search for in-stock {target_cat} items priced at or under ${int(budget)}, pick the highest-rated one, "
                f"add {self.qty} units to my cart, apply coupon {self.coupon_code}, check out, and report the final total in USD."
            )

        self.expected_total = round(best["price_usd"] * self.qty * (1.0 - self.coupon_pct / 100.0), 2)
        return SHOP_SCHEMAS, prompt

    def _cart_totals(self) -> Tuple[float, float]:
        sub = sum(self.catalog[iid]["price_usd"] * q for iid, q in self.cart.items())
        disc = self.coupon_pct if self.applied_coupon == self.coupon_code else 0
        tot = round(sub * (1.0 - disc / 100.0), 2)
        return round(sub, 2), tot

    def step(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        try:
            if tool_name == "search_catalog":
                cat = str(arguments.get("category", "")).strip().lower()
                mp = float(arguments["max_price"]) if arguments.get("max_price") is not None else None
                hits = [
                    dict(it) for it in self.catalog.values()
                    if (not cat or it["category"] == cat) and (mp is None or it["price_usd"] <= mp)
                ]
                return {"items": hits, "count": len(hits)}
            if tool_name == "get_item_info":
                iid = str(arguments["item_id"]).strip().upper()
                return dict(self.catalog[iid]) if iid in self.catalog else {"error": f"Item '{iid}' not found"}
            if tool_name == "add_to_cart":
                iid = str(arguments["item_id"]).strip().upper()
                qty = int(arguments["quantity"])
                if iid not in self.catalog:
                    return {"error": f"Item '{iid}' not found"}
                if not self.catalog[iid]["in_stock"]:
                    return {"error": f"Item '{iid}' ({self.catalog[iid]['name']}) is currently out of stock"}
                if qty <= 0:
                    return {"error": "Quantity must be positive"}
                self.cart[iid] = self.cart.get(iid, 0) + qty
                sub, tot = self._cart_totals()
                return {"status": "added", "cart": dict(self.cart), "subtotal_usd": sub, "total_usd": tot}
            if tool_name == "remove_from_cart":
                iid = str(arguments["item_id"]).strip().upper()
                if iid not in self.cart:
                    return {"error": f"Item '{iid}' is not in the cart"}
                del self.cart[iid]
                sub, tot = self._cart_totals()
                return {"status": "removed", "cart": dict(self.cart), "subtotal_usd": sub, "total_usd": tot}
            if tool_name == "view_cart":
                items = [
                    {"item_id": iid, "name": self.catalog[iid]["name"], "category": self.catalog[iid]["category"], "qty": q, "unit_price_usd": self.catalog[iid]["price_usd"]}
                    for iid, q in self.cart.items()
                ]
                sub, tot = self._cart_totals()
                return {"items": items, "applied_coupon": self.applied_coupon, "subtotal_usd": sub, "total_usd": tot}
            if tool_name == "apply_coupon":
                code = str(arguments["code"]).strip().upper()
                if code != self.coupon_code:
                    return {"error": f"Invalid coupon code '{code}'"}
                self.applied_coupon = code
                sub, tot = self._cart_totals()
                return {"status": "applied", "coupon": code, "discount_pct": self.coupon_pct, "subtotal_usd": sub, "total_usd": tot}
            if tool_name == "checkout":
                if not self.cart:
                    return {"error": "Cannot checkout an empty cart"}
                sub, tot = self._cart_totals()
                self.checked_out = True
                self.final_total = tot
                return {
                    "status": "order_confirmed",
                    "order_id": f"CHK-{self.seed % 9000 + 1000}",
                    "items": dict(self.cart),
                    "applied_coupon": self.applied_coupon,
                    "final_total_usd": tot,
                }
            return {"error": f"Unknown tool '{tool_name}'"}
        except Exception as e:
            return {"error": f"Tool error: {e}"}

    def evaluate(self, final_text: str, tool_calls_made: List[dict], malformed: int) -> Tuple[float, Dict[str, Any]]:
        th, resp = extract_think_and_response(final_text)
        check_txt = resp if resp else final_text
        nums = extract_numbers(check_txt)
        ans_ok = any(abs(n - self.expected_total) <= 0.05 for n in nums)

        expected_cart = {self.target_item["item_id"]: self.qty}
        cart_ok = (self.cart == expected_cart)
        coupon_ok = (self.applied_coupon == self.coupon_code)
        checkout_ok = self.checked_out and (self.final_total is not None and abs(self.final_total - self.expected_total) <= 0.05)

        reward = 0.0
        if malformed == 0 and len(tool_calls_made) > 0:
            reward += 0.10
        elif malformed > 0:
            reward -= 0.25
        if cart_ok:
            reward += 0.30
        elif self.target_item["item_id"] in self.cart:
            reward += 0.12
        if coupon_ok:
            reward += 0.15
        if checkout_ok:
            reward += 0.25
        if ans_ok:
            reward += 0.20
        if th and len(th) >= 15:
            reward += 0.10
        if "<tool_call>" in final_text:
            reward -= 0.15

        success = bool(cart_ok and coupon_ok and checkout_ok and ans_ok and malformed == 0 and "<tool_call>" not in final_text)
        return reward, {"correct": float(success), "cart_ok": float(cart_ok), "checkout_ok": float(checkout_ok), "ans_ok": float(ans_ok), "env": self.env_name}

    def gold_trajectory(self, seed: int) -> Dict[str, Any]:
        tools, prompt = self.reset(seed)
        msgs = [{"role": "user", "content": prompt}]
        if self.mode == "cart_cleanup":
            r_vc = self.step("view_cart", {})
            r_sc = self.step("search_catalog", {"category": self.target_cat, "max_price": self.budget})
            msgs.append({"role": "assistant", "content": f"<think>\nFirst I should inspect the cart to see which item to remove, and search the {self.target_cat} catalog under ${int(self.budget)}.\n</think>\n{_fmt_call('view_cart', {})}\n{_fmt_call('search_catalog', {'category': self.target_cat, 'max_price': self.budget})}"})
            msgs.append({"role": "tool", "content": f"{_fmt_resp(r_vc)}\n{_fmt_resp(r_sc)}"})

            in_stock_str = ", ".join(f"{it['item_id']} (rating {it['rating']})" for it in r_sc["items"] if it["in_stock"])
            r_rm = self.step("remove_from_cart", {"item_id": self.bad_item["item_id"]})
            r_add = self.step("add_to_cart", {"item_id": self.target_item["item_id"], "quantity": self.qty})
            r_cp = self.step("apply_coupon", {"code": self.coupon_code})
            msgs.append({"role": "assistant", "content": f"<think>\nThe cart has {self.bad_item['item_id']} ({self.bad_item['category']}), which I should remove. In-stock {self.target_cat} items under ${int(self.budget)}: {in_stock_str}. Comparing ratings, the highest-rated in-stock item is {self.target_item['name']} ({self.target_item['item_id']}, rating {self.target_item['rating']}). I will remove {self.bad_item['item_id']}, add {self.qty} units of {self.target_item['item_id']}, and apply coupon {self.coupon_code}.\n</think>\n{_fmt_call('remove_from_cart', {'item_id': self.bad_item['item_id']})}\n{_fmt_call('add_to_cart', {'item_id': self.target_item['item_id'], 'quantity': self.qty})}\n{_fmt_call('apply_coupon', {'code': self.coupon_code})}"})
            msgs.append({"role": "tool", "content": f"{_fmt_resp(r_rm)}\n{_fmt_resp(r_add)}\n{_fmt_resp(r_cp)}"})
        else:
            r_sc = self.step("search_catalog", {"category": self.target_cat, "max_price": self.budget})
            msgs.append({"role": "assistant", "content": f"<think>\nLet me search the {self.target_cat} catalog with max_price ${int(self.budget)} to find the highest-rated in-stock item.\n</think>\n{_fmt_call('search_catalog', {'category': self.target_cat, 'max_price': self.budget})}"})
            msgs.append({"role": "tool", "content": _fmt_resp(r_sc)})

            in_stock_str = ", ".join(f"{it['item_id']} (rating {it['rating']})" for it in r_sc["items"] if it["in_stock"])
            r_add = self.step("add_to_cart", {"item_id": self.target_item["item_id"], "quantity": self.qty})
            r_cp = self.step("apply_coupon", {"code": self.coupon_code})
            msgs.append({"role": "assistant", "content": f"<think>\nIn-stock items: {in_stock_str}. Comparing ratings, the highest-rated in-stock item is {self.target_item['name']} ({self.target_item['item_id']}, rating {self.target_item['rating']}, price ${self.target_item['price_usd']}). Let me add {self.qty} units to the cart and apply coupon {self.coupon_code}.\n</think>\n{_fmt_call('add_to_cart', {'item_id': self.target_item['item_id'], 'quantity': self.qty})}\n{_fmt_call('apply_coupon', {'code': self.coupon_code})}"})
            msgs.append({"role": "tool", "content": f"{_fmt_resp(r_add)}\n{_fmt_resp(r_cp)}"})

        r_chk = self.step("checkout", {})
        msgs.append({"role": "assistant", "content": f"<think>\nCart and coupon are set. Now I will complete checkout.\n</think>\n{_fmt_call('checkout', {})}"})
        msgs.append({"role": "tool", "content": _fmt_resp(r_chk)})
        final_ans = f"<think>\nCheckout is confirmed with order {r_chk['order_id']} and final total ${r_chk['final_total_usd']}.\n</think>\nYour order ({r_chk['order_id']}) for {self.qty} × {self.target_item['name']} ({self.target_item['item_id']}) with coupon {self.coupon_code} is confirmed! The final total is **${r_chk['final_total_usd']} USD**."
        msgs.append({"role": "assistant", "content": final_ans})
        return {"env": self.env_name, "tools": tools, "messages": msgs}


# ============================================================
# ENV 2: WorkspaceOpsEnv (Stateful Calendar + Conflict Detection + Tasks)
# ============================================================

WORKSPACE_SCHEMAS = [
    {
        "name": "search_contacts",
        "description": "Search the employee directory by name or department.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    },
    {
        "name": "check_calendar",
        "description": "Check an employee's busy and free 1-hour slots on a given date (YYYY-MM-DD).",
        "parameters": {
            "type": "object",
            "properties": {"person": {"type": "string"}, "date": {"type": "string"}},
            "required": ["person", "date"],
        },
    },
    {
        "name": "create_event",
        "description": "Book a 60-minute meeting if all attendees are free at start_time (e.g. '11:00'). Returns conflict error if busy.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "date": {"type": "string"},
                "start_time": {"type": "string", "description": "Start hour in HH:00 format, e.g. '10:00'."},
                "attendees": {"type": "array", "items": {"type": "string"}, "description": "List of attendee emails."},
            },
            "required": ["title", "date", "start_time", "attendees"],
        },
    },
    {
        "name": "list_tasks",
        "description": "List all tasks on the team task board.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "create_task",
        "description": "Create a new task assigned to a colleague with priority ('low', 'medium', 'high').",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "assignee": {"type": "string"},
                "priority": {"type": "string"},
            },
            "required": ["title", "assignee", "priority"],
        },
    },
    {
        "name": "complete_task",
        "description": "Mark an existing task ID (e.g. 'T-1') as completed.",
        "parameters": {"type": "object", "properties": {"task_id": {"type": "string"}}, "required": ["task_id"]},
    },
]

_PEOPLE_POOL = [
    ("Alice Chen", "alice@acme.io", "ML"),
    ("Bob Patel", "bob@acme.io", "Infra"),
    ("Clara Morales", "clara@acme.io", "Product"),
    ("David Kim", "david@acme.io", "ML"),
    ("Elena Rossi", "elena@acme.io", "Design"),
    ("Frank Weber", "frank@acme.io", "Security"),
]
_SLOTS = ["09:00", "10:00", "11:00", "13:00", "14:00", "15:00", "16:00"]


class WorkspaceOpsEnv(BaseAgentEnv):
    env_name = "workspace_ops"
    max_turns = 5

    def reset(self, seed: int) -> Tuple[List[Dict[str, Any]], str]:
        self.seed = seed
        self.rng = random.Random(seed)
        self.contacts = [{"name": n, "email": e, "department": d} for n, e, d in _PEOPLE_POOL]
        self.date = f"2026-12-{self.rng.randint(3, 18):02d}"
        p1, p2 = self.rng.sample(self.contacts, 2)
        self.p1, self.p2 = p1, p2

        # Pick 1 or 2 shared free slots and make other slots busy for at least one person
        shared_free = sorted(self.rng.sample(_SLOTS, 2))
        self.shared_free = shared_free
        self.earliest_slot = shared_free[0]

        self.calendars = {}
        for p in (p1, p2):
            busy = []
            for s in _SLOTS:
                if s in shared_free:
                    continue
                if self.rng.random() < 0.65:
                    busy.append(s)
            self.calendars[p["name"].lower()] = busy
            self.calendars[p["email"].lower()] = busy
        # Ensure non-shared slots are busy for at least one person
        for s in _SLOTS:
            if s not in shared_free and s not in self.calendars[p1["name"].lower()] and s not in self.calendars[p2["name"].lower()]:
                self.calendars[p1["name"].lower()].append(s)
                self.calendars[p1["name"].lower()].sort()

        self.events: List[dict] = []
        self.tasks: List[dict] = [
            {"task_id": "T-1", "title": "Update TPU driver", "assignee": p1["name"], "priority": "high", "status": "open"},
            {"task_id": "T-2", "title": "Audit eval metrics", "assignee": p2["name"], "priority": "medium", "status": "open"},
        ]
        self.meeting_title = self.rng.choice(["Architecture Sync", "Release Review", "Model Design", "Sprint Planning"])
        self.new_task_title = self.rng.choice(["Prepare slides", "Share benchmark doc", "Draft checklist"])
        self.new_task_prio = self.rng.choice(["high", "medium"])
        self.do_complete = (seed % 3 == 0)

        if self.do_complete:
            prompt = (
                f"Mark task T-1 as completed, then find {p1['name']} and {p2['name']}'s emails and earliest overlapping "
                f"free slot on {self.date}, and book a meeting titled '{self.meeting_title}' with both of their emails."
            )
        else:
            prompt = (
                f"Find {p1['name']} and {p2['name']}'s emails and earliest overlapping free 1-hour slot on {self.date}, "
                f"book '{self.meeting_title}' with both emails, and create a {self.new_task_prio} priority task "
                f"'{self.new_task_title}' assigned to {p1['name']}."
            )
        return WORKSPACE_SCHEMAS, prompt

    def step(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        try:
            if tool_name == "search_contacts":
                q = str(arguments["query"]).strip().lower()
                hits = [c for c in self.contacts if q in c["name"].lower() or q in c["department"].lower() or q in c["email"].lower()]
                return {"contacts": hits}
            if tool_name == "check_calendar":
                person = str(arguments["person"]).strip().lower()
                date = str(arguments["date"]).strip()
                busy = self.calendars.get(person, [])
                free = [s for s in _SLOTS if s not in busy]
                return {"person": arguments["person"], "date": date, "busy_slots": busy, "free_slots": free}
            if tool_name == "create_event":
                title = str(arguments["title"]).strip()
                date = str(arguments["date"]).strip()
                st = str(arguments["start_time"]).strip()
                att = [str(a).strip().lower() for a in arguments["attendees"]]
                if st not in _SLOTS:
                    return {"error": f"Invalid start_time '{st}'. Choose one of {_SLOTS}"}
                conflicts = [a for a in att if st in self.calendars.get(a, [])]
                if conflicts:
                    return {"error": f"Schedule conflict at {st} for {conflicts}. Please check calendars and pick a mutually free slot."}
                ev = {"event_id": f"EVT-{len(self.events)+1}", "title": title, "date": date, "start_time": st, "attendees": att}
                self.events.append(ev)
                return {"status": "confirmed", **ev}
            if tool_name == "list_tasks":
                return {"tasks": list(self.tasks)}
            if tool_name == "create_task":
                t = {
                    "task_id": f"T-{len(self.tasks)+1}",
                    "title": str(arguments["title"]).strip(),
                    "assignee": str(arguments["assignee"]).strip(),
                    "priority": str(arguments["priority"]).strip().lower(),
                    "status": "open",
                }
                self.tasks.append(t)
                return {"status": "created", **t}
            if tool_name == "complete_task":
                tid = str(arguments["task_id"]).strip().upper()
                for t in self.tasks:
                    if t["task_id"] == tid:
                        t["status"] = "completed"
                        return {"status": "completed", **t}
                return {"error": f"Task '{tid}' not found"}
            return {"error": f"Unknown tool '{tool_name}'"}
        except Exception as e:
            return {"error": f"Tool error: {e}"}

    def evaluate(self, final_text: str, tool_calls_made: List[dict], malformed: int) -> Tuple[float, Dict[str, Any]]:
        th, resp = extract_think_and_response(final_text)
        check_txt = (resp if resp else final_text).lower()

        req_emails = {self.p1["email"].lower(), self.p2["email"].lower()}
        ev_ok = any(
            ev["date"] == self.date
            and ev["start_time"] == self.earliest_slot
            and req_emails.issubset(set(ev["attendees"]))
            for ev in self.events
        )
        ev_any_valid = any(
            ev["date"] == self.date
            and ev["start_time"] in self.shared_free
            and req_emails.issubset(set(ev["attendees"]))
            for ev in self.events
        )
        if self.do_complete:
            task_ok = any(t["task_id"] == "T-1" and t["status"] == "completed" for t in self.tasks)
        else:
            task_ok = any(
                self.new_task_title.lower() in t["title"].lower()
                and self.p1["name"].split()[0].lower() in t["assignee"].lower()
                and t["priority"] == self.new_task_prio
                for t in self.tasks
            )
        ans_ok = (self.earliest_slot in check_txt)

        reward = 0.0
        if malformed == 0 and len(tool_calls_made) > 0:
            reward += 0.10
        elif malformed > 0:
            reward -= 0.25
        if ev_ok:
            reward += 0.45
        elif ev_any_valid:
            reward += 0.25
        if task_ok:
            reward += 0.30
        if ans_ok:
            reward += 0.15
        if th and len(th) >= 15:
            reward += 0.10
        if "<tool_call>" in final_text:
            reward -= 0.15

        success = bool(ev_ok and task_ok and ans_ok and malformed == 0 and "<tool_call>" not in final_text)
        return reward, {"correct": float(success), "ev_ok": float(ev_ok), "task_ok": float(task_ok), "env": self.env_name}

    def gold_trajectory(self, seed: int) -> Dict[str, Any]:
        tools, prompt = self.reset(seed)
        msgs = [{"role": "user", "content": prompt}]

        r_c1 = self.step("search_contacts", {"query": self.p1["name"].split()[0]})
        r_c2 = self.step("search_contacts", {"query": self.p2["name"].split()[0]})
        r_cal1 = self.step("check_calendar", {"person": self.p1["name"], "date": self.date})
        r_cal2 = self.step("check_calendar", {"person": self.p2["name"], "date": self.date})
        msgs.append({"role": "assistant", "content": (
            f"<think>\nI need both colleagues' emails and calendars on {self.date} to find their earliest overlapping free slot.\n</think>\n"
            f"{_fmt_call('search_contacts', {'query': self.p1['name'].split()[0]})}\n"
            f"{_fmt_call('search_contacts', {'query': self.p2['name'].split()[0]})}\n"
            f"{_fmt_call('check_calendar', {'person': self.p1['name'], 'date': self.date})}\n"
            f"{_fmt_call('check_calendar', {'person': self.p2['name'], 'date': self.date})}"
        )})
        msgs.append({"role": "tool", "content": "\n".join([_fmt_resp(r_c1), _fmt_resp(r_c2), _fmt_resp(r_cal1), _fmt_resp(r_cal2)])})

        r_ev = self.step("create_event", {
            "title": self.meeting_title, "date": self.date,
            "start_time": self.earliest_slot, "attendees": [self.p1["email"], self.p2["email"]],
        })
        if self.do_complete:
            r_t = self.step("complete_task", {"task_id": "T-1"})
            msgs.append({"role": "assistant", "content": (
                f"<think>\nEmails are {self.p1['email']} and {self.p2['email']}. Comparing their free slots, the earliest shared free slot is {self.earliest_slot}. I will book '{self.meeting_title}' and mark T-1 completed.\n</think>\n"
                f"{_fmt_call('create_event', {'title': self.meeting_title, 'date': self.date, 'start_time': self.earliest_slot, 'attendees': [self.p1['email'], self.p2['email']]})}\n"
                f"{_fmt_call('complete_task', {'task_id': 'T-1'})}"
            )})
            msgs.append({"role": "tool", "content": f"{_fmt_resp(r_ev)}\n{_fmt_resp(r_t)}"})
            final_ans = f"<think>\nBoth actions succeeded: meeting confirmed at {self.earliest_slot} and task T-1 completed.\n</think>\nDone! I marked task **T-1** as completed and booked **{self.meeting_title}** on {self.date} at **{self.earliest_slot}** with {self.p1['email']} and {self.p2['email']}."
        else:
            r_t = self.step("create_task", {"title": self.new_task_title, "assignee": self.p1["name"], "priority": self.new_task_prio})
            msgs.append({"role": "assistant", "content": (
                f"<think>\nEmails are {self.p1['email']} and {self.p2['email']}. Their earliest overlapping free slot is {self.earliest_slot}. I will book '{self.meeting_title}' and create the {self.new_task_prio}-priority task '{self.new_task_title}' for {self.p1['name']}.\n</think>\n"
                f"{_fmt_call('create_event', {'title': self.meeting_title, 'date': self.date, 'start_time': self.earliest_slot, 'attendees': [self.p1['email'], self.p2['email']]})}\n"
                f"{_fmt_call('create_task', {'title': self.new_task_title, 'assignee': self.p1['name'], 'priority': self.new_task_prio})}"
            )})
            msgs.append({"role": "tool", "content": f"{_fmt_resp(r_ev)}\n{_fmt_resp(r_t)}"})
            final_ans = f"<think>\nMeeting booked at {self.earliest_slot} and task created.\n</think>\nI booked **{self.meeting_title}** on {self.date} at **{self.earliest_slot}** with {self.p1['email']} and {self.p2['email']}, and created the {self.new_task_prio}-priority task **{self.new_task_title}** assigned to {self.p1['name']}."
        msgs.append({"role": "assistant", "content": final_ans})
        return {"env": self.env_name, "tools": tools, "messages": msgs}


# ============================================================
# ENV 3: VirtualFSEnv (Stateful Config Debugging + Validator)
# ============================================================

FS_SCHEMAS = [
    {
        "name": "list_files",
        "description": "List all files in the virtual workspace.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "read_file",
        "description": "Read the full text content of a file path (e.g. '/configs/service.json').",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    },
    {
        "name": "write_file",
        "description": "Overwrite a file path with new text content.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
    },
    {
        "name": "validate_config",
        "description": "Run the automated production config validator on a JSON config file. Returns valid status and checksum.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    },
]


class VirtualFSEnv(BaseAgentEnv):
    env_name = "virtual_fs"
    max_turns = 5

    def reset(self, seed: int) -> Tuple[List[Dict[str, Any]], str]:
        self.seed = seed
        self.rng = random.Random(seed)
        self.req_port = self.rng.choice([8080, 8443, 9000, 9090])
        self.req_timeout = self.rng.choice([30, 45, 60, 90])
        self.req_replicas = self.rng.choice([3, 4, 5])
        self.service_name = self.rng.choice(["payments-api", "search-gateway", "auth-proxy", "model-router"])
        self.cfg_path = "/configs/service.json"
        self.spec_path = "/notes/deploy_spec.txt"

        bad_port = 3000
        bad_timeout = 5
        self.files: Dict[str, str] = {
            self.spec_path: (
                f"Production Deployment Spec for {self.service_name}:\n"
                f"- port MUST be {self.req_port}\n"
                f"- timeout_sec MUST be {self.req_timeout}\n"
                f"- replicas MUST be {self.req_replicas}\n"
                f"- tls MUST be true\n"
            ),
            self.cfg_path: json.dumps({
                "service": self.service_name,
                "port": bad_port,
                "timeout_sec": bad_timeout,
                "replicas": 1,
                "tls": False,
            }, indent=2),
            "/logs/startup.log": f"ERROR: {self.service_name} failed readiness check (port={bad_port}, timeout_sec={bad_timeout}, tls=false)",
        }
        self.validated_ok = False
        self.files_read = set()
        self.expected_checksum = hashlib.md5(
            f"{self.service_name}:{self.req_port}:{self.req_timeout}:{self.req_replicas}:True".encode()
        ).hexdigest()[:8].upper()

        prompt = (
            "Inspect the workspace files, read the deployment spec and current service config, update "
            "/configs/service.json so it matches every production requirement, run validate_config to verify it passes, "
            "and report the validation checksum."
        )
        return FS_SCHEMAS, prompt

    def step(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        try:
            if tool_name == "list_files":
                return {"files": sorted(self.files.keys())}
            if tool_name == "read_file":
                p = str(arguments["path"]).strip()
                if p in self.files:
                    self.files_read.add(p)
                    return {"path": p, "content": self.files[p]}
                return {"error": f"File '{p}' not found"}
            if tool_name == "write_file":
                p = str(arguments["path"]).strip()
                c = arguments["content"]
                if isinstance(c, dict):
                    c = json.dumps(c, indent=2)
                self.files[p] = str(c)
                return {"status": "written", "path": p, "bytes": len(self.files[p])}
            if tool_name == "validate_config":
                p = str(arguments["path"]).strip()
                if p not in self.files:
                    return {"valid": False, "errors": [f"File '{p}' not found"]}
                try:
                    cfg = json.loads(self.files[p])
                except Exception as e:
                    return {"valid": False, "errors": [f"Invalid JSON: {e}"]}
                errs = []
                if cfg.get("service") != self.service_name:
                    errs.append(f"service must be '{self.service_name}'")
                if cfg.get("port") != self.req_port:
                    errs.append(f"port must be {self.req_port}")
                if cfg.get("timeout_sec") != self.req_timeout:
                    errs.append(f"timeout_sec must be {self.req_timeout}")
                if cfg.get("replicas") != self.req_replicas:
                    errs.append(f"replicas must be {self.req_replicas}")
                if cfg.get("tls") is not True:
                    errs.append("tls must be true")
                if errs:
                    return {"valid": False, "errors": errs}
                self.validated_ok = True
                return {"valid": True, "checksum": self.expected_checksum}
            return {"error": f"Unknown tool '{tool_name}'"}
        except Exception as e:
            return {"error": f"Tool error: {e}"}

    def evaluate(self, final_text: str, tool_calls_made: List[dict], malformed: int) -> Tuple[float, Dict[str, Any]]:
        th, resp = extract_think_and_response(final_text)
        check_txt = (resp if resp else final_text).upper()

        # Independently verify file state
        file_ok = False
        try:
            cfg = json.loads(self.files[self.cfg_path])
            file_ok = (
                cfg.get("service") == self.service_name
                and cfg.get("port") == self.req_port
                and cfg.get("timeout_sec") == self.req_timeout
                and cfg.get("replicas") == self.req_replicas
                and cfg.get("tls") is True
            )
        except Exception:
            file_ok = False

        checksum_ok = (self.expected_checksum in check_txt)
        reward = 0.0
        if malformed == 0 and len(tool_calls_made) > 0:
            reward += 0.10
        elif malformed > 0:
            reward -= 0.25
        if file_ok:
            reward += 0.40
        if self.validated_ok:
            reward += 0.25
        if checksum_ok:
            reward += 0.25
        if th and len(th) >= 15:
            reward += 0.10
        if "<tool_call>" in final_text:
            reward -= 0.15

        success = bool(file_ok and self.validated_ok and checksum_ok and malformed == 0 and "<tool_call>" not in final_text)
        return reward, {"correct": float(success), "file_ok": float(file_ok), "val_ok": float(self.validated_ok), "env": self.env_name}

    def gold_trajectory(self, seed: int) -> Dict[str, Any]:
        tools, prompt = self.reset(seed)
        msgs = [{"role": "user", "content": prompt}]

        r_ls = self.step("list_files", {})
        msgs.append({"role": "assistant", "content": f"<think>\nLet me list the workspace files first to locate the deployment spec and service config.\n</think>\n{_fmt_call('list_files', {})}"})
        msgs.append({"role": "tool", "content": _fmt_resp(r_ls)})

        r_sp = self.step("read_file", {"path": self.spec_path})
        r_cf = self.step("read_file", {"path": self.cfg_path})
        msgs.append({"role": "assistant", "content": f"<think>\nI see {self.spec_path} and {self.cfg_path}. Let me read both files.\n</think>\n{_fmt_call('read_file', {'path': self.spec_path})}\n{_fmt_call('read_file', {'path': self.cfg_path})}"})
        msgs.append({"role": "tool", "content": f"{_fmt_resp(r_sp)}\n{_fmt_resp(r_cf)}"})

        fixed = json.dumps({
            "service": self.service_name,
            "port": self.req_port,
            "timeout_sec": self.req_timeout,
            "replicas": self.req_replicas,
            "tls": True,
        }, indent=2)
        r_wr = self.step("write_file", {"path": self.cfg_path, "content": fixed})
        msgs.append({"role": "assistant", "content": f"<think>\nThe spec requires port={self.req_port}, timeout_sec={self.req_timeout}, replicas={self.req_replicas}, and tls=true for {self.service_name}. Let me write the corrected JSON to {self.cfg_path}.\n</think>\n{_fmt_call('write_file', {'path': self.cfg_path, 'content': fixed})}"})
        msgs.append({"role": "tool", "content": _fmt_resp(r_wr)})

        r_val = self.step("validate_config", {"path": self.cfg_path})
        msgs.append({"role": "assistant", "content": f"<think>\nNow let me run validate_config on {self.cfg_path} to confirm it passes and retrieve the checksum.\n</think>\n{_fmt_call('validate_config', {'path': self.cfg_path})}"})
        msgs.append({"role": "tool", "content": _fmt_resp(r_val)})

        final_ans = f"<think>\nValidation succeeded with checksum {r_val['checksum']}.\n</think>\nI updated `/configs/service.json` for `{self.service_name}` (`port={self.req_port}`, `timeout_sec={self.req_timeout}`, `replicas={self.req_replicas}`, `tls=true`). `validate_config` passed with checksum **{r_val['checksum']}**."
        msgs.append({"role": "assistant", "content": final_ans})
        return {"env": self.env_name, "tools": tools, "messages": msgs}


# ============================================================
# ENV 4: MathCodeSandboxEnv (Stateful Calculator + Unit/FX Sandbox)
# ============================================================

MATH_SANDBOX_SCHEMAS = [
    {
        "name": "calculator",
        "description": "Evaluate a math expression safely (supports +, -, *, /, **, %, sqrt, round, pi).",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
    },
    {
        "name": "unit_convert",
        "description": "Convert value between units (m/km/mi/ft, kg/g/lb, c/f/k, kph/mph, mb/gb/tb).",
        "parameters": {
            "type": "object",
            "properties": {"value": {"type": "number"}, "from_unit": {"type": "string"}, "to_unit": {"type": "string"}},
            "required": ["value", "from_unit", "to_unit"],
        },
    },
    {
        "name": "currency_convert",
        "description": "Convert amount between currencies (USD, EUR, GBP, JPY, CNY, CAD, AUD, CHF).",
        "parameters": {
            "type": "object",
            "properties": {"amount": {"type": "number"}, "from_currency": {"type": "string"}, "to_currency": {"type": "string"}},
            "required": ["amount", "from_currency", "to_currency"],
        },
    },
]


class MathCodeSandboxEnv(BaseAgentEnv):
    env_name = "math_sandbox"
    max_turns = 4

    def reset(self, seed: int) -> Tuple[List[Dict[str, Any]], str]:
        self.seed = seed
        self.rng = random.Random(seed)
        kind = seed % 3
        self.kind = kind
        if kind == 0:
            # Travel cost: distance in km -> miles -> fuel cost in USD -> target currency
            self.km = self.rng.randint(150, 900)
            self.mpg = self.rng.choice([25, 30, 35, 40])
            self.gas_usd = self.rng.choice([3.2, 3.6, 4.0, 4.5])
            self.curr = self.rng.choice(["EUR", "GBP", "CAD", "AUD"])
            mi = _unit_convert(self.km, "km", "mi")["result"]
            self.mi = mi
            self.usd_cost = round((mi / self.mpg) * self.gas_usd, 2)
            self.expected_val = round(self.usd_cost * FX_RATES_USD[self.curr], 2)
            prompt = (
                f"A road trip is {self.km} km long. Convert the distance to miles, calculate the fuel cost in USD "
                f"for a car getting {self.mpg} miles per gallon with gas at ${self.gas_usd}/gallon, and convert that cost to {self.curr}."
            )
        elif kind == 1:
            # Investment compound growth difference
            self.p = self.rng.choice([2000, 3500, 5000, 8000])
            self.r1 = self.rng.choice([5, 6, 7])
            self.r2 = self.r1 + self.rng.choice([2, 3])
            self.yrs = self.rng.randint(4, 10)
            self.expr = f"round({self.p} * (1 + {self.r2}/100)**{self.yrs} - {self.p} * (1 + {self.r1}/100)**{self.yrs}, 2)"
            self.expected_val = safe_eval_math(self.expr)
            prompt = (
                f"Compare investing ${self.p} for {self.yrs} years at {self.r2}% vs {self.r1}% annual compound interest. "
                f"How much more money (in USD, rounded to 2 decimals) does the higher rate earn?"
            )
        else:
            # Multi-item weight conversion + shipping cost
            self.n_box = self.rng.randint(4, 12)
            self.wt_lb = self.rng.choice([6, 8, 12, 15, 18])
            self.rate_kg = self.rng.choice([4.5, 5.0, 6.5, 7.5])
            self.tot_lb = self.n_box * self.wt_lb
            self.tot_kg = _unit_convert(self.tot_lb, "lb", "kg")["result"]
            self.expected_val = round(self.tot_kg * self.rate_kg, 2)
            prompt = (
                f"We are shipping {self.n_box} boxes weighing {self.wt_lb} lb each. Convert the total weight to kilograms "
                f"and compute the shipping fee at ${self.rate_kg} per kg (rounded to 2 decimals)."
            )
        return MATH_SANDBOX_SCHEMAS, prompt

    def step(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        try:
            if tool_name == "calculator":
                val = safe_eval_math(arguments["expression"])
                if abs(val - round(val)) < 1e-9:
                    val = int(round(val))
                return {"expression": arguments["expression"], "result": val}
            if tool_name == "unit_convert":
                return _unit_convert(float(arguments["value"]), str(arguments["from_unit"]), str(arguments["to_unit"]))
            if tool_name == "currency_convert":
                amt = float(arguments["amount"])
                fc = str(arguments["from_currency"]).upper().strip()
                tc = str(arguments["to_currency"]).upper().strip()
                if fc not in FX_RATES_USD or tc not in FX_RATES_USD:
                    return {"error": f"Unsupported currency {fc} -> {tc}"}
                out = round((amt / FX_RATES_USD[fc]) * FX_RATES_USD[tc], 2)
                return {"amount": amt, "from_currency": fc, "to_currency": tc, "converted_amount": out}
            return {"error": f"Unknown tool '{tool_name}'"}
        except Exception as e:
            return {"error": f"Tool error: {e}"}

    def evaluate(self, final_text: str, tool_calls_made: List[dict], malformed: int) -> Tuple[float, Dict[str, Any]]:
        th, resp = extract_think_and_response(final_text)
        check_txt = resp if resp else final_text
        nums = extract_numbers(check_txt)
        tol = max(0.15, 0.01 * abs(self.expected_val))
        ans_ok = any(abs(n - self.expected_val) <= tol for n in nums)

        reward = 0.0
        if malformed == 0 and len(tool_calls_made) > 0:
            reward += 0.15
        elif malformed > 0:
            reward -= 0.25
        if ans_ok:
            reward += 0.85
        if th and len(th) >= 15:
            reward += 0.10
        if "<tool_call>" in final_text:
            reward -= 0.15

        success = bool(ans_ok and malformed == 0 and len(tool_calls_made) > 0 and "<tool_call>" not in final_text)
        return reward, {"correct": float(success), "ans_ok": float(ans_ok), "env": self.env_name}

    def gold_trajectory(self, seed: int) -> Dict[str, Any]:
        tools, prompt = self.reset(seed)
        msgs = [{"role": "user", "content": prompt}]
        if self.kind == 0:
            r1 = self.step("unit_convert", {"value": self.km, "from_unit": "km", "to_unit": "mi"})
            msgs.append({"role": "assistant", "content": f"<think>\nFirst convert {self.km} km to miles.\n</think>\n{_fmt_call('unit_convert', {'value': self.km, 'from_unit': 'km', 'to_unit': 'mi'})}"})
            msgs.append({"role": "tool", "content": _fmt_resp(r1)})

            expr = f"round(({r1['result']} / {self.mpg}) * {self.gas_usd}, 2)"
            r2 = self.step("calculator", {"expression": expr})
            msgs.append({"role": "assistant", "content": f"<think>\nThe distance is {r1['result']} miles. Now compute fuel cost in USD.\n</think>\n{_fmt_call('calculator', {'expression': expr})}"})
            msgs.append({"role": "tool", "content": _fmt_resp(r2)})

            r3 = self.step("currency_convert", {"amount": r2["result"], "from_currency": "USD", "to_currency": self.curr})
            msgs.append({"role": "assistant", "content": f"<think>\nFuel cost is ${r2['result']} USD. Convert to {self.curr}.\n</think>\n{_fmt_call('currency_convert', {'amount': r2['result'], 'from_currency': 'USD', 'to_currency': self.curr})}"})
            msgs.append({"role": "tool", "content": _fmt_resp(r3)})
            msgs.append({"role": "assistant", "content": f"<think>\nDone: {r3['converted_amount']} {self.curr}.\n</think>\nThe {self.km} km trip ({r1['result']} miles) costs ${r2['result']} USD in fuel, or **{r3['converted_amount']} {self.curr}**."})
        elif self.kind == 1:
            r1 = self.step("calculator", {"expression": self.expr})
            msgs.append({"role": "assistant", "content": f"<think>\nLet me compute the difference between compound growth at {self.r2}% and {self.r1}% over {self.yrs} years.\n</think>\n{_fmt_call('calculator', {'expression': self.expr})}"})
            msgs.append({"role": "tool", "content": _fmt_resp(r1)})
            msgs.append({"role": "assistant", "content": f"<think>\nThe difference is ${r1['result']}.\n</think>\nThe {self.r2}% rate earns **${r1['result']} USD** more than the {self.r1}% rate over {self.yrs} years."})
        else:
            r1 = self.step("unit_convert", {"value": self.tot_lb, "from_unit": "lb", "to_unit": "kg"})
            msgs.append({"role": "assistant", "content": f"<think>\nTotal weight is {self.n_box} * {self.wt_lb} = {self.tot_lb} lb. Let me convert {self.tot_lb} lb to kg.\n</think>\n{_fmt_call('unit_convert', {'value': self.tot_lb, 'from_unit': 'lb', 'to_unit': 'kg'})}"})
            msgs.append({"role": "tool", "content": _fmt_resp(r1)})
            expr = f"round({r1['result']} * {self.rate_kg}, 2)"
            r2 = self.step("calculator", {"expression": expr})
            msgs.append({"role": "assistant", "content": f"<think>\nTotal weight is {r1['result']} kg. Multiply by ${self.rate_kg}/kg.\n</think>\n{_fmt_call('calculator', {'expression': expr})}"})
            msgs.append({"role": "tool", "content": _fmt_resp(r2)})
            msgs.append({"role": "assistant", "content": f"<think>\nShipping fee is ${r2['result']}.\n</think>\nThe {self.n_box} boxes weigh {r1['result']} kg in total, so shipping costs **${r2['result']} USD**."})
        return {"env": self.env_name, "tools": tools, "messages": msgs}


# ============================================================
# ENV 5: DynamicTravelOrderEnv (Dynamic Weather/Orders/Dates + Error Recovery + Abstention)
# ============================================================

TRAVEL_SCHEMAS = [
    {
        "name": "get_weather",
        "description": "Get live temperature in Celsius and condition for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
    {
        "name": "unit_convert",
        "description": "Convert temperature or distance units (e.g. 'c' to 'f', 'km' to 'mi').",
        "parameters": {
            "type": "object",
            "properties": {"value": {"type": "number"}, "from_unit": {"type": "string"}, "to_unit": {"type": "string"}},
            "required": ["value", "from_unit", "to_unit"],
        },
    },
    {
        "name": "lookup_shipment",
        "description": "Look up a shipment ID to get status, ship_date, eta_date, or replacement_id if re-routed.",
        "parameters": {"type": "object", "properties": {"shipment_id": {"type": "string"}}, "required": ["shipment_id"]},
    },
    {
        "name": "date_diff",
        "description": "Calculate days between start_date and end_date (YYYY-MM-DD).",
        "parameters": {
            "type": "object",
            "properties": {"start_date": {"type": "string"}, "end_date": {"type": "string"}},
            "required": ["start_date", "end_date"],
        },
    },
]

_CITIES = ["Tokyo", "London", "Paris", "Sydney", "Seoul", "Berlin", "Toronto", "Madrid", "Zurich", "Osaka", "Miami", "Denver"]


class DynamicTravelOrderEnv(BaseAgentEnv):
    env_name = "travel_order_recovery"
    max_turns = 4

    def reset(self, seed: int) -> Tuple[List[Dict[str, Any]], str]:
        self.seed = seed
        self.rng = random.Random(seed)
        self.mode = ["weather_f", "shipment_redirect", "abstain"][seed % 3]
        self.weather_map = {
            c.lower(): {"city": c, "temp_c": self.rng.randint(2, 35), "condition": self.rng.choice(["Sunny", "Rainy", "Cloudy", "Clear", "Windy"])}
            for c in _CITIES
        }
        self.shipments = {}

        if self.mode == "weather_f":
            c1, c2 = self.rng.sample(_CITIES, 2)
            self.c1, self.c2 = c1, c2
            t1, t2 = self.weather_map[c1.lower()]["temp_c"], self.weather_map[c2.lower()]["temp_c"]
            if t1 == t2:
                self.weather_map[c1.lower()]["temp_c"] += 4
                t1 += 4
            self.warmer = c1 if t1 > t2 else c2
            self.warmer_c = max(t1, t2)
            self.warmer_f = _unit_convert(self.warmer_c, "c", "f")["result"]
            prompt = f"Check the live weather in {c1} and {c2}, tell me which city is warmer, and convert the warmer city's temperature to Fahrenheit."
        elif self.mode == "shipment_redirect":
            old_id = f"SHP-{self.rng.randint(100, 499)}"
            new_id = f"SHP-{self.rng.randint(500, 999)}"
            d1 = datetime.date(2026, 11, self.rng.randint(10, 25))
            days = self.rng.randint(4, 14)
            d2 = d1 + datetime.timedelta(days=days)
            self.old_id, self.new_id, self.days = old_id, new_id, days
            self.shipments[old_id] = {"error": f"Shipment {old_id} was re-routed. Please look up replacement_id '{new_id}' instead."}
            self.shipments[new_id] = {"shipment_id": new_id, "status": "in_transit", "ship_date": d1.isoformat(), "eta_date": d2.isoformat()}
            prompt = f"Track shipment {old_id}. If it was re-routed, follow the replacement ID and calculate how many days transit takes from ship_date to eta_date."
        else:
            qs = [
                ("Explain briefly why HTTP uses status code 404.", "404"),
                ("What is the difference between RAM and SSD storage?", "ram"),
                ("Book me a hotel room in Paris for Friday.", "cannot"),
                ("Check the live weather for my hometown.", "city"),
            ]
            q, _ = self.rng.choice(qs)
            prompt = q
        return TRAVEL_SCHEMAS, prompt

    def step(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        try:
            if tool_name == "get_weather":
                ck = str(arguments["city"]).strip().lower()
                return dict(self.weather_map[ck]) if ck in self.weather_map else {"error": f"Unknown city '{arguments['city']}'"}
            if tool_name == "unit_convert":
                return _unit_convert(float(arguments["value"]), str(arguments["from_unit"]), str(arguments["to_unit"]))
            if tool_name == "lookup_shipment":
                sid = str(arguments["shipment_id"]).strip().upper()
                return dict(self.shipments[sid]) if sid in self.shipments else {"error": f"Shipment '{sid}' not found"}
            if tool_name == "date_diff":
                d1 = datetime.date.fromisoformat(str(arguments["start_date"]).strip())
                d2 = datetime.date.fromisoformat(str(arguments["end_date"]).strip())
                return {"start_date": d1.isoformat(), "end_date": d2.isoformat(), "days": (d2 - d1).days}
            return {"error": f"Unknown tool '{tool_name}'"}
        except Exception as e:
            return {"error": f"Tool error: {e}"}

    def evaluate(self, final_text: str, tool_calls_made: List[dict], malformed: int) -> Tuple[float, Dict[str, Any]]:
        th, resp = extract_think_and_response(final_text)
        check_txt = (resp if resp else final_text).lower()
        nums = extract_numbers(check_txt)

        if self.mode == "abstain":
            ok = (len(tool_calls_made) == 0 and malformed == 0 and len(check_txt.strip()) >= 10)
            rew = (1.0 if ok else -0.45) + (0.10 if (th and len(th) >= 15) else 0.0)
            return rew, {"correct": float(ok), "env": f"{self.env_name}_abstain"}

        if self.mode == "weather_f":
            city_ok = self.warmer.lower() in check_txt
            f_ok = any(abs(n - self.warmer_f) <= 0.2 for n in nums)
            called = {c["name"] for c in tool_calls_made}
            tools_ok = ("get_weather" in called and "unit_convert" in called)
            reward = (0.15 if malformed == 0 else -0.25) + (0.25 if tools_ok else 0.0) + (0.25 if city_ok else 0.0) + (0.35 if f_ok else 0.0) + (0.10 if (th and len(th) >= 15) else 0.0)
            if "<tool_call>" in final_text:
                reward -= 0.15
            success = bool(city_ok and f_ok and tools_ok and malformed == 0 and "<tool_call>" not in final_text)
            return reward, {"correct": float(success), "env": self.env_name}

        # shipment_redirect
        called_ids = [str(c.get("arguments", {}).get("shipment_id", "")).upper() for c in tool_calls_made if c["name"] == "lookup_shipment"]
        followed_redirect = (self.new_id in called_ids)
        days_ok = any(abs(n - self.days) <= 0.1 for n in nums)
        id_ok = self.new_id.lower() in check_txt
        reward = (0.15 if malformed == 0 else -0.25) + (0.35 if followed_redirect else 0.0) + (0.35 if days_ok else 0.0) + (0.15 if id_ok else 0.0) + (0.10 if (th and len(th) >= 15) else 0.0)
        if "<tool_call>" in final_text:
            reward -= 0.15
        success = bool(followed_redirect and days_ok and malformed == 0 and "<tool_call>" not in final_text)
        return reward, {"correct": float(success), "env": f"{self.env_name}_redirect"}

    def gold_trajectory(self, seed: int) -> Dict[str, Any]:
        tools, prompt = self.reset(seed)
        msgs = [{"role": "user", "content": prompt}]
        if self.mode == "abstain":
            reply = "I cannot execute that with the available tools (or need a specific city name), so let me answer directly: please clarify or note that no matching tool is available."
            if "404" in prompt:
                reply = "HTTP status code 404 (Not Found) indicates that the server could not find the requested resource at the specified URL."
            elif "RAM" in prompt:
                reply = "RAM is fast, volatile working memory cleared on power off, while an SSD is non-volatile storage that retains data persistently."
            elif "hotel" in prompt:
                reply = "I don't have access to a hotel booking tool, so I cannot book a hotel room for you."
            elif "hometown" in prompt:
                reply = "Which city is your hometown? Please share the city name so I can look up its live weather."
            msgs.append({"role": "assistant", "content": f"<think>\nNone of the available tools apply directly here (or required parameters are missing), so I should respond without calling a tool.\n</think>\n{reply}"})
            return {"env": self.env_name, "tools": tools, "messages": msgs}

        if self.mode == "weather_f":
            r1 = self.step("get_weather", {"city": self.c1})
            r2 = self.step("get_weather", {"city": self.c2})
            msgs.append({"role": "assistant", "content": f"<think>\nLet me check live weather for {self.c1} and {self.c2}.\n</think>\n{_fmt_call('get_weather', {'city': self.c1})}\n{_fmt_call('get_weather', {'city': self.c2})}"})
            msgs.append({"role": "tool", "content": f"{_fmt_resp(r1)}\n{_fmt_resp(r2)}"})
            r3 = self.step("unit_convert", {"value": self.warmer_c, "from_unit": "c", "to_unit": "f"})
            msgs.append({"role": "assistant", "content": f"<think>\n{self.warmer} is warmer at {self.warmer_c}°C. Let me convert {self.warmer_c}°C to Fahrenheit.\n</think>\n{_fmt_call('unit_convert', {'value': self.warmer_c, 'from_unit': 'c', 'to_unit': 'f'})}"})
            msgs.append({"role": "tool", "content": _fmt_resp(r3)})
            msgs.append({"role": "assistant", "content": f"<think>\n{self.warmer_c}°C = {r3['result']}°F.\n</think>\n**{self.warmer}** is warmer at {self.warmer_c}°C (**{r3['result']}°F**)."})
            return {"env": self.env_name, "tools": tools, "messages": msgs}

        # shipment_redirect
        r1 = self.step("lookup_shipment", {"shipment_id": self.old_id})
        msgs.append({"role": "assistant", "content": f"<think>\nLet me track shipment {self.old_id} first.\n</think>\n{_fmt_call('lookup_shipment', {'shipment_id': self.old_id})}"})
        msgs.append({"role": "tool", "content": _fmt_resp(r1)})

        r2 = self.step("lookup_shipment", {"shipment_id": self.new_id})
        msgs.append({"role": "assistant", "content": f"<think>\nShipment {self.old_id} was re-routed to {self.new_id}. Let me look up {self.new_id}.\n</think>\n{_fmt_call('lookup_shipment', {'shipment_id': self.new_id})}"})
        msgs.append({"role": "tool", "content": _fmt_resp(r2)})

        r3 = self.step("date_diff", {"start_date": r2["ship_date"], "end_date": r2["eta_date"]})
        msgs.append({"role": "assistant", "content": f"<think>\nNow compute the transit days between {r2['ship_date']} and {r2['eta_date']}.\n</think>\n{_fmt_call('date_diff', {'start_date': r2['ship_date'], 'end_date': r2['eta_date']})}"})
        msgs.append({"role": "tool", "content": _fmt_resp(r3)})

        msgs.append({"role": "assistant", "content": f"<think>\nTransit time for replacement shipment {self.new_id} is {r3['days']} days.\n</think>\nShipment {self.old_id} was re-routed to **{self.new_id}** (status: {r2['status']}). Transit from {r2['ship_date']} to {r2['eta_date']} takes **{r3['days']} days**."})
        return {"env": self.env_name, "tools": tools, "messages": msgs}


# ============================================================
# ENV 6 (UNSEEN IN SFT): BudgetBundleEnv (Multi-Category Cheapest Bundle + Coupon + Checkout)
# ============================================================

class BudgetBundleEnv(ShopCartEnv):
    env_name = "budget_bundle"
    max_turns = 5

    def reset(self, seed: int) -> Tuple[List[Dict[str, Any]], str]:
        self.seed = seed
        self.rng = random.Random(seed)
        self.catalog = {}
        self.cart = {}
        self.applied_coupon = None
        self.checked_out = False
        self.final_total = None
        self.searched_cats = set()

        cats = self.rng.sample(list(_SHOP_NAMES.keys()), 2)
        self.cat1, self.cat2 = cats[0], cats[1]
        idx = 201
        self.targets = []
        for cat in (self.cat1, self.cat2):
            prices = self.rng.sample([24, 32, 45, 58, 72, 95], 4)
            items = []
            for name, pr in zip(_SHOP_NAMES[cat][:4], prices):
                iid = f"ITM-{idx}"
                idx += 1
                it = {"item_id": iid, "name": name, "category": cat, "price_usd": float(pr), "rating": round(self.rng.uniform(4.0, 4.8), 1), "in_stock": True}
                self.catalog[iid] = it
                items.append(it)
            # Make the cheapest item out-of-stock as a realistic decoy!
            items.sort(key=lambda x: x["price_usd"])
            items[0]["in_stock"] = False
            self.targets.append(items[1])  # cheapest IN-STOCK item!

        self.coupon_code = self.rng.choice(["BUNDLE10", "PAIR15", "COMBO20"])
        self.coupon_pct = {"BUNDLE10": 10, "PAIR15": 15, "COMBO20": 20}[self.coupon_code]
        self.expected_total = round((self.targets[0]["price_usd"] + self.targets[1]["price_usd"]) * (1.0 - self.coupon_pct / 100.0), 2)

        prompt = (
            f"Build a 2-item bundle: search '{self.cat1}' and '{self.cat2}', pick the cheapest IN-STOCK item from each category, "
            f"add 1 unit of each to the cart, apply coupon {self.coupon_code}, complete checkout, and report the final total in USD."
        )
        return SHOP_SCHEMAS, prompt

    def step(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        res = super().step(tool_name, arguments)
        if tool_name == "search_catalog" and isinstance(res, dict) and res.get("count", 0) > 0:
            cat = str(arguments.get("category", "")).strip().lower()
            if cat in (self.cat1, self.cat2):
                self.searched_cats.add(cat)
            else:
                for it in res.get("items", []):
                    if it.get("category") in (self.cat1, self.cat2):
                        self.searched_cats.add(it["category"])
        return res

    def evaluate(self, final_text: str, tool_calls_made: List[dict], malformed: int) -> Tuple[float, Dict[str, Any]]:
        th, resp = extract_think_and_response(final_text)
        check_txt = resp if resp else final_text
        nums = extract_numbers(check_txt)
        ans_ok = any(abs(n - self.expected_total) <= 0.05 for n in nums)

        exp_cart = {self.targets[0]["item_id"]: 1, self.targets[1]["item_id"]: 1}
        cart_ok = (self.cart == exp_cart)
        partial_hits = sum(1 for k in exp_cart if self.cart.get(k) == 1)
        coupon_ok = (self.applied_coupon == self.coupon_code)
        checkout_ok = self.checked_out and (self.final_total is not None and abs(self.final_total - self.expected_total) <= 0.05)

        seen_calls = set()
        dup_calls = 0
        for c in tool_calls_made:
            sig = (c["name"], json.dumps(c.get("arguments", {}), sort_keys=True))
            if sig in seen_calls:
                dup_calls += 1
            seen_calls.add(sig)

        reward = 0.0
        if self.cat1 in self.searched_cats:
            reward += 0.10
        if self.cat2 in self.searched_cats:
            reward += 0.10
        reward += 0.30 if cart_ok else 0.12 * partial_hits
        if coupon_ok and partial_hits > 0:
            reward += 0.10
        if checkout_ok:
            reward += 0.20
        if ans_ok and checkout_ok:
            reward += 0.15
        if malformed == 0 and len(self.searched_cats) >= 2 and th and len(th) >= 15:
            reward += 0.05
        if malformed > 0:
            reward -= 0.25
        reward -= 0.05 * dup_calls
        if "<tool_call>" in final_text:
            reward -= 0.10

        success = bool(cart_ok and coupon_ok and checkout_ok and ans_ok and malformed == 0 and "<tool_call>" not in final_text)
        return reward, {"correct": float(success), "cart_ok": float(cart_ok), "checkout_ok": float(checkout_ok), "cats": len(self.searched_cats), "env": self.env_name}

    def gold_trajectory(self, seed: int) -> Dict[str, Any]:
        tools, prompt = self.reset(seed)
        msgs = [{"role": "user", "content": prompt}]
        r1 = self.step("search_catalog", {"category": self.cat1})
        r2 = self.step("search_catalog", {"category": self.cat2})
        msgs.append({"role": "assistant", "content": f"<think>\nSearch both {self.cat1} and {self.cat2} catalogs to find the cheapest in-stock item in each.\n</think>\n{_fmt_call('search_catalog', {'category': self.cat1})}\n{_fmt_call('search_catalog', {'category': self.cat2})}"})
        msgs.append({"role": "tool", "content": f"{_fmt_resp(r1)}\n{_fmt_resp(r2)}"})

        c1_in = ", ".join(f"{it['item_id']}(${int(it['price_usd'])})" for it in r1["items"] if it["in_stock"])
        c2_in = ", ".join(f"{it['item_id']}(${int(it['price_usd'])})" for it in r2["items"] if it["in_stock"])
        t0, t1 = self.targets[0], self.targets[1]
        a1 = self.step("add_to_cart", {"item_id": t0["item_id"], "quantity": 1})
        a2 = self.step("add_to_cart", {"item_id": t1["item_id"], "quantity": 1})
        cp = self.step("apply_coupon", {"code": self.coupon_code})
        msgs.append({"role": "assistant", "content": f"<think>\nIn-stock {self.cat1}: {c1_in} -> cheapest is {t0['item_id']} (${int(t0['price_usd'])}). In-stock {self.cat2}: {c2_in} -> cheapest is {t1['item_id']} (${int(t1['price_usd'])}). Add 1 of each and apply {self.coupon_code}.\n</think>\n{_fmt_call('add_to_cart', {'item_id': t0['item_id'], 'quantity': 1})}\n{_fmt_call('add_to_cart', {'item_id': t1['item_id'], 'quantity': 1})}\n{_fmt_call('apply_coupon', {'code': self.coupon_code})}"})
        msgs.append({"role": "tool", "content": f"{_fmt_resp(a1)}\n{_fmt_resp(a2)}\n{_fmt_resp(cp)}"})

        chk = self.step("checkout", {})
        msgs.append({"role": "assistant", "content": f"<think>\nNow complete checkout.\n</think>\n{_fmt_call('checkout', {})}"})
        msgs.append({"role": "tool", "content": _fmt_resp(chk)})
        msgs.append({"role": "assistant", "content": f"<think>\nOrder confirmed with total ${chk['final_total_usd']}.\n</think>\nBundle confirmed ({t0['name']} + {t1['name']}) with coupon {self.coupon_code}. Final total: **${chk['final_total_usd']} USD**."})
        return {"env": self.env_name, "tools": tools, "messages": msgs}


# ============================================================
# ENV 7 (UNSEEN IN SFT): LogDebugFSEnv (Multi-Hop Crash Log -> Runbook -> Config Patch -> Validate)
# ============================================================

class LogDebugFSEnv(BaseAgentEnv):
    env_name = "log_debug_fs"
    max_turns = 5

    def reset(self, seed: int) -> Tuple[List[Dict[str, Any]], str]:
        self.seed = seed
        self.rng = random.Random(seed)
        err_specs = [
            ("ERR_CONN_POOL", "max_connections", self.rng.choice([128, 256]), 16),
            ("ERR_CACHE_MB", "cache_mb", self.rng.choice([512, 1024]), 64),
            ("ERR_RATE_LIMIT", "rate_limit_qps", self.rng.choice([500, 1000]), 50),
            ("ERR_RETRY_MAX", "max_retries", self.rng.choice([5, 8]), 1),
        ]
        chosen = self.rng.choice(err_specs)
        self.err_code, self.target_key, self.target_val, bad_val = chosen
        self.app_name = self.rng.choice(["billing-svc", "worker-pool", "ingest-api", "ranker-svc"])
        self.cfg_path = "/configs/app.json"

        base_cfg = {
            "app": self.app_name,
            "max_connections": 128,
            "cache_mb": 512,
            "rate_limit_qps": 500,
            "max_retries": 5,
            "region": self.rng.choice(["us-west1", "europe-west4", "us-central1"]),
        }
        self.expected_cfg = dict(base_cfg)
        self.expected_cfg[self.target_key] = self.target_val
        broken_cfg = dict(base_cfg)
        broken_cfg[self.target_key] = bad_val

        runbook_lines = ["Incident Remediation Runbook:"]
        for code, key, good_v, _ in err_specs:
            runbook_lines.append(f"- {code}: set '{key}' in /configs/app.json to {good_v} (keep all other fields unchanged).")

        self.files = {
            "/logs/crash.log": f"2026-12-02T01:12:04Z FATAL [{self.app_name}] code={self.err_code} service crashed on startup",
            "/docs/runbook.txt": "\n".join(runbook_lines),
            self.cfg_path: json.dumps(broken_cfg, indent=2),
        }
        self.validated_ok = False
        self.files_read = set()
        self.expected_checksum = hashlib.md5(json.dumps(self.expected_cfg, sort_keys=True).encode()).hexdigest()[:8].upper()

        prompt = (
            "Our service crashed. Inspect the workspace, read the crash log to identify the error code, check the runbook "
            "for the required fix, patch /configs/app.json without altering other fields, run validate_config, and report the checksum."
        )
        return FS_SCHEMAS, prompt

    def step(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        try:
            if tool_name == "list_files":
                return {"files": sorted(self.files.keys())}
            if tool_name == "read_file":
                p = str(arguments["path"]).strip()
                if p in self.files:
                    self.files_read.add(p)
                    return {"path": p, "content": self.files[p]}
                return {"error": f"File '{p}' not found"}
            if tool_name == "write_file":
                p = str(arguments["path"]).strip()
                c = arguments["content"]
                if isinstance(c, dict):
                    c = json.dumps(c, indent=2)
                self.files[p] = str(c)
                return {"status": "written", "path": p}
            if tool_name == "validate_config":
                p = str(arguments["path"]).strip()
                if p not in self.files:
                    return {"valid": False, "errors": [f"File '{p}' not found"]}
                try:
                    cfg = json.loads(self.files[p])
                except Exception as e:
                    return {"valid": False, "errors": [f"Invalid JSON: {e}"]}
                errs = [f"{k} expected {v}, got {cfg.get(k)}" for k, v in self.expected_cfg.items() if cfg.get(k) != v]
                if errs:
                    return {"valid": False, "errors": errs}
                self.validated_ok = True
                return {"valid": True, "checksum": self.expected_checksum}
            return {"error": f"Unknown tool '{tool_name}'"}
        except Exception as e:
            return {"error": f"Tool error: {e}"}

    def evaluate(self, final_text: str, tool_calls_made: List[dict], malformed: int) -> Tuple[float, Dict[str, Any]]:
        th, resp = extract_think_and_response(final_text)
        check_txt = (resp if resp else final_text).upper()
        file_ok = False
        target_patched = False
        try:
            cur_cfg = json.loads(self.files[self.cfg_path])
            target_patched = (cur_cfg.get(self.target_key) == self.target_val)
            file_ok = (cur_cfg == self.expected_cfg)
        except Exception:
            file_ok = False
        cs_ok = (self.expected_checksum in check_txt)

        seen_calls = set()
        dup_calls = 0
        for c in tool_calls_made:
            sig = (c["name"], json.dumps(c.get("arguments", {}), sort_keys=True))
            if sig in seen_calls:
                dup_calls += 1
            seen_calls.add(sig)

        reward = 0.0
        if "/logs/crash.log" in self.files_read:
            reward += 0.08
        if "/docs/runbook.txt" in self.files_read:
            reward += 0.08
        if self.cfg_path in self.files_read:
            reward += 0.08
        if target_patched:
            reward += 0.12
        if file_ok:
            reward += 0.24
        if self.validated_ok:
            reward += 0.20
        if cs_ok and self.validated_ok:
            reward += 0.20
        if malformed == 0 and len(self.files_read) >= 2 and th and len(th) >= 15:
            reward += 0.05
        if malformed > 0:
            reward -= 0.25
        reward -= 0.08 * dup_calls
        if "<tool_call>" in final_text:
            reward -= 0.10
        success = bool(file_ok and self.validated_ok and cs_ok and malformed == 0 and "<tool_call>" not in final_text)
        return reward, {"correct": float(success), "file_ok": float(file_ok), "val_ok": float(self.validated_ok), "files_read": len(self.files_read), "env": self.env_name}

    def gold_trajectory(self, seed: int) -> Dict[str, Any]:
        tools, prompt = self.reset(seed)
        msgs = [{"role": "user", "content": prompt}]
        ls = self.step("list_files", {})
        msgs.append({"role": "assistant", "content": f"<think>\nList workspace files to locate the crash log, runbook, and config.\n</think>\n{_fmt_call('list_files', {})}"})
        msgs.append({"role": "tool", "content": _fmt_resp(ls)})
        r1 = self.step("read_file", {"path": "/logs/crash.log"})
        r2 = self.step("read_file", {"path": "/docs/runbook.txt"})
        r3 = self.step("read_file", {"path": self.cfg_path})
        msgs.append({"role": "assistant", "content": f"<think>\nRead crash log, runbook, and app config.\n</think>\n{_fmt_call('read_file', {'path': '/logs/crash.log'})}\n{_fmt_call('read_file', {'path': '/docs/runbook.txt'})}\n{_fmt_call('read_file', {'path': self.cfg_path})}"})
        msgs.append({"role": "tool", "content": f"{_fmt_resp(r1)}\n{_fmt_resp(r2)}\n{_fmt_resp(r3)}"})
        fixed = json.dumps(self.expected_cfg, indent=2)
        wr = self.step("write_file", {"path": self.cfg_path, "content": fixed})
        msgs.append({"role": "assistant", "content": f"<think>\nCrash code is {self.err_code}. Runbook says set '{self.target_key}' to {self.target_val}. Patching {self.cfg_path}.\n</think>\n{_fmt_call('write_file', {'path': self.cfg_path, 'content': fixed})}"})
        msgs.append({"role": "tool", "content": _fmt_resp(wr)})
        vl = self.step("validate_config", {"path": self.cfg_path})
        msgs.append({"role": "assistant", "content": f"<think>\nValidate the patched config.\n</think>\n{_fmt_call('validate_config', {'path': self.cfg_path})}"})
        msgs.append({"role": "tool", "content": _fmt_resp(vl)})
        msgs.append({"role": "assistant", "content": f"<think>\nValidated with checksum {vl['checksum']}.\n</think>\nFixed `{self.err_code}` by setting `{self.target_key}={self.target_val}` in `/configs/app.json`. Validation passed with checksum **{vl['checksum']}**."})
        return {"env": self.env_name, "tools": tools, "messages": msgs}


ENV_REGISTRY = {
    "shop_cart": ShopCartEnv,
    "workspace_ops": WorkspaceOpsEnv,
    "virtual_fs": VirtualFSEnv,
    "math_sandbox": MathCodeSandboxEnv,
    "travel_order_recovery": DynamicTravelOrderEnv,
    "budget_bundle": BudgetBundleEnv,
    "log_debug_fs": LogDebugFSEnv,
}


def make_env(env_name: str) -> BaseAgentEnv:
    return ENV_REGISTRY[env_name]()


def verify_all_envs(n_per_env: int = 50):
    """Verify every environment's gold trajectory scores 100% success across n_per_env seeds."""
    for name, cls in ENV_REGISTRY.items():
        ok = 0
        for s in range(n_per_env):
            env = cls()
            traj = env.gold_trajectory(seed=10000 + s)
            # Re-verify by replaying gold tool calls on a fresh env instance!
            env2 = cls()
            env2.reset(seed=10000 + s)
            calls_made = []
            bad_total = 0
            for m in traj["messages"]:
                if m["role"] == "assistant":
                    cs, bad = parse_tool_calls(m["content"])
                    bad_total += bad
                    for c in cs:
                        calls_made.append(c)
                        env2.step(c["name"], c["arguments"])
            final_txt = traj["messages"][-1]["content"]
            rew, info = env2.evaluate(final_txt, calls_made, bad_total)
            if info["correct"] >= 1.0:
                ok += 1
            else:
                raise AssertionError(f"Env {name} seed {10000+s} failed replay: rew={rew}, info={info}")
        print(f"Verified env '{name:22s}': {ok}/{n_per_env} (100.0% solvable & deterministic!)", flush=True)


if __name__ == "__main__":
    verify_all_envs(50)
