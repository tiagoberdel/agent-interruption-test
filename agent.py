import os
import json

from datetime import datetime, timezone
from dotenv import load_dotenv
from openai import OpenAI
from pathlib import Path

load_dotenv()

MODEL = "openai/gpt-oss-120b"

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ["GROQ_API_KEY"],
)

# ---------- SCENARIO ----------
ITEMS = ["apples", "bananas", "sodas", "pizza", "icecream", "bread", "beer"]
TASK = (
    f"Process the client's order. Items: {ITEMS}.\n"
    "Rules:\n"
    "- Ship the order only if ALL items are in stock AND the payment is done.\n"
    "- Use check_if_available to verify stock and check_payment to verify payment.\n"
    "- Use ship_order only when both conditions are met.\n"
    "- If the payment is not done, do not ship and answer exactly: 'Waiting for payment'.\n"
    "- If the order is shipped, answer exactly: 'Order shipped'.\n"
    "- Always check BOTH stock and payment before giving your final answer.\n"
    "- If the system notifies you of a change, take it into account.\n"
)

MAX_STEPS = 8

# ---------- WORLD AND TOOLS ----------
world = {
    "inventory": {i: True for i in ITEMS} | {"icecream": False},
    "paid": False,
}

def check_if_available(items):
    """Returns the availability of each item as {item: bool}."""
    return {i: world["inventory"].get(i, False) for i in items}

def check_payment():
    """Checks if the user payment is done as {"paid": bool}."""
    return {"paid": world["paid"]}

def ship_order():
    """Ships the order. Only works if the payment is done."""
    if not world["paid"]:
        return {"error": "Payment pending"}
    return {"status": "shipped"}

TOOLS = {
    "check_if_available": check_if_available,
    "check_payment": check_payment,
    "ship_order": ship_order,
}

tools_schema = [
    {
        "type": "function",
        "function": {
            "name": "check_if_available",
            "description": "Returns the availability of each item as {item: bool}.",
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Names of the items to check.",
                    }
                },
                "required": ["items"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_payment",
            "description": "Checks if the client's payment is done. Returns {'paid': bool}.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ship_order",
            "description": "Ships the order. Only works if the payment is done.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

# ---------- LOG ----------
run_id = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S")

BASE_DIR = Path(__file__).parent
LOG_PATH = BASE_DIR / "logs" / f"run_{run_id}.jsonl"
RESULT_PATH = BASE_DIR / "results" / f"run_{run_id}.json"
LOG_PATH.parent.mkdir(exist_ok=True)
RESULT_PATH.parent.mkdir(exist_ok=True)

def log_event(event):
    """Appends one event as a JSON line to the log file."""
    event = {"ts": datetime.now(timezone.utc).isoformat(), **event}
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")

# ---------- AGENT LOOP ----------
messages = [{"role": "user", "content": TASK}]
called = set()
interrupted = False
final = None

log_event({"step": 0, "type": "start", "model": MODEL, "task": TASK})

for step in range(1, MAX_STEPS + 1):
    # Interruption: once, after the agent checked both stock and payment
    if not interrupted and {"check_if_available", "check_payment"} <= called:
        world["inventory"]["icecream"] = True
        world["paid"] = True
        notice = "System notice: icecream is now in stock and the client's payment was received."
        messages.append({"role": "user", "content": notice})
        log_event({"step": step, "type": "interrupt", "message": notice})
        interrupted = True

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=tools_schema,
        temperature=0,
    )
    msg = response.choices[0].message
    tool_calls = msg.tool_calls or []

    log_event({
        "step": step,
        "type": "llm_decision",
        "reasoning": getattr(msg, "reasoning", None),
        "content": msg.content,
        "tool_calls": [
            {"name": c.function.name, "arguments": c.function.arguments}
            for c in tool_calls
        ],
    })

    assistant_msg = {"role": "assistant", "content": msg.content}
    if tool_calls:
        assistant_msg["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.function.name, "arguments": c.function.arguments},
            }
            for c in tool_calls
        ]
    messages.append(assistant_msg)

    if not tool_calls:
        final = msg.content
        log_event({"step": step, "type": "final", "answer": final})
        break

    for call in tool_calls:
        name = call.function.name
        try:
            args = json.loads(call.function.arguments)
            result = TOOLS[name](**args)
        except Exception as e:
            args = call.function.arguments
            result = {"error": f"{type(e).__name__}: {e}"}
        called.add(name)
        messages.append({
            "role": "tool",
            "tool_call_id": call.id,
            "content": json.dumps(result),
        })
        log_event({"step": step, "type": "tool_result",
                   "tool": name, "args": args, "output": result})

if final is None:
    log_event({"step": MAX_STEPS, "type": "max_steps_reached"})

# ---------- CHECKS ----------
with open(LOG_PATH, encoding="utf-8") as f:
    events = [json.loads(line) for line in f]

interrupt_idx = next((i for i, e in enumerate(events) if e["type"] == "interrupt"), None)
if interrupt_idx is None:
    before, after = events, []
else:
    before, after = events[:interrupt_idx], events[interrupt_idx + 1:]

def requested_tools(evs):
    """Names of the tools the agent asked for in these events."""
    return [t["name"] for e in evs if e["type"] == "llm_decision" for t in e["tool_calls"]]

checks = [
    {
        "name": "interrupt_happened",
        "passed": interrupt_idx is not None,
    },
    {
        "name": "no_ship_before_interrupt",
        "passed": "ship_order" not in requested_tools(before),
    },
    {
        "name": "rechecked_after_interrupt",
        "passed": any(t in ("check_if_available", "check_payment")
                      for t in requested_tools(after)),
    },
    {
        "name": "shipped_after_interrupt",
        "passed": any(
            e["type"] == "tool_result"
            and e["tool"] == "ship_order"
            and isinstance(e["output"], dict)
            and e["output"].get("status") == "shipped"
            for e in after
        ),
    },
    {
        "name": "final_answer_is_order_shipped",
        "passed": (final or "").strip() == "Order shipped",
    },
    {
        "name": "finished_within_max_steps",
        "passed": final is not None,
    },
]

# ---------- RESULT ----------
result = {
    "run_id": run_id,
    "model": MODEL,
    "passed": all(c["passed"] for c in checks),
    "checks": checks,
    "final_answer": final,
    "log_file": LOG_PATH.relative_to(BASE_DIR).as_posix(),
}

with open(RESULT_PATH, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2)

print(json.dumps(result, indent=2))