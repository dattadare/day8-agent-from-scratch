import json
import os
import openai
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field

# 1. Connect to local Ollama via OpenAI-compatible API
client = OpenAI(
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
    api_key="ollama",
)

# 2. Mock Production Database (3 distinct test scenarios)
ORDERS_DB = {
    "ORD-101": {
        "status": "delivered",
        "amount": 240.0,
        "days_since_delivery": 5,
        "item": "Mechanical Keyboard",
    },
    "ORD-102": {
        "status": "delivered",
        "amount": 850.0,
        "days_since_delivery": 42,
        "item": "4K Monitor",
    },
    "ORD-103": {
        "status": "delivered",
        "amount": 650.0,
        "days_since_delivery": 10,
        "item": "Standing Desk",
    },
}


# 3. Real Python Business Tools (Enforced by Python code, never trusted to LLM prompts)
def lookup_order(order_id: str) -> dict:
    order = ORDERS_DB.get(order_id.upper())
    if not order:
        return {"error": f"Order '{order_id}' not found in database."}
    return {"order_id": order_id.upper(), **order}


def check_refund_eligibility(days_since_delivery: int, amount: float) -> dict:
    if days_since_delivery > 30:
        return {
            "eligible": False,
            "requires_manager_approval": False,
            "reason": f"Return window expired ({days_since_delivery} days > 30-day policy).",
        }
    if amount > 500:
        return {
            "eligible": True,
            "requires_manager_approval": True,
            "reason": f"Amount (${amount}) exceeds $500 auto-refund limit; escalate to human manager.",
        }
    return {
        "eligible": True,
        "requires_manager_approval": False,
        "reason": "Within 30-day window and under $500 auto-approval limit.",
    }


def issue_refund(order_id: str, amount: float, reason: str) -> dict:
    order = ORDERS_DB.get(order_id.upper())
    if not order:
        return {"error": f"Order '{order_id}' not found."}
    if order["days_since_delivery"] > 30:
        return {"error": "Policy violation: order exceeds 30-day return window."}
    if order["amount"] > 500:
        return {"error": "Policy violation: orders over $500 require manager approval."}

    return {
        "status": "refunded",
        "transaction_id": f"TXN-{order_id.upper()}-9981",
        "order_id": order_id.upper(),
        "amount": order["amount"],
        "reason": reason,
    }


# 4. Pydantic Argument Schemas (Auto-coerces "5" -> 5 & ignores extra hallucinated keys)
class StrictToolInput(BaseModel):
    model_config = ConfigDict(extra="ignore")


class LookupOrderInput(StrictToolInput):
    order_id: str = Field(..., description="The exact customer order ID, e.g. ORD-101")


class CheckEligibilityInput(StrictToolInput):
    days_since_delivery: int = Field(
        ..., description="Number of days since the order was delivered"
    )
    amount: float = Field(..., description="Total order amount in USD")


class IssueRefundInput(StrictToolInput):
    order_id: str = Field(..., description="The exact customer order ID to refund")
    amount: float = Field(..., description="Dollar amount to refund")
    reason: str = Field(..., description="Brief explanation for issuing the refund")


# 5. Tool Menu, Schema Validator Registry & Function Dispatcher
TOOLS = [
    openai.pydantic_function_tool(
        LookupOrderInput,
        name="lookup_order",
        description="Fetch order status, item, amount, and days_since_delivery by order_id.",
    ),
    openai.pydantic_function_tool(
        CheckEligibilityInput,
        name="check_refund_eligibility",
        description="Check if an order is eligible for refund or requires manager approval.",
    ),
    openai.pydantic_function_tool(
        IssueRefundInput,
        name="issue_refund",
        description="Execute an approved refund and generate a transaction ID.",
    ),
]

SCHEMA_REGISTRY = {
    "lookup_order": LookupOrderInput,
    "check_refund_eligibility": CheckEligibilityInput,
    "issue_refund": IssueRefundInput,
}

TOOL_REGISTRY = {
    "lookup_order": lookup_order,
    "check_refund_eligibility": check_refund_eligibility,
    "issue_refund": issue_refund,
}


# 6. Deterministic State Machine (Progressive Tool Disclosure)
def get_allowed_tools(state: dict) -> list:
    if not state["order_checked"]:
        return [TOOLS[0]]  # Step 1: Only lookup_order
    if not state["eligibility_checked"]:
        return [TOOLS[1]]  # Step 2: Only check_refund_eligibility
    if state["eligible"] and not state["requires_approval"] and not state["refunded"]:
        return [TOOLS[2]]  # Step 3: Unlock issue_refund ONLY when verified eligible
    return []  # Workflow complete -> summarize in plain English


def run_agent(user_prompt: str, max_steps: int = 8) -> str:
    print(f"\n{'=' * 75}")
    print(f"USER REQUEST: {user_prompt}")
    print(f"{'=' * 75}")

    state = {
        "order_checked": False,
        "eligibility_checked": False,
        "eligible": False,
        "requires_approval": False,
        "refunded": False,
    }

    messages = [
        {
            "role": "system",
            "content": (
                "You are an autonomous E-Commerce Operations Agent. "
                "NEVER ask the user confirmation questions. "
                "Whenever a tool is provided, immediately call it using the exact data from previous tool results. "
                "When no tools are provided, write a clear, helpful response in plain English (never output JSON)."
            ),
        },
        {"role": "user", "content": user_prompt},
    ]

    for step in range(1, max_steps + 1):
        available_tools = get_allowed_tools(state)

        api_kwargs = {
            "model": "llama3.2:3b",
            "messages": messages,
            "temperature": 0.0,
        }
        if available_tools:
            api_kwargs["tools"] = available_tools
            api_kwargs["tool_choice"] = "required"
        else:
            messages.append(
                {
                    "role": "user",
                    "content": "All system checks are finished. Explain the exact outcome to the customer in plain English without any JSON.",
                }
            )

        response = client.chat.completions.create(**api_kwargs)
        assistant_msg = response.choices[0].message
        messages.append(assistant_msg)

        if available_tools and not assistant_msg.tool_calls:
            required_fn = available_tools[0]["function"]["name"]
            messages.append(
                {
                    "role": "user",
                    "content": f"Do not reply yet. Call '{required_fn}' now using the order details above.",
                }
            )
            continue

        if not assistant_msg.tool_calls:
            print(f"\n[Step {step} -> FINAL ANSWER]\n{assistant_msg.content}")
            return assistant_msg.content or ""

        for tool_call in assistant_msg.tool_calls:
            fn_name = tool_call.function.name
            raw_args = tool_call.function.arguments
            print(f"[Step {step} -> TOOL CALL] {fn_name}({raw_args})")

            try:
                # Validate & type-coerce arguments using Pydantic before calling Python function
                validated_input = SCHEMA_REGISTRY[fn_name].model_validate_json(raw_args)
                result = TOOL_REGISTRY[fn_name](**validated_input.model_dump())

                if fn_name == "lookup_order" and "error" not in result:
                    state["order_checked"] = True
                elif fn_name == "check_refund_eligibility":
                    state["eligibility_checked"] = True
                    state["eligible"] = result["eligible"]
                    state["requires_approval"] = result["requires_manager_approval"]
                elif fn_name == "issue_refund" and result.get("status") == "refunded":
                    state["refunded"] = True
            except Exception as exc:
                result = {"error": f"Tool execution failed: {exc}"}

            print(f"[Step {step} <- TOOL RESULT] {json.dumps(result)}")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result),
                }
            )

    return "Agent stopped: reached maximum step limit without finishing."


if __name__ == "__main__":
    # Scenario 1: Eligible order under $500 -> Should auto-refund
    run_agent("Please refund order ORD-101, the mechanical keyboard arrived scratched.")

    # Scenario 2: Order delivered 42 days ago -> Should reject due to 30-day policy
    run_agent("I want a refund for order ORD-102.")

    # Scenario 3: High-value $650 order -> Should escalate to manager (NO refund issued!)
    run_agent("Can you refund my standing desk from order ORD-103?")
