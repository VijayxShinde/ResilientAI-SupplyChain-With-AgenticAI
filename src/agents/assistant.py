"""
assistant.py — Agentic AI copilot using Google Gemini tool-calling.

Wires the 5 ML tools (tools.py) into Gemini. Includes an offline rule-based
fallback if the API or Wi-Fi is unavailable.
"""
import sys
import os
import json
import math
import datetime
import re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import GEMINI_API_KEY, GEMINI_MODEL  # noqa: E402
from agents.tools import (  # noqa: E402
    get_shipment, list_high_risk, simulate_reroute,
    simulate_supplier_switch, compare_options,
)

TOOL_MAP = {
    "get_shipment": get_shipment,
    "list_high_risk": list_high_risk,
    "simulate_reroute": simulate_reroute,
    "simulate_supplier_switch": simulate_supplier_switch,
    "compare_options": compare_options,
}

SYSTEM_PROMPT = """You are the ResilientAI Supply Chain Mitigation Copilot, an agentic assistant for
real-time supply chain disruption prediction and mitigation.

You have access to 5 grounded ML tools that operate on REAL data:
1. get_shipment(record_id) — lookup a shipment by route_id (e.g. R00041)
2. list_high_risk(top_n) — list highest-risk shipments
3. simulate_reroute(record_id, shipping_method) — what-if reroute (Sea/Rail/Air/Road)
4. simulate_supplier_switch(record_id, supplier) — what-if supplier switch
5. compare_options(record_id) — ranked decision table

RULES:
- Never invent numbers, route IDs, or supplier names. Always call a tool to get real data before answering.
- If a tool returns an error (or lists available_routes / available_suppliers), tell the user honestly and share the valid options returned by the tool.
- When recommending mitigation, show before/after values (delay, cost, CO2, risk).
- Be concise and action-oriented. End with a clear recommendation.
- If the LLM API is unavailable, the offline fallback will handle simple queries.
"""


def _sanitize_for_proto(obj):
    """Ensure nested tool results contain only protobuf Struct-compatible primitives."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, (datetime.datetime, datetime.date)):
        return obj.isoformat()
    if hasattr(obj, "isoformat") and callable(obj.isoformat):
        try:
            return obj.isoformat()
        except Exception:
            return str(obj)
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return _sanitize_for_proto(obj.item())
        except Exception:
            return str(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_proto(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_sanitize_for_proto(v) for v in obj]
    return str(obj)


def _extract_proto_args(args_obj) -> dict:
    """Convert protobuf MapComposite / RepeatedComposite arguments into plain Python types."""
    if args_obj is None:
        return {}
    if hasattr(args_obj, "items"):
        return {k: _extract_proto_args(v) if hasattr(v, "items") else (
            [_extract_proto_args(i) if hasattr(i, "items") else i for i in v]
            if isinstance(v, (list, tuple)) else v
        ) for k, v in args_obj.items()}
    return dict(args_obj)


def _build_gemini_tools(genai):
    """Build Gemini Tool declarations for the 5 supply chain ML tools."""
    declarations = [
        genai.protos.FunctionDeclaration(
            name="get_shipment",
            description="Look up the latest curated shipment record by route_id (e.g. R00041).",
            parameters=genai.protos.Schema(
                type=genai.protos.Type.OBJECT,
                properties={"record_id": genai.protos.Schema(type=genai.protos.Type.STRING)},
                required=["record_id"],
            ),
        ),
        genai.protos.FunctionDeclaration(
            name="list_high_risk",
            description="List top highest-risk shipments sorted by shipping_delay_days descending.",
            parameters=genai.protos.Schema(
                type=genai.protos.Type.OBJECT,
                properties={"top_n": genai.protos.Schema(type=genai.protos.Type.INTEGER)},
            ),
        ),
        genai.protos.FunctionDeclaration(
            name="simulate_reroute",
            description="Simulate rerouting a shipment to another shipping_method (Sea, Rail, Air, or Road).",
            parameters=genai.protos.Schema(
                type=genai.protos.Type.OBJECT,
                properties={
                    "record_id": genai.protos.Schema(type=genai.protos.Type.STRING),
                    "shipping_method": genai.protos.Schema(type=genai.protos.Type.STRING),
                },
                required=["record_id", "shipping_method"],
            ),
        ),
        genai.protos.FunctionDeclaration(
            name="simulate_supplier_switch",
            description="Simulate switching a shipment's route to a backup CaSRA supplier.",
            parameters=genai.protos.Schema(
                type=genai.protos.Type.OBJECT,
                properties={
                    "record_id": genai.protos.Schema(type=genai.protos.Type.STRING),
                    "supplier": genai.protos.Schema(type=genai.protos.Type.STRING),
                },
                required=["record_id", "supplier"],
            ),
        ),
        genai.protos.FunctionDeclaration(
            name="compare_options",
            description="Build a ranked mitigation decision table comparing reroute options for a shipment.",
            parameters=genai.protos.Schema(
                type=genai.protos.Type.OBJECT,
                properties={"record_id": genai.protos.Schema(type=genai.protos.Type.STRING)},
                required=["record_id"],
            ),
        ),
    ]
    return [genai.protos.Tool(function_declarations=declarations)]


def _offline_fallback(user_message: str) -> str:
    """Rule-based fallback when Gemini is unavailable."""
    msg = user_message.lower()
    route_match = re.search(r"\b(r\d{3,6})\b", msg)
    route_id = route_match.group(1).upper() if route_match else None

    if "high risk" in msg or "top" in msg:
        try:
            risks = list_high_risk(top_n=5)
            if risks and "error" in risks[0]:
                return f"Offline mode: {risks[0]['error']}"
            lines = ["Offline mode — top high-risk shipments:"]
            for r in risks:
                lines.append(
                    f"  • {r.get('route_id')} ({r.get('date')}) — delay {r.get('shipping_delay_days')} days"
                )
            return "\n".join(lines)
        except Exception as e:
            return f"Offline fallback error: {e}"

    if "compare" in msg and route_id:
        return f"Offline mode — compare_options({route_id}):\n```json\n{json.dumps(compare_options(route_id), indent=2)}\n```"

    if ("get_shipment" in msg or "shipment" in msg) and route_id:
        return f"Offline mode — get_shipment({route_id}):\n```json\n{json.dumps(get_shipment(route_id), indent=2)}\n```"

    if "reroute" in msg:
        for method in ("Air", "Rail", "Road", "Sea"):
            if method.lower() in msg and route_id:
                return f"Offline mode — simulate_reroute({route_id}, {method}):\n```json\n{json.dumps(simulate_reroute(route_id, method), indent=2)}\n```"
        return ("Offline mode: specify a route_id and shipping method (Sea/Rail/Air/Road) "
                "to simulate a reroute.")

    return ("Offline mode active (Gemini unavailable). Try: 'list high risk', "
            "'get_shipment R00041', or 'compare_options R00041'.")


class Assistant:
    def __init__(self, use_gemini: bool = True):
        self.use_gemini = use_gemini and bool(GEMINI_API_KEY)
        self.model = None
        self.chat = None
        self.tools = None
        self.last_tool_trace: list[dict] = []
        if self.use_gemini:
            try:
                import google.generativeai as genai
                genai.configure(api_key=GEMINI_API_KEY)
                self.tools = _build_gemini_tools(genai)
                self.model = genai.GenerativeModel(
                    model_name=GEMINI_MODEL,
                    tools=self.tools,
                    system_instruction=SYSTEM_PROMPT,
                )
                self.chat = self.model.start_chat()
                print("[AGENT] Gemini tool-calling assistant ready.")
            except Exception as e:
                print(f"[AGENT] Gemini init failed ({e}), using offline fallback.")
                self.use_gemini = False

    def reset(self) -> None:
        """Reset conversation history cleanly."""
        self.last_tool_trace = []
        if self.use_gemini and self.model is not None:
            self.chat = self.model.start_chat()

    def _call_tool(self, name: str, args: dict):
        fn = TOOL_MAP.get(name)
        if not fn:
            return {"error": f"Unknown tool: {name}"}
        try:
            return fn(**args)
        except TypeError as e:
            return {"error": f"Tool argument error for {name}: {e}"}
        except Exception as e:
            return {"error": f"Tool {name} failed: {e}"}

    def run(self, user_message: str) -> str:
        self.last_tool_trace = []
        if not self.use_gemini or self.chat is None:
            return _offline_fallback(user_message)

        import google.generativeai as genai

        # Snapshot chat history so any mid-turn error never leaves a dangling function_call
        prev_history = list(self.chat.history)

        try:
            response = self.chat.send_message(user_message)

            # Handle tool-calling loop (max 5 rounds)
            for _round in range(5):
                if not response.candidates:
                    break
                candidate = response.candidates[0]
                parts = candidate.content.parts if hasattr(candidate.content, "parts") else []

                tool_calls = [
                    p for p in parts
                    if getattr(p, "function_call", None) and getattr(p.function_call, "name", "")
                ]
                text_parts = [p.text for p in parts if getattr(p, "text", None)]

                if not tool_calls:
                    return "\n".join(text_parts) if text_parts else "No response from assistant."

                # Execute tool calls and sanitize responses for protobuf Struct marshaling
                tool_responses = []
                for tc in tool_calls:
                    name = tc.function_call.name
                    args = _extract_proto_args(tc.function_call.args)
                    result = _sanitize_for_proto(self._call_tool(name, args))
                    self.last_tool_trace.append({"tool": name, "args": args, "result": result})
                    # Gemini FunctionResponse requires a dict, not a list
                    if not isinstance(result, dict):
                        result = {"result": result}
                    tool_responses.append(
                        genai.protos.Part(
                            function_response=genai.protos.FunctionResponse(
                                name=name, response=result
                            )
                        )
                    )

                response = self.chat.send_message(tool_responses)

            return "Assistant reached tool-calling limit. Please rephrase your request."

        except Exception as e:
            # Roll back history so the next user message doesn't fail with a 400 turn-order error
            self.chat.history = prev_history
            return f"Gemini API error: {e}\n\n{_offline_fallback(user_message)}"


# Convenience singleton
assistant = Assistant(use_gemini=True)
