"""Ordering helpers for OpenAI tool-response messages."""

from __future__ import annotations

from typing import Any


def tool_message_call_id(message: dict[str, Any]) -> str:
    return str(message.get("tool_call_id") or message.get("id") or "")


def order_tool_messages_by_call_slots(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order consecutive tool responses by the preceding assistant tool_calls slots."""
    ordered: list[dict[str, Any]] = []
    current_tool_order: list[str] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        role = str(message.get("role", "user"))
        if role == "assistant":
            ordered.append(message)
            current_tool_order = [
                str(call.get("id"))
                for call in message.get("tool_calls") or []
                if isinstance(call, dict) and call.get("id")
            ]
            index += 1
            continue
        if role != "tool":
            ordered.append(message)
            current_tool_order = []
            index += 1
            continue

        end = index
        while end < len(messages) and str(messages[end].get("role", "")) == "tool":
            end += 1
        run = messages[index:end]
        order_index = {call_id: slot for slot, call_id in enumerate(current_tool_order)}

        def sort_key(item: tuple[int, dict[str, Any]]) -> tuple[int, int, int]:
            position, tool_message = item
            call_id = tool_message_call_id(tool_message)
            if call_id in order_index:
                return (0, order_index[call_id], position)
            return (1, position, 0)

        ordered.extend(tool_message for _position, tool_message in sorted(enumerate(run), key=sort_key))
        index = end
    return ordered
