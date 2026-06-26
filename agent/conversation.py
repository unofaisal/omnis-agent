# omnis_hermes/agent/conversation.py
from typing import Optional
from agent_types.messages import Message, MessageList


class Conversation:
    def __init__(self):
        self.history: MessageList = []

    def add_user_message(self, content: str):
        self.history.append({"role": "user", "content": content})

    def add_system_message(self, content: str):
        self.history.append({"role": "system", "content": content})

    def add_assistant_message(self, message_obj: Message):
        """Appends the raw LLM response object, preserving tool_calls."""
        self.history.append(message_obj)

    def add_tool_result(self, tool_call_id: str, name: str, content: str):
        self.history.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": name,
            "content": content,
        })

    def get_messages(self) -> MessageList:
        return self.history.copy()