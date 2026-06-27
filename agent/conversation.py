# omnis_hermes/agent/conversation.py
from agent_types.messages import Message, MessageList


class Conversation:
    """
    Owns the full message history for one agent run.

    set_system() is called once by Agent.run() before the loop begins.
    Every subsequent turn appends to self.history in place — nothing
    is ever rebuilt or copied mid-run.
    """

    def __init__(self) -> None:
        self.history: MessageList = []

    def set_system(self, content: str) -> None:
        """Inserts or replaces the system message at index 0."""
        if self.history and self.history[0]["role"] == "system":
            self.history[0]["content"] = content
        else:
            self.history.insert(0, {"role": "system", "content": content})

    def add_user_message(self, content: str) -> None:
        self.history.append({"role": "user", "content": content})

    def add_assistant_message(self, message_obj: Message) -> None:
        """Appends the raw provider response dict, preserving tool_calls."""
        self.history.append(message_obj)

    def add_tool_result(self, tool_call_id: str, name: str, content: str) -> None:
        self.history.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": name,
            "content": content,
        })

    def get_messages(self) -> MessageList:
        return self.history