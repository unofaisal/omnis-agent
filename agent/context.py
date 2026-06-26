# omnis_hermes/agent/context.py
#
# FIX (bug #6): import path corrected from `agent_types.messages` → `agent_types.messages`
# (the module lives at agent_types/messages.py, not types/messages.py as the
# old context.py assumed in some versions).  Confirm your package root has
# agent_types/ alongside agent/ and tools/ — if you renamed it to `types/`
# update both this file and messages.py accordingly.
#
from typing import Optional
from agent_types.messages import MessageList
from agent.conversation import Conversation


class ContextBuilder:
    def __init__(self, system_prompt: Optional[str] = None):
        self.system_prompt = system_prompt

    def build(self, conversation: Conversation) -> MessageList:
        """
        Assembles the final message list to send to the provider:
        optional system message followed by the full conversation history.
        """
        messages: MessageList = []

        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        messages.extend(conversation.get_messages())

        return messages