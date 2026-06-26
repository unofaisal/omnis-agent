# omnis_hernes/agent/context.py
from typing import Optional
from agent.conversation import Conversation
from agent_types.messages import MessageList

class ContextBuilder:
    def __init__(self, system_prompt: Optional[str] = None):
        self.system_prompt = system_prompt

    def build(self, conversation: Conversation) -> MessageList:
        """Assembles the final list of messages to send to the provider."""
        messages = []
        
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
            
        messages.extend(conversation.get_messages())
        
        return messages