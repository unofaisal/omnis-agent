# omnis_hernes/providers/openai.py
import os
from typing import List, Dict, Any, Tuple
from openai import AsyncOpenAI
from agent_types.messages import Message, MessageList

class OpenAIProvider:
    def __init__(self, model: str = "gpt-4o"):
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        self.base_url = "https://openrouter.ai/api/v1"
        self.client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )
        self.model = model

    async def generate(
        self, 
        messages: MessageList, 
        tools: List[Dict[str, Any]] = None
    ) -> Tuple[Message, Any]:
        kwargs = {"model": self.model, "messages": messages}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        response = await self.client.chat.completions.create(**kwargs)
        message = response.choices[0].message
        message_dict = message.model_dump(exclude_none=True)
        
        return message_dict, getattr(message, "tool_calls", None)