# omnis_hermes/providers/openai.py
import os
from typing import List, Dict, Any, Tuple, Optional

from openai import AsyncOpenAI

from agent_types.messages import Message, MessageList


class OpenAIProvider:
    """
    Thin async wrapper around the OpenAI-compatible chat completions API.
    Defaults to OpenRouter so any model string (gpt-4o, claude-*, etc.) works.
    """

    def __init__(self, model: str = "gpt-4o"):
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        self.base_url = "https://openrouter.ai/api/v1"
        self.client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
        )
        self.model = model

    async def generate(
        self,
        messages: MessageList,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[Message, Any]:
        """
        Sends a chat completion request and returns:
          - message_dict: the raw assistant message dict (safe to append to history)
          - tool_calls: list of tool call objects, or None
        """
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        response = await self.client.chat.completions.create(**kwargs)
        message = response.choices[0].message

        # Serialise to a plain dict so Conversation can store it without
        # holding a reference to the SDK object.
        message_dict: Message = message.model_dump(exclude_none=True)

        return message_dict, getattr(message, "tool_calls", None)