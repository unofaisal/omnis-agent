# omnis_hermes/agent/agent.py
import asyncio
import logging
import random
from typing import Optional, Tuple

from agent.conversation import Conversation
from tools.executor import ToolExecutor
from providers.openai_api import OpenAIProvider
from tools.decorator import ToolRegistry

logger = logging.getLogger(__name__)

class MaxTurnsError(Exception):
    pass

class Agent:
    def __init__(
        self,
        provider: OpenAIProvider,
        registry: ToolRegistry,
        system_prompt: str = "You are an automated Hermes system node.",
        max_turns: int = 20,
        max_retries: int = 2,
        max_context_chars: int = 32000,  # ~8k tokens
    ):
        self.provider = provider
        self.registry = registry
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self.max_retries = max_retries
        self.max_context_chars = max_context_chars
        self.executor = ToolExecutor(registry)

    async def run(self, conversation: Conversation) -> str:
        available_tools = self.registry.get_tool_schemas()
        conversation.set_system(self.system_prompt)

        last_fp: Optional[Tuple[str, str]] = None
        loop_strikes = 0
        turns = 0

        try:
            while turns < self.max_turns:
                turns += 1
                messages = self._trim_context(conversation.get_messages())

                response, tool_calls = await self._retry_llm(messages, available_tools)
                conversation.add_assistant_message(response)

                if not tool_calls:
                    return response.get("content", "")

                # Loop detection
                fp = (tool_calls[0].function.name, tool_calls[0].function.arguments)
                if fp == last_fp:
                    loop_strikes += 1
                    if loop_strikes >= 3:
                        raise MaxTurnsError(f"Stuck calling '{fp[0]}'")
                else:
                    last_fp = fp
                    loop_strikes = 0

                await self.executor.execute_calls(tool_calls, conversation)

            raise MaxTurnsError(f"Exceeded {self.max_turns}-turn budget.")

        finally:
            # Always save progress to DB when the loop stops or crashes
            conversation.save()

    async def _retry_llm(self, messages, tools):
        last_err = None
        for attempt in range(self.max_retries + 1):
            try:
                return await self.provider.generate(messages=messages, tools=tools or None)
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    await asyncio.sleep(min(2 ** attempt, 8) + random.uniform(0, 1))
        raise last_err

    def _trim_context(self, messages):
        total_chars = sum(len(m.get("content", "")) for m in messages)
        if total_chars <= self.max_context_chars:
            return messages

        has_system = messages and messages[0]["role"] == "system"
        kept = [messages[0]] if has_system else []
        limit = self.max_context_chars

        for msg in reversed(messages[1:] if has_system else messages):
            limit -= len(msg.get("content", ""))
            if limit < 0:
                break
            kept.insert(1 if has_system else 0, msg)

        return kept