# omnis_hermes/providers/openai.py
#
# Thin async wrapper around any OpenAI-compatible chat completions endpoint.
# Defaults to OpenRouter so any model string works (gpt-4o, claude-*, etc.)
#
# Production concerns addressed:
#   - Exponential backoff + jitter on transient provider errors (429, 5xx)
#   - Hard stop on permanent errors (401, 403, 400)
#   - finish_reason guard: stops if the model hits max_tokens mid-thought
#   - parallel_tool_calls disabled — required when strict: true is set
#
import asyncio
import logging
import os
import random
from typing import Any, Dict, List, Optional, Tuple

from openai import AsyncOpenAI, APIStatusError, APIConnectionError, OpenAI

from agent_types.messages import Message, MessageList

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_BASE_BACKOFF = 1.0  # seconds

# HTTP status codes that are permanent — never retry
_PERMANENT_STATUS = {400, 401, 403, 404, 422}


class OpenAIProvider:
    def __init__(self, model: str = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning") -> None:
        self.model = model
        self.client = AsyncOpenAI(
            # api_key=os.environ["OPENROUTER_API_KEY"],
            # base_url="https://openrouter.ai/api/v1",
            api_key=os.environ["NVIDIA_API_KEY"],
            base_url="https://integrate.api.nvidia.com/v1",
        )
        # self.client = OpenAI(
        
        # )

    async def generate(
        self,
        messages: MessageList,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[Message, Any]:
        """
        Sends a chat completion request and returns:
          (message_dict, tool_calls)

        message_dict is a plain dict safe to append to conversation history.
        tool_calls is None when the model is done.

        Retries on transient errors (429, 5xx, network) with exponential
        backoff + jitter. Raises immediately on permanent errors.
        """
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
            # Required when strict: true is set on any tool schema
            kwargs["parallel_tool_calls"] = False

        last_exc: Optional[Exception] = None

        for attempt in range(_MAX_RETRIES):
            try:
                response = await self.client.chat.completions.create(**kwargs)
                choice = response.choices[0]

                # Guard: model ran out of tokens mid-response
                if choice.finish_reason == "length":
                    raise RuntimeError(
                        "Provider returned finish_reason='length' — "
                        "the model hit max_tokens before completing its response. "
                        "Increase max_tokens or shorten the context."
                    )

                message = choice.message
                message_dict: Message = message.model_dump(exclude_none=True)
                return message_dict, getattr(message, "tool_calls", None)

            except APIStatusError as exc:
                if exc.status_code in _PERMANENT_STATUS:
                    logger.error(
                        "Permanent provider error %d — not retrying: %s",
                        exc.status_code, exc.message,
                    )
                    raise

                last_exc = exc
                logger.warning(
                    "Transient provider error %d (attempt %d/%d): %s",
                    exc.status_code, attempt + 1, _MAX_RETRIES, exc.message,
                )

            except APIConnectionError as exc:
                last_exc = exc
                logger.warning(
                    "Provider connection error (attempt %d/%d): %s",
                    attempt + 1, _MAX_RETRIES, exc,
                )

            if attempt < _MAX_RETRIES - 1:
                delay = _BASE_BACKOFF * (2 ** attempt) + random.uniform(0, 0.5)
                await asyncio.sleep(delay)

        raise RuntimeError(
            f"Provider failed after {_MAX_RETRIES} attempts."
        ) from last_exc