# omnis_hermes/agent/agent.py
#
# Production concerns addressed:
#   - max_turns hard cap — prevents infinite loops and runaway token spend
#   - Context built once before the loop — history appends in place each turn
#   - Loop detection — stops if the model calls the same tool with the same
#     args repeatedly without making progress
#   - Clean MaxTurnsError raised on cap so callers can handle it explicitly
#
import logging
from typing import Any, Dict, Optional, Tuple

from agent.conversation import Conversation
from tools.executor import ToolExecutor
from providers.openai_api import OpenAIProvider
from tools.decorator import ToolRegistry

logger = logging.getLogger(__name__)

_DEFAULT_MAX_TURNS = 20


class MaxTurnsError(Exception):
    """Raised when the agent exceeds its turn budget without finishing."""


class Agent:
    """
    Core agentic execution loop.

    Wiring:
        provider   — LLM backend (OpenAIProvider or any compatible shim)
        registry   — all callable tools (primitives, external, skill meta-tools,
                     skill-specific tools — everything registered the same way)
        max_turns  — hard cap on LLM calls before raising MaxTurnsError

    Context lifecycle:
        Agent.run() builds the system prompt once, injects it into the
        conversation, then enters the loop. Inside the loop the only
        mutation is appending new messages — no rebuilding, no copying.
    """

    def __init__(
        self,
        provider: OpenAIProvider,
        registry: ToolRegistry,
        system_prompt: str = "You are an automated Hermes system node.",
        max_turns: int = _DEFAULT_MAX_TURNS,
    ) -> None:
        self.provider = provider
        self.registry = registry
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self.executor = ToolExecutor(registry)

    async def run(self, conversation: Conversation) -> str:
        """
        Runs the agent loop until the model stops calling tools or
        max_turns is reached.

        Returns the model's final text response.
        Raises MaxTurnsError if the turn budget is exhausted.
        """
        available_tools = self.registry.get_tool_schemas()

        # Build full system prompt once — skills discovery block appended
        # so the model knows what's available before the first tool call.
        system_prompt = self._build_system_prompt()
        conversation.set_system(system_prompt)

        # Loop detection state
        last_call: Optional[Tuple[str, str]] = None
        repeat_count = 0

        turns = 0
        while turns < self.max_turns:
            turns += 1

            message_dict, tool_calls = await self.provider.generate(
                messages=conversation.get_messages(),
                tools=available_tools or None,
            )
            conversation.add_assistant_message(message_dict)

            # No tool calls — model is done
            if not tool_calls:
                logger.debug("Agent finished in %d turn(s).", turns)
                return message_dict.get("content", "")

            # Loop detection — same tool + same args N times = stuck
            call_fingerprint = self._fingerprint(tool_calls)
            if call_fingerprint == last_call:
                repeat_count += 1
                if repeat_count >= 3:
                    logger.error(
                        "Loop detected: '%s' called with identical args "
                        "%d times. Stopping.",
                        call_fingerprint[0], repeat_count,
                    )
                    raise MaxTurnsError(
                        f"Agent stuck in loop: '{call_fingerprint[0]}' "
                        f"repeated {repeat_count} times without progress."
                    )
            else:
                last_call = call_fingerprint
                repeat_count = 0

            await self.executor.execute_calls(tool_calls, conversation)

        raise MaxTurnsError(
            f"Agent exceeded {self.max_turns}-turn budget without finishing."
        )

    def _build_system_prompt(self) -> str:
        """
        Appends the skill discovery block to the base system prompt.
        Skills registered via register_explicit_tool() appear here.
        skill_list and skill_view are registered as normal tools so the
        model can also call them to discover filesystem-loaded skills.
        """
        prompt = self.system_prompt
        skills_index = self.registry.get_skills_context()

        if skills_index:
            prompt += "\n\n### AVAILABLE SKILLS\n"
            for skill in skills_index:
                prompt += f"- **{skill['name']}**: {skill['description']}\n"
            prompt += (
                "\nUse `skill_list` to browse all skills or `skill_view` "
                "to read a skill's full specification before acting on it."
            )

        return prompt

    @staticmethod
    def _fingerprint(tool_calls: Any) -> Tuple[str, str]:
        """Returns (name, args) of the first tool call for loop detection."""
        first = tool_calls[0]
        return (first.function.name, first.function.arguments)