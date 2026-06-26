# omnis_hermes/agent/agent.py
#
# FIXes applied:
#   - get_discovery_context() now resolves correctly (bug #1)
#   - available_tools merges both registry schemas AND skill schemas so the
#     LLM can actually invoke skills as tools (bug #5)
#   - Skills manifest is sourced from both registry and skill_manager so
#     explicitly-registered skills also appear in the discovery block
#
from agent.conversation import Conversation
from agent.context import ContextBuilder
from tools.executor import ToolExecutor
from providers.openai import OpenAIProvider
from skills.loader import SkillManager
from tools.decorator import ToolRegistry


class Agent:
    def __init__(
        self,
        provider: OpenAIProvider,
        registry: ToolRegistry,
        skill_manager: SkillManager,
        system_prompt: str = "You are an automated Hermes system node.",
    ):
        self.provider = provider
        self.registry = registry
        self.skill_manager = skill_manager
        self.base_system_prompt = system_prompt
        self.executor = ToolExecutor(registry, skill_manager)

    async def run(self, conversation: Conversation) -> str:
        """Main agentic execution loop — runs until the model stops calling tools."""

        # FIX (bug #5): merge primitive tool schemas with filesystem-skill schemas
        # so the LLM has a single, complete tool list.
        available_tools = (
            self.registry.get_tool_schemas()
            + self.skill_manager.get_tool_schemas()
        )

        while True:
            # ------------------------------------------------------------------
            # Build the dynamic system prompt with the skill discovery index.
            # Sources: skills registered via register_explicit_tool (registry)
            #          + skills loaded from disk (skill_manager).
            # FIX (bug #1): skill_manager.get_discovery_context() now exists.
            # ------------------------------------------------------------------
            skills_index = (
                self.registry.get_skills_context()
                + self.skill_manager.get_discovery_context()
            )

            dynamic_prompt = self.base_system_prompt
            if skills_index:
                dynamic_prompt += "\n\n### AVAILABLE SKILLS\n"
                for skill in skills_index:
                    dynamic_prompt += f"- **{skill['name']}**: {skill['description']}\n"
                dynamic_prompt += (
                    "\nTrigger these capabilities whenever a task maps to their focus areas."
                )

            # Assemble the full message list (system + history)
            context_builder = ContextBuilder(dynamic_prompt)
            messages = context_builder.build(conversation)

            # Single LLM call
            message_dict, tool_calls = await self.provider.generate(
                messages=messages,
                tools=available_tools if available_tools else None,
            )

            conversation.add_assistant_message(message_dict)

            # No tool calls → model is done; return its text reply
            if not tool_calls:
                return message_dict.get("content", "")

            # Dispatch all tool calls in this turn
            await self.executor.execute_calls(tool_calls, conversation)