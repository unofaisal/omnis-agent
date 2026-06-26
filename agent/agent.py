# omnis_hernes/agent/agent.py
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
        system_prompt: str = "You are an automated Hermes system node."
    ):
        self.provider = provider
        self.registry = registry
        self.skill_manager = skill_manager
        self.base_system_prompt = system_prompt
        self.executor = ToolExecutor(registry, skill_manager)

    async def run(self, conversation: Conversation) -> str:
        """Main operational execution evaluation loop."""
        # Merge both physical low-level tools and structural explicit skill schemas
        available_tools = self.registry.get_tool_schemas()

        while True:
            # Inject Level-1 Name/Description discovery index details directly
            skills_index = self.skill_manager.get_discovery_context()
            
            dynamic_prompt = self.base_system_prompt
            if skills_index:
                dynamic_prompt += "\n\n### AVAILABLE PROCEDURAL SKILLS\n"
                for skill in skills_index:
                    dynamic_prompt += f"- **{skill['name']}**: {skill['description']}\n"
                dynamic_prompt += "\nTrigger these capability sets whenever a task maps to their core focus areas."

            # Assemble conversation message layout frames
            context_builder = ContextBuilder(dynamic_prompt)
            messages = context_builder.build(conversation)
            
            # Fetch model trajectory actions
            message_dict, tool_calls = await self.provider.generate(
                messages=messages, 
                tools=available_tools
            )
            
            conversation.add_assistant_message(message_dict)

            if not tool_calls:
                return message_dict.get("content", "")

            # Dispatch targeted batch actions
            await self.executor.execute_calls(tool_calls, conversation)