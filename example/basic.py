import asyncio
import os
from openai import AsyncOpenAI

from .agent.conversation import Conversation
from .agent.agent import Agent
from .providers.openai import OpenAIProvider
from .tools.registry import ToolRegistry
from .skills.loader import SkillLoader
from .tools.decorator import tool

# 1. Define a native code-based tool alongside filesystem skills
@tool(name="get_current_user", description="Returns the active session user.")
def get_current_user() -> str:
    return "Admin_User_01"

async def main():
    # Initialize Core Architecture
    registry = ToolRegistry()
    registry.register_native_tool(get_current_user)
    
    # Load filesystem skills dynamically
    loader = SkillLoader(registry)
    loader.load_skills_from_dir(".//skills")
    
    # Setup Provider and Agent Orchestrator
    provider = OpenAIProvider(model="gpt-4o")
    agent = Agent(provider=provider, registry=registry, system_prompt="You are a lightweight enterprise assistant.")
    
    # Establish State
    conversation = Conversation()
    conversation.add_user_message("Who is the current user and how much is $250 in KES?")
    
    print("🚀 Initializing Agent Loop...")
    response = await agent.run(conversation)
    
    print("\n🏁 Final Agent Response:")
    print(response)

if __name__ == "__main__":
    # Ensure the script is run from the root directory
    asyncio.run(main())