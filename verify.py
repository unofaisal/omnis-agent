# verify.py
import asyncio
import logging
import os

from agent.conversation import Conversation
from agent.agent import Agent, MaxTurnsError
from providers.openai_api import OpenAIProvider
from tools.decorator import ToolRegistry
from tools.loader import load_tools
from tools.internal.skill_list import skill_list

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# Skills directory — skill_list and skill_view read this themselves
os.environ.setdefault("SKILLS_DIR", "./skills")


async def main() -> None:
    # ── 1. Registry — auto-loads everything in tools/internal + tools/external
    #       This includes skill_list and skill_view by default
    registry = ToolRegistry()
    load_tools(registry, "./tools")

    # ── 2. Build skills discovery block before the agent starts
    #       Call skill_list() directly — it reads SKILLS_DIR itself
    skills_context = skill_list()

    system_prompt = (
        "You are an advanced automated operational runtime framework.\n\n"
        "### AVAILABLE SKILLS\n"
        f"{skills_context}\n\n"
        "Use `skill_view` to read a skill's full specification before acting on it."
    )

    # ── 3. Wire agent — no SkillManager, no loader, just registry + provider
    provider = OpenAIProvider(model="openrouter/owl-alpha")
    agent = Agent(
        provider=provider,
        registry=registry,
        system_prompt=system_prompt,
        max_turns=20,
    )

    # ── 4. Run
    conversation = Conversation()
    conversation.add_user_message(
        "Look into the instructions for the 'm_pesa_reconciler' skill. "
        "Then check statuses for TX_001, TX_002, and TX_003."
    )

    print("Executing agent loop...")
    try:
        output = await agent.run(conversation)
        print("\nResponse:")
        print(output)
    except MaxTurnsError as e:
        print(f"\nAgent stopped: {e}")


if __name__ == "__main__":
    asyncio.run(main())