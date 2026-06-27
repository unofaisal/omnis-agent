# verify.py
import asyncio
import logging

from agent.conversation import Conversation
from agent.agent import Agent, MaxTurnsError
from providers.openai_api import OpenAIProvider
from tools.decorator import ToolRegistry, tool
from skills.loader import SkillManager

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


# ---------------------------------------------------------------------------
# Primitive tool — internal
# ---------------------------------------------------------------------------

@tool(
    name="fetch_transaction_status",
    description="Look up a single transaction status in the remote ledger.",
    param_descriptions={"tx_id": "Unique transaction ID, e.g. TX_001"},
)
def fetch_transaction_status(tx_id: str) -> str:
    return f"Transaction {tx_id}: SUCCESS | Amount: 4500 KES"


# ---------------------------------------------------------------------------
# Registry + skill meta-tool setup
# ---------------------------------------------------------------------------

def build_registry(skill_manager: SkillManager) -> ToolRegistry:
    registry = ToolRegistry()

    # ── Primitive / external tools ──
    registry.register_native_tool(fetch_transaction_status)

    # ── Skill meta-tools ──
    # skill_list and skill_view close over the SkillManager and are
    # registered exactly like any other tool. The Agent never sees
    # SkillManager directly.

    @tool(
        name="skill_list",
        description=(
            "List all available skills with their names and one-line descriptions. "
            "Call this first when you need to discover which skill applies to the task."
        ),
    )
    def skill_list() -> str:
        return skill_manager.list_skills()

    @tool(
        name="skill_view",
        description=(
            "Read the full specification of a skill — its purpose, instructions, "
            "parameter contract, and usage examples. "
            "Always call this before acting on a skill so you have the "
            "complete spec in context."
        ),
        param_descriptions={
            "skill_name": "Exact skill name as returned by skill_list.",
        },
    )
    def skill_view(skill_name: str) -> str:
        return skill_manager.get_skill_detail(skill_name)

    registry.register_native_tool(skill_list)
    registry.register_native_tool(skill_view)

    return registry


# ---------------------------------------------------------------------------
# Test runner
# ---------------------------------------------------------------------------

async def test_run() -> None:
    skill_manager = SkillManager()
    skill_manager.load_skills_from_dir("./skills")

    registry = build_registry(skill_manager)
    provider = OpenAIProvider()

    agent = Agent(
        provider=provider,
        registry=registry,
        system_prompt="You are an advanced automated operational runtime framework.",
        max_turns=20,
    )

    conversation = Conversation()
    conversation.add_user_message(
        "Look into the instructions for the 'm-pesa-reconciler' skill. "
        "Then check statuses for TX_001, TX_002, and TX_003."
    )

    print("Executing agent loop...")
    try:
        final_output = await agent.run(conversation)
        print("\nResponse:")
        print(final_output)
    except MaxTurnsError as e:
        print(f"\nAgent stopped: {e}")


if __name__ == "__main__":
    asyncio.run(test_run())