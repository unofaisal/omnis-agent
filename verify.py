# verify.py
import asyncio
from agent.conversation import Conversation
from agent.agent import Agent
from providers.openai import OpenAIProvider
from tools.registry import ToolRegistry, tool
from skills.loader import SkillManager

@tool(name="fetch_transaction_status", description="Checks remote database for an assignment payload.")
def fetch_transaction_status(tx_id: str) -> str:
    return f"Transaction {tx_id}: SUCCESS | Amount: 4500 KES"

async def test_run():
    registry = ToolRegistry()
    
    manager = SkillManager(registry=registry)
    
    manager.load_skills_from_dir("./skills")
    
    provider = OpenAIProvider()
    agent = Agent(
        provider=provider, 
        registry=registry, 
        skill_manager=manager,
        system_prompt="You are an advanced automated operational runtime framework."
    )
    
    conversation = Conversation()
    # The prompt forces both progressive disclosure (reading the manual) and a local script optimization loop
    conversation.add_user_message(
        "Look into the instructions for the 'm_pesa_reconciler' skill. "
        "Then, write a single local code execution block to check statuses for TX_001, TX_002, and TX_003 all at once."
    )
    
    print("⏳ Executing Real-time SOTA Agent Loop...")
    final_output = await agent.run(conversation)
    print("\n📬 Framework Response:")
    print(final_output)

if __name__ == "__main__":
    asyncio.run(test_run())