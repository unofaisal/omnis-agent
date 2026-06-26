# omnis_hernes/tools/executor.py
import json
import inspect
from typing import Any
from tools.decorator import ToolRegistry
from skills.loader import SkillManager
from agent.conversation import Conversation

class ToolExecutor:
    def __init__(self, registry: ToolRegistry, skill_manager: SkillManager):
        self.registry = registry
        self.skill_manager = skill_manager

    async def execute_calls(self, tool_calls: Any, conversation: Conversation):
        """Unified dispatch processing node handling tools and explicit skills routing."""
        for tool_call in tool_calls:
            func_name = tool_call.function.name
            
            try:
                func_args = json.loads(tool_call.function.arguments)
            except json.JSONDecodeError:
                conversation.add_tool_result(tool_call.id, func_name, "Error: Invalid JSON parameters.")
                continue

            # Route 1: Check standard tool decorators
            executor_func = self.registry.executors.get(func_name)
            
            # Route 2: Fallback to active SkillManager closures
            if not executor_func:
                executor_func = self.skill_manager.executors.get(func_name)

            if not executor_func:
                result = f"Error: Operational target '{func_name}' not found."
            else:
                try:
                    if inspect.iscoroutinefunction(executor_func):
                        result_data = await executor_func(**func_args)
                    else:
                        result_data = executor_func(**func_args)
                    result = str(result_data)
                except Exception as e:
                    result = f"Execution error inside {func_name}: {str(e)}"

            conversation.add_tool_result(tool_call.id, func_name, result)